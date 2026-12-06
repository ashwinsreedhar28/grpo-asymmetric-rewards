"""Tests for the training path that need neither torch nor transformers nor trl.

    python -m unittest test_training -v

What can only be checked with the libraries (that TRL accepts the config, samples as intended, and calls the reward
function with the dataset columns) is covered by `check_trl_setup.py` on the cluster.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from check_trl_setup import project_minutes, step_seconds_from_log
from checker import RewardConfig
from summarize_runs import (aggregate_training, collapse_event, final_mean, load_runs, main as summarize_main,
                            moving_average, series, status_lines)
from train_grpo import batch_plan, build_parser, config_kwargs, make_budget_callback, split_supported, trl_columns
from trl_integration import (ARMS, append_jsonl, arm_settings, jsonl_safe, make_jsonl_callback, make_trl_reward_func,
                             metric_items)

CORRECT, WRONG, ABSTAIN = "<answer>12</answer>", "<answer>13</answer>", "<answer>ABSTAIN</answer>"


class TestArms(unittest.TestCase):
    def test_settings_per_arm(self) -> None:
        self.assertEqual(arm_settings("group"), {"scale_rewards": "group", "reward_scale": 1.0})
        self.assertEqual(arm_settings("batch"), {"scale_rewards": "batch", "reward_scale": 1.0})
        self.assertEqual(arm_settings("none"), {"scale_rewards": "none", "reward_scale": 1.0})
        self.assertEqual(arm_settings("fixed"), {"scale_rewards": "none", "reward_scale": 1 / 6})
        self.assertAlmostEqual(arm_settings("fixed", penalty=8.0)["reward_scale"], 1 / 9)
        self.assertEqual(arm_settings("rloo", group_size=8), {"scale_rewards": "none", "reward_scale": 8 / 7})
        for bad in ("grpo", ""):
            with self.assertRaises(ValueError):
                arm_settings(bad)
        with self.assertRaises(ValueError):
            arm_settings("rloo", group_size=1)

    def test_rloo_scaling_is_exactly_the_leave_one_out_advantage_and_fixed_is_a_constant_divisor(self) -> None:
        rng = np.random.default_rng(0)
        g = 8
        r = rng.choice([1.0, -5.0, 0.0], size=g)
        mu = r.mean()
        leave_one_out = np.array([r[i] - np.delete(r, i).mean() for i in range(g)])
        scaled = arm_settings("rloo", group_size=g)["reward_scale"] * r  # then TRL subtracts the group mean
        np.testing.assert_allclose(scaled - scaled.mean(), leave_one_out)
        fixed = arm_settings("fixed")["reward_scale"] * r
        np.testing.assert_allclose(fixed - fixed.mean(), (r - mu) / 6)

    def test_arms_differ_only_in_scale_rewards_and_reward_multiplier(self) -> None:
        base = ["--out", "runs/x", "--seed", "3"]
        configs = {a: config_kwargs(build_parser().parse_args(["--arm", a, *base]), bf16=False) for a in ARMS}
        for arm, kw in configs.items():
            same = {k: v for k, v in kw.items() if k != "scale_rewards"}
            self.assertEqual(same, {k: v for k, v in configs["group"].items() if k != "scale_rewards"}, msg=arm)
        self.assertEqual({a: kw["scale_rewards"] for a, kw in configs.items()},
                         {"group": "group", "batch": "batch", "none": "none", "fixed": "none", "rloo": "none"})


class TestTrainConfig(unittest.TestCase):
    def test_defaults_match_what_the_calibration_measured(self) -> None:
        kw = config_kwargs(build_parser().parse_args(["--arm", "group", "--out", "o", "--seed", "5"]), bf16=True)
        self.assertEqual((kw["temperature"], kw["top_p"], kw["top_k"], kw["max_completion_length"]), (1.0, 1.0, 0, 64))
        self.assertEqual(kw["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((kw["num_generations"], kw["seed"], kw["beta"], kw["logging_steps"]), (8, 5, 0.0, 1))
        self.assertEqual(kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"], 8 * 8)
        self.assertTrue(kw["bf16"] and not kw["fp16"] and not kw["remove_unused_columns"])
        self.assertEqual(kw["save_strategy"], "no")
        self.assertNotIn("optim", kw)

    def test_batch_plan(self) -> None:
        self.assertEqual(batch_plan(8, 8, 4), {"per_device_train_batch_size": 4, "gradient_accumulation_steps": 16})
        self.assertEqual(batch_plan(8, 8, 8)["gradient_accumulation_steps"], 8)
        for bad in ((8, 8, 5), (0, 8, 4), (8, 8, 0)):
            with self.assertRaises(ValueError):
                batch_plan(*bad)

    def test_unsupported_optional_fields_are_dropped_but_required_ones_fail_loudly(self) -> None:
        kw = {"seed": 1, "disable_tqdm": True, "top_k": 0}
        kept, dropped = split_supported(kw, {"seed", "top_k"}, required=("seed", "top_k"))
        self.assertEqual((kept, dropped), ({"seed": 1, "top_k": 0}, ["disable_tqdm"]))
        with self.assertRaisesRegex(RuntimeError, "top_k"):
            split_supported(kw, {"seed"}, required=("seed", "top_k"))

    def test_trl_columns_carry_what_the_reward_function_needs(self) -> None:
        row = {"id": "train_00001", "split": "train", "tier": "t3_mul_2x2", "expression": "12 * 12", "ground_truth": 144,
               "answer": "144", "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
               "prompt_text": "s\n\nu"}
        (col,) = trl_columns([row])
        self.assertEqual(set(col), {"prompt", "ground_truth", "answer", "tier", "id", "expression"})
        self.assertEqual((col["ground_truth"], col["tier"], col["prompt"]), (144, "t3_mul_2x2", row["prompt"]))


class TestRewardFunctionLogging(unittest.TestCase):
    def test_scaled_rewards_but_unscaled_metrics(self) -> None:
        logged: dict[str, float] = {}
        fn = make_trl_reward_func(config=RewardConfig(penalty=5.0), group_size=3, reward_scale=1 / 6)
        rewards = fn(completions=[CORRECT, WRONG, ABSTAIN], ground_truth=[12, 12, 12],
                     tier=["t1_a", "t1_a", "t1_a"], log_metric=lambda k, v: logged.__setitem__(k, v))
        np.testing.assert_allclose(rewards, [1 / 6, -5 / 6, 0.0])
        self.assertAlmostEqual(logged["reward/mean_unscaled"], -4 / 3)
        self.assertAlmostEqual(logged["rate/abstain"], 1 / 3)
        self.assertAlmostEqual(logged["rate/p_correct_given_answer"], 0.5)
        self.assertEqual(logged["tier/t1/n"], 3.0)
        self.assertIn("group/zero_std_group_frac", logged)

    def test_works_without_the_log_metric_hook_and_with_scale_one(self) -> None:
        fn = make_trl_reward_func(config=RewardConfig(penalty=5.0))
        self.assertEqual(fn(completions=[CORRECT, WRONG], ground_truth=[12, 12]), [1.0, -5.0])

    def test_called_exactly_as_trl_calls_it_on_real_dataset_rows(self) -> None:
        rows = [json.loads(line) for line in (Path(__file__).parent / "data" / "calibration_sample.jsonl")
                .read_text(encoding="utf-8").splitlines()[:4]]
        columns = trl_columns(rows)
        # TRL: reward_func(prompts=..., completions=..., completion_ids=..., **every non-prompt column, trainer_state, log_extra, log_metric)
        kwargs = {k: [c[k] for c in columns] for k in columns[0] if k != "prompt"}
        logged: dict[str, float] = {}
        fn = make_trl_reward_func(config=RewardConfig(penalty=5.0), group_size=2)
        completions = [[{"role": "assistant", "content": f"<answer>{r['ground_truth']}</answer>"}] for r in rows[:2]] + \
                      [[{"role": "assistant", "content": "<answer>ABSTAIN</answer>"}] for _ in rows[2:]]
        rewards = fn(prompts=[c["prompt"] for c in columns], completions=completions, completion_ids=[[1, 2]] * 4,
                     trainer_state=object(), log_extra=lambda *a: None, log_metric=logged.__setitem__, **kwargs)
        self.assertEqual(rewards, [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(logged["rate/correct"], 0.5)
        self.assertTrue(any(k.startswith("tier/t") for k in logged))

    def test_metric_items_skip_undefined_values(self) -> None:
        fn = make_trl_reward_func(config=RewardConfig(penalty=5.0))
        fn(completions=[ABSTAIN, ABSTAIN], ground_truth=[1, 1], tier=["t5_x", "t5_x"])
        items = metric_items(fn.last_metrics)
        self.assertNotIn("rate/p_correct_given_answer", items)
        self.assertNotIn("tier/t5/p_correct_given_answer", items)
        self.assertEqual(items["tier/t5/abstain"], 1.0)


class TestJsonlLogging(unittest.TestCase):
    def test_jsonl_safe_handles_nan_numpy_and_nesting(self) -> None:
        clean = jsonl_safe({"a": float("nan"), "b": np.float32(0.5), "c": [np.int64(3), float("inf")], 4: "x", "d": None})
        self.assertEqual(clean, {"a": None, "b": 0.5, "c": [3, None], "4": "x", "d": None})
        json.dumps(clean, allow_nan=False)

    def test_append_jsonl_appends_parseable_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "log.jsonl"
            append_jsonl(path, {"step": 1, "x": float("nan")})
            append_jsonl(path, {"step": 2})
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()],
                             [{"step": 1, "x": None}, {"step": 2}])

    def test_trainer_callbacks_with_a_stand_in_for_transformers(self) -> None:
        stub = types.ModuleType("transformers")
        stub.TrainerCallback = type("TrainerCallback", (), {})
        with mock.patch.dict(sys.modules, {"transformers": stub}), tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_log.jsonl"
            cb = make_jsonl_callback(path)
            cb.on_log(None, SimpleNamespace(global_step=7), None, logs={"loss": 0.5, "entropy": float("nan")})
            cb.on_log(None, SimpleNamespace(global_step=8), None, logs=None)
            (rec,) = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual((rec["step"], rec["loss"], rec["entropy"]), (7, 0.5, None))

            control = SimpleNamespace(should_training_stop=False)
            late = make_budget_callback(1.0, time.time() - 120)
            late.on_step_end(None, None, control)
            self.assertTrue(control.should_training_stop and late.stopped)
            control = SimpleNamespace(should_training_stop=False)
            early = make_budget_callback(10.0, time.time())
            early.on_step_end(None, None, control)
            self.assertFalse(control.should_training_stop or early.stopped)


class TestPreflightHelpers(unittest.TestCase):
    def test_projection_uses_the_median_step_time(self) -> None:
        self.assertAlmostEqual(project_minutes([30.0, 10.0, 12.0, 11.0], 300), 11.5 * 300 / 60)
        self.assertIsNone(project_minutes([], 300))

    def test_step_seconds_come_from_records_that_carry_a_reward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_log.jsonl"
            for rec in ({"step": 1, "reward": 0.1, "wall_time": 100.0}, {"step": 2, "reward": 0.2, "wall_time": 112.5},
                        {"step": 3, "reward": 0.3, "wall_time": 123.5}, {"step": 3, "train_runtime": 40.0, "wall_time": 124.0}):
                append_jsonl(path, rec)
            self.assertEqual(step_seconds_from_log(path), [12.5, 11.0])


def _write_run(root: Path, name: str, answer: list[float], tiers=("t1", "t5"), status: str | None = "finished") -> None:
    d = root / name
    d.mkdir(parents=True)
    for i, a in enumerate(answer):
        rec = {"call": i + 1, "rate/answer": a, "rate/abstain": 1 - a, "rate/wrong": 0.0, "rate/malformed": 0.0,
               "reward/mean_unscaled": a, "rate/p_correct_given_answer": 0.7}
        for t in tiers:
            rec.update({f"tier/{t}/answer": a, f"tier/{t}/abstain": 1 - a, f"tier/{t}/wrong": 0.0,
                        f"tier/{t}/malformed": 0.0, f"tier/{t}/mean_reward": a})
        append_jsonl(d / "reward_log.jsonl", rec)
    tier_stats = {"t1_add": dict(answer_rate=answer[-1], abstain_rate=1 - answer[-1], wrong_rate=0.1, malformed_rate=0.0,
                                 mean_reward=0.5, p_when_answering=0.8)}
    (d / "eval_summary.json").write_text(json.dumps({"modes": {"train_t1_g8": {"tiers": tier_stats}}}))
    if status is not None:
        (d / "status.json").write_text(json.dumps({"state": status}))


class TestSummarizeRuns(unittest.TestCase):
    def test_nan_aware_series_helpers(self) -> None:
        np.testing.assert_allclose(moving_average(np.array([1.0, np.nan, 3.0, 5.0]), 2), [1.0, 1.0, 3.0, 4.0])
        self.assertTrue(np.isnan(moving_average(np.array([np.nan, np.nan]), 2)).all())
        self.assertEqual(final_mean(np.array([9.0, 1.0, np.nan, 3.0]), 3), 2.0)
        self.assertTrue(np.isnan(final_mean(np.array([np.nan]), 5)))
        np.testing.assert_array_equal(series([{"a": 1}, {}, {"a": None}], "a")[:1], [1.0])

    def test_collapse_event_uses_the_same_rule_as_the_live_tracker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(Path(tmp), "none_s0", [0.4] * 10 + [0.01] * 60)
            _write_run(Path(tmp), "group_s0", [0.5] * 70)
            runs = {r.arm: r for r in load_runs(tmp)}
            self.assertEqual(collapse_event(runs["none"]), ("abstain", 60))  # 10 healthy steps + a 50-step streak
            self.assertEqual(collapse_event(runs["group"]), (None, None))

    def test_aggregation_averages_the_final_window_over_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(Path(tmp), "group_s0", [0.0] * 5 + [0.6] * 5)
            _write_run(Path(tmp), "group_s1", [0.0] * 5 + [0.8] * 5)
            (Path(tmp) / "notes").mkdir()
            runs = load_runs(tmp)
            self.assertEqual(sorted((r.arm, r.seed) for r in runs), [("group", 0), ("group", 1)])
            row = next(r for r in aggregate_training(runs, 5)
                       if (r["arm"], r["tier"], r["metric"]) == ("group", "t5", "answer"))
            self.assertAlmostEqual(row["mean"], 0.7)
            self.assertAlmostEqual(row["sd"], float(np.std([0.6, 0.8], ddof=1)))
            self.assertEqual(row["n_seeds"], 2)

    def test_status_view_for_a_sweep_in_flight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_run(Path(tmp), "group_s0", [0.5] * 30, status=None)
            _write_run(Path(tmp), "none_s0", [0.4] * 5 + [0.01] * 60, status="finished")
            (Path(tmp) / "batch_s0").mkdir()
            lines = status_lines(load_runs(tmp))
            self.assertEqual(len(lines), 4)
            by_name = {line.split()[0]: line for line in lines[1:]}
            self.assertIn("running", by_name["group_s0"])
            self.assertIn("starting", by_name["batch_s0"])
            self.assertIn("finished", by_name["none_s0"])
            self.assertIn("abstain at step", by_name["none_s0"])
            self.assertEqual(summarize_main(["--runs", tmp, "--status"]), 0)

    def test_end_to_end_writes_tables_figures_and_flags_unfinished_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs, out = Path(tmp) / "runs", Path(tmp) / "out"
            _write_run(runs, "group_s0", [0.9] * 20)
            _write_run(runs, "none_s0", [0.2] * 20, status="failed")
            self.assertEqual(summarize_main(["--runs", str(runs), "--out", str(out), "--window", "5", "--smooth", "3"]), 0)
            for name in ("summary.md", "training_final_window.csv", "eval_final.csv", "curves_answer.png",
                         "curves_abstain.png", "curves_mean_reward.png"):
                self.assertTrue((out / name).exists(), msg=name)
            text = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("WARNING none_s0: failed", text)
            self.assertIn("| group | 0.90 | 0.90 | 0.90 |", text)  # one seed, so no "± sd"
            self.assertEqual(summarize_main(["--runs", str(Path(tmp) / "missing"), "--no-plots"]), 1)


if __name__ == "__main__":
    unittest.main()
