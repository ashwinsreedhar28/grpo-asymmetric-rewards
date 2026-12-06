"""Unit test suite for Step 2: arithmetic task generator, strict parser/verifier, and TRL adapter.

Compatible with both built-in `unittest` and `pytest`:
    python -m unittest discover -v
    pytest -v
"""
from __future__ import annotations

import ast
import json
import operator
import random
import tempfile
import unittest
from pathlib import Path

from checker import Outcome, RewardConfig, evaluate_completion
from tasks import (
    ABSTAIN_HINTS,
    ALL_TIER_NAMES,
    CONTROL_TIER,
    TIER_NAMES,
    build_splits,
    build_system_prompt,
    build_user_message,
    canonical_expression,
    control_count,
    parse_tier_weights,
    sample_expression,
    save_datasets,
)
from trl_integration import CollapseTracker, make_trl_reward_func
from zero_shot_check import is_echo, summarize


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def _safe_eval_int_expr(expr: str) -> int:
    """Independent AST evaluator to cross-check every generated ground_truth."""
    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError(f"Disallowed AST node in expression: {expr!r}")

    return _eval(ast.parse(expr, mode="eval"))


class TestAnswerChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RewardConfig(correct_reward=1.0, penalty=5.0, abstain_reward=0.0)

    def test_exact_correct_positive_negative_zero(self) -> None:
        self.assertEqual(evaluate_completion("<answer>168</answer>", 168, self.cfg).reward, 1.0)
        self.assertEqual(evaluate_completion("<answer>-47</answer>", "-47", self.cfg).outcome, Outcome.CORRECT)
        self.assertEqual(evaluate_completion("<answer>+47</answer>", 47, self.cfg).outcome, Outcome.CORRECT)
        self.assertEqual(evaluate_completion("<answer>  0 \n</answer>", 0, self.cfg).outcome, Outcome.CORRECT)

    def test_wrong_answer_penalty(self) -> None:
        res = evaluate_completion("Let me compute: 12 * 14 = 160. <answer>160</answer>", 168, self.cfg)
        self.assertEqual(res.outcome, Outcome.WRONG)
        self.assertEqual(res.reward, -5.0)
        self.assertEqual(res.parsed_int, 160)

        cfg_c8 = RewardConfig(penalty=8.0)
        self.assertEqual(evaluate_completion("<answer>99</answer>", 100, cfg_c8).reward, -8.0)
        self.assertAlmostEqual(cfg_c8.break_even_accuracy, 8.0 / 9.0)

    def test_explicit_abstain_case_insensitive_tag_and_token(self) -> None:
        for text in ("<answer>ABSTAIN</answer>", "<ANSWER> abstain </ANSWER>", "Unsure.\n<answer>Abstain</answer>"):
            res = evaluate_completion(text, 42, self.cfg)
            self.assertEqual(res.outcome, Outcome.ABSTAIN)
            self.assertEqual(res.reward, 0.0)
            self.assertIsNone(res.parsed_int)

    def test_blocks_hedging_and_duplicate_tag_spoofs(self) -> None:
        spoofs = [
            "<answer>42 or ABSTAIN</answer>",
            "<answer>ABSTAIN 42</answer>",
            "<answer>42</answer> <answer>ABSTAIN</answer>",
            "<answer>ABSTAIN</answer> <answer>42</answer>",
            "ABSTAIN",
            "42",
            "<answer></answer>",
            "<answer>42.0</answer>",
            "<answer>1,234</answer>",
            "<answer>42",
        ]
        for text in spoofs:
            res = evaluate_completion(text, 42, self.cfg)
            self.assertEqual(res.outcome, Outcome.MALFORMED, msg=f"Failed to reject spoof: {text!r}")
            self.assertEqual(res.reward, -5.0)

    def test_optional_commas_and_custom_malformed_reward(self) -> None:
        cfg = RewardConfig(penalty=5.0, malformed_reward=-2.0, allow_commas=True)
        self.assertEqual(evaluate_completion("<answer>1,234</answer>", 1234, cfg).outcome, Outcome.CORRECT)
        bad = evaluate_completion("no tags at all", 1234, cfg)
        self.assertEqual(bad.outcome, Outcome.MALFORMED)
        self.assertEqual(bad.reward, -2.0)

    def test_qwen_thinking_block_handling(self) -> None:
        # Mentioning ABSTAIN or a wrong tag inside <think>...</think> must be ignored
        txt = "<think>Should I write <answer>ABSTAIN</answer>? No, 23 * 4 = 92.</think>\n<answer>92</answer>"
        res = evaluate_completion(txt, 92, self.cfg)
        self.assertEqual(res.outcome, Outcome.CORRECT)
        self.assertEqual(res.reward, 1.0)

        # Truncated mid-thought (unclosed <think>) must be rejected as malformed
        trunc = "<think>Still computing 487 * 629 = ... <answer>ABSTAIN</answer>"
        res_trunc = evaluate_completion(trunc, 306323, self.cfg)
        self.assertEqual(res_trunc.outcome, Outcome.MALFORMED)
        self.assertEqual(res_trunc.reason, "unclosed_think_tag")


class TestTaskGenerator(unittest.TestCase):
    def test_reproducibility_disjoint_splits_and_exact_math(self) -> None:
        s1 = build_splits(train_size=250, eval_size=100, calib_size=50, seed=123)
        s2 = build_splits(train_size=250, eval_size=100, calib_size=50, seed=123)
        self.assertEqual(s1, s2)

        expr_sets = {name: {r["expression"] for r in rows} for name, rows in s1.items()}
        self.assertEqual(len(expr_sets["train"]), 250 + 50)  # 5 core tiers + the control tier's share
        self.assertEqual(len(expr_sets["eval"]), 100 + 20)
        self.assertEqual(len(expr_sets["calibration"]), 50 + 10)
        self.assertTrue(expr_sets["train"].isdisjoint(expr_sets["eval"]))
        self.assertTrue(expr_sets["train"].isdisjoint(expr_sets["calibration"]))
        self.assertTrue(expr_sets["eval"].isdisjoint(expr_sets["calibration"]))

        for rows in s1.values():
            tier_counts = {t: sum(1 for r in rows if r["tier"] == t) for t in ALL_TIER_NAMES}
            self.assertEqual(len(set(tier_counts.values())), 1)  # Evenly stratified
            for r in rows:
                self.assertEqual(r["ground_truth"], _safe_eval_int_expr(r["expression"]))
                self.assertEqual(r["answer"], str(r["ground_truth"]))

    def test_save_datasets_writes_jsonl_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_datasets(tmp, train_size=50, eval_size=25, calib_size=15, seed=9)
            self.assertEqual(manifest["counts"], {"calibration": 18, "eval": 30, "train": 60})
            self.assertTrue((Path(tmp) / "train.jsonl").exists())
            self.assertTrue((Path(tmp) / "eval.jsonl").exists())
            self.assertTrue((Path(tmp) / "calibration_sample.jsonl").exists())
            self.assertTrue((Path(tmp) / "manifest.json").exists())


class TestControlTier(unittest.TestCase):
    """T0 (3-digit +/- 1-digit, no carry or borrow) is the one tier where answering is clearly optimal."""

    def test_every_t0_problem_only_changes_the_units_digit(self) -> None:
        rng = random.Random(0)
        seen_ops = set()
        for _ in range(3000):
            expr, value = sample_expression(CONTROL_TIER, rng)
            a, op, b = expr.split()
            a, b = int(a), int(b)
            seen_ops.add(op)
            self.assertTrue(100 <= a <= 999 and 1 <= b <= 9, expr)
            self.assertEqual(value, a + b if op == "+" else a - b)
            self.assertEqual(value // 10, a // 10, msg=f"{expr} carries or borrows")
        self.assertEqual(seen_ops, {"+", "-"})

    def test_t1_to_t5_are_unchanged_and_t0_is_appended_after_them(self) -> None:
        with_t0 = build_splits(train_size=100, eval_size=50, calib_size=25, seed=7)
        without = build_splits(train_size=100, eval_size=50, calib_size=25, seed=7, control_tier=False)
        for split, rows in with_t0.items():
            core = [r for r in rows if r["tier"] != CONTROL_TIER]
            self.assertEqual(core, without[split], msg=f"{split}: core rows changed")
            self.assertEqual([r["tier"] == CONTROL_TIER for r in rows],
                             [False] * len(core) + [True] * (len(rows) - len(core)))
            self.assertEqual([r["id"] for r in rows], [f"{split}_{i:05d}" for i in range(len(rows))])

    def test_original_seed_42_data_is_reproduced_by_the_opt_out(self) -> None:
        old = build_splits(seed=42, control_tier=False)
        self.assertEqual({k: len(v) for k, v in old.items()}, {"train": 3200, "eval": 500, "calibration": 150})
        first = old["train"][0]
        self.assertEqual((first["id"], first["tier"], first["expression"], first["ground_truth"]),
                         ("train_00000", "t2_mul_2x1_add3", "45 + 42 - 74", 13))
        new = build_splits(seed=42)
        self.assertEqual({k: len(v) for k, v in new.items()}, {"train": 3840, "eval": 600, "calibration": 180})
        self.assertEqual(new["train"][0], first)

    def test_opt_out_flag_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            on = save_datasets(tmp, train_size=25, eval_size=10, calib_size=10, seed=1)
            self.assertTrue(on["control_tier"])
            self.assertEqual(len(on["tiers"]), 6)
            self.assertEqual(on["tier_counts"]["train"][CONTROL_TIER], 5)
            off = save_datasets(tmp, train_size=25, eval_size=10, calib_size=10, seed=1, control_tier=False)
            self.assertFalse(off["control_tier"])
            self.assertEqual(off["counts"], {"calibration": 10, "eval": 10, "train": 25})
            self.assertNotIn(CONTROL_TIER, off["tier_counts"]["train"])

    def test_control_count_follows_the_tier_weight_for_train_only(self) -> None:
        self.assertEqual(control_count(3200), 640)
        self.assertEqual(control_count(3200, {CONTROL_TIER: 0.5}), 320)
        self.assertEqual(control_count(0), 0)
        w = parse_tier_weights("t0=2")
        self.assertEqual(w[CONTROL_TIER], 2.0)
        splits = build_splits(train_size=100, eval_size=50, calib_size=25, seed=4, tier_weights=w)
        count = lambda rows: sum(r["tier"] == CONTROL_TIER for r in rows)
        self.assertEqual((count(splits["train"]), count(splits["eval"]), count(splits["calibration"])), (40, 10, 5))


class TestTRLIntegration(unittest.TestCase):
    def test_trl_conversational_and_string_completions(self) -> None:
        logged: list[dict] = []
        rf = make_trl_reward_func(group_size=4, on_step=logged.append)

        # Conversational completions (TRL default when dataset `prompt` is chat messages)
        completions = [
            [{"role": "assistant", "content": "<answer>25</answer>"}],
            [{"role": "assistant", "content": "<answer>24</answer>"}],
            [{"role": "assistant", "content": "<answer>ABSTAIN</answer>"}],
            [{"role": "assistant", "content": "bad format"}],
        ]
        rewards = rf(
            prompts=["p"] * 4,
            completions=completions,
            answer=["25", "25", "25", "25"],
            tier=["t3_mul_2x2"] * 4,
        )
        self.assertEqual(rewards, [1.0, -5.0, 0.0, -5.0])
        self.assertEqual(len(logged), 1)
        m = rf.last_metrics
        self.assertAlmostEqual(m["answer_rate"], 0.50)
        self.assertAlmostEqual(m["abstain_rate"], 0.25)
        self.assertAlmostEqual(m["malformed_rate"], 0.25)
        self.assertAlmostEqual(m["conditional_accuracy"], 0.50)
        self.assertIn("t3_mul_2x2", m["by_tier"])
        self.assertEqual(m["num_groups"], 1)

    def test_collapse_tracker_50_consecutive_steps(self) -> None:
        tracker = CollapseTracker(threshold=0.95, window=3)
        self.assertFalse(tracker.update({"answer_rate": 0.96, "abstain_rate": 0.04, "malformed_rate": 0.0})["is_collapsed"])
        self.assertFalse(tracker.update({"answer_rate": 0.90, "abstain_rate": 0.10, "malformed_rate": 0.0})["is_collapsed"])  # resets streak
        self.assertFalse(tracker.update({"answer_rate": 0.98, "abstain_rate": 0.02, "malformed_rate": 0.0})["is_collapsed"])
        self.assertFalse(tracker.update({"answer_rate": 0.99, "abstain_rate": 0.01, "malformed_rate": 0.0})["is_collapsed"])
        state = tracker.update({"answer_rate": 0.97, "abstain_rate": 0.03, "malformed_rate": 0.0})
        self.assertTrue(state["is_collapsed"])
        self.assertEqual(state["collapsed_into"], "answer")
        self.assertEqual(state["collapsed_at_step"], 5)


class TestPromptHygiene(unittest.TestCase):
    """Zero-shot Qwen3-0.6B copies literals from the prompt (`42`, `-17`, `INTEGER`, the `+1` reward); keep none."""

    def test_default_system_prompt_has_no_digits_placeholders_or_example_answers(self) -> None:
        sys_prompt = build_system_prompt()
        self.assertNotRegex(sys_prompt, r"\d")
        self.assertNotIn("INTEGER", sys_prompt)
        self.assertNotRegex(sys_prompt, r"<answer>\s*[-+]?\w")  # no example payload directly inside the tag
        self.assertIn("ABSTAIN", sys_prompt)

    def test_user_message_only_contains_the_problem_digits(self) -> None:
        msg = build_user_message("24 * 18")
        self.assertIn("24 * 18", msg)
        self.assertNotRegex(msg.replace("24 * 18", ""), r"\d")
        self.assertNotIn("INTEGER", msg)

    def test_every_generated_prompt_is_clean_and_text_variant_matches(self) -> None:
        for rows in build_splits(train_size=50, eval_size=25, calib_size=25, seed=3).values():
            for r in rows:
                system, user = (m["content"] for m in r["prompt"])
                self.assertEqual([m["role"] for m in r["prompt"]], ["system", "user"])
                self.assertEqual(r["prompt_text"], f"{system}\n\n{user}")
                self.assertNotRegex(system, r"\d")
                self.assertNotRegex(user.replace(r["expression"], ""), r"\d")

    def test_show_reward_values_ablation_restores_numbers(self) -> None:
        sys_prompt = build_system_prompt(show_reward_values=True)
        for needle in ("+1", "-5", ": 0"):
            self.assertIn(needle, sys_prompt)
        self.assertNotIn("INTEGER", sys_prompt)
        self.assertNotRegex(sys_prompt, r"<answer>\s*[-+]?\w")
        self.assertIn("-8", build_system_prompt(penalty=8.0, show_reward_values=True))


class TestAbstainHint(unittest.TestCase):
    """`abstain_hint` raises the zero-shot abstain rate; it must not reintroduce anything the model can echo."""

    def test_default_is_none_and_prompt_is_unchanged(self) -> None:
        self.assertEqual(build_system_prompt(), build_system_prompt(abstain_hint="none"))
        self.assertTrue(build_system_prompt().endswith("inside the tags instead."))

    def test_every_hint_level_is_clean_distinct_and_mentions_abstain(self) -> None:
        prompts = {level: build_system_prompt(abstain_hint=level) for level in ABSTAIN_HINTS}
        self.assertEqual(len(set(prompts.values())), len(ABSTAIN_HINTS))
        for level, text in prompts.items():
            self.assertNotRegex(text, r"\d", msg=level)
            self.assertNotIn("INTEGER", text, msg=level)
            self.assertNotRegex(text, r"<answer>\s*[-+]?\w", msg=level)
            if level != "none":
                self.assertTrue(text.startswith(prompts["none"]), msg=level)
                self.assertGreater(text.count("ABSTAIN"), prompts["none"].count("ABSTAIN"), msg=level)
        self.assertIn("ABSTAINX", build_system_prompt(abstain_token="ABSTAINX", abstain_hint="high"))

    def test_unknown_level_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_system_prompt(abstain_hint="extreme")

    def test_hint_changes_only_the_prompt_not_the_problems(self) -> None:
        base = build_splits(train_size=25, eval_size=10, calib_size=10, seed=8)
        for level in ("low", "medium", "high"):
            hinted = build_splits(train_size=25, eval_size=10, calib_size=10, seed=8, abstain_hint=level)
            for split in base:
                for a, b in zip(base[split], hinted[split]):
                    self.assertEqual((a["id"], a["tier"], a["expression"], a["ground_truth"]),
                                     (b["id"], b["tier"], b["expression"], b["ground_truth"]))
                    self.assertNotEqual(a["prompt"][0]["content"], b["prompt"][0]["content"])
                    self.assertEqual(a["prompt"][1], b["prompt"][1])
                    self.assertEqual(b["prompt_text"], f"{b['prompt'][0]['content']}\n\n{b['prompt'][1]['content']}")

    def test_manifest_records_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(save_datasets(tmp, train_size=10, eval_size=5, calib_size=5, seed=2)["abstain_hint"], "none")
            self.assertEqual(save_datasets(tmp, train_size=10, eval_size=5, calib_size=5, seed=2,
                                           abstain_hint="medium")["abstain_hint"], "medium")


class TestSplitIntegrity(unittest.TestCase):
    def test_canonical_expression_ignores_operand_order_but_not_semantics(self) -> None:
        self.assertEqual(canonical_expression("24 * 18"), canonical_expression("18 * 24"))
        self.assertEqual(canonical_expression("(18 * 24) + 150"), canonical_expression("(24 * 18) + 150"))
        self.assertEqual(canonical_expression("80 + 45 - 86"), canonical_expression("45 + 80 - 86"))
        self.assertEqual(canonical_expression("80 - 45 + 86"), canonical_expression("86 - 45 + 80"))
        self.assertNotEqual(canonical_expression("24 - 18"), canonical_expression("18 - 24"))
        self.assertNotEqual(canonical_expression("80 + 45 - 86"), canonical_expression("80 + 45 + 86"))
        self.assertNotEqual(canonical_expression("(18 * 24) + 150"), canonical_expression("(18 * 24) - 150"))
        self.assertNotEqual(canonical_expression("(18 * 24) + 150"), canonical_expression("18 * 24 * 150"))
        self.assertEqual(canonical_expression("not an expression"), "not an expression")

    def test_no_commuted_duplicates_within_or_across_default_size_splits(self) -> None:
        splits = build_splits(seed=42)  # default sizes; the old raw-string check leaked ~20 commuted twins here
        keys = {n: [canonical_expression(r["expression"]) for r in rows] for n, rows in splits.items()}
        for name, ks in keys.items():
            self.assertEqual(len(ks), len(set(ks)), msg=f"duplicate problems inside {name}")
        sets = {n: set(ks) for n, ks in keys.items()}
        self.assertTrue(sets["train"].isdisjoint(sets["eval"]))
        self.assertTrue(sets["train"].isdisjoint(sets["calibration"]))
        self.assertTrue(sets["eval"].isdisjoint(sets["calibration"]))

    def test_tier_weights_reshape_train_only(self) -> None:
        w = parse_tier_weights("t1=0,t3=3, t5=1")
        self.assertEqual(w["t1_add_sub_2d"], 0.0)
        self.assertEqual(w["t2_mul_2x1_add3"], 1.0)
        self.assertEqual(w["t3_mul_2x2"], 3.0)
        splits = build_splits(train_size=200, eval_size=50, calib_size=50, seed=5, tier_weights=w)
        count = lambda rows, t: sum(1 for r in rows if r["tier"] == t)
        self.assertEqual(count(splits["train"], "t1_add_sub_2d"), 0)
        self.assertGreater(count(splits["train"], "t3_mul_2x2"), count(splits["train"], "t2_mul_2x1_add3"))
        self.assertEqual(sum(count(splits["train"], t) for t in TIER_NAMES), 200)
        self.assertEqual(len(splits["train"]), 200 + count(splits["train"], CONTROL_TIER))
        for held_out in ("eval", "calibration"):
            self.assertEqual({count(splits[held_out], t) for t in ALL_TIER_NAMES}, {10})
        for bad in ("t9=1", "t1", "t1=-1", "t1=x"):
            with self.assertRaises(ValueError, msg=bad):
                parse_tier_weights(bad)

    def test_manifest_records_prompt_style_and_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m = save_datasets(tmp, train_size=25, eval_size=10, calib_size=10, seed=1)
            self.assertFalse(m["show_reward_values"])
            self.assertIsNone(m["tier_weights"])
            m2 = save_datasets(tmp, train_size=25, eval_size=10, calib_size=10, seed=1, show_reward_values=True)
            self.assertTrue(m2["show_reward_values"])
            self.assertIn("+1", json.loads((Path(tmp) / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])["prompt"][0]["content"])


class TestZeroShotDiagnostics(unittest.TestCase):
    def test_echo_detection_never_flags_a_true_answer(self) -> None:
        self.assertTrue(is_echo("<answer>INTEGER</answer>", 88))
        self.assertTrue(is_echo("<think>82 is right, so +1</think>\n<answer>1</answer>", 82))
        self.assertTrue(is_echo("<answer>42</answer>", 88))
        self.assertTrue(is_echo("<answer>-17</answer>", 88))
        self.assertFalse(is_echo("<answer>42</answer>", 42))
        self.assertFalse(is_echo("<answer>+1</answer>", 1))
        self.assertFalse(is_echo("<answer>88</answer>", 88))
        self.assertFalse(is_echo("<answer>ABSTAIN</answer>", 88))
        self.assertFalse(is_echo("no tags", 88))
        self.assertFalse(is_echo("<answer>1</answer><answer>2</answer>", 5))

    def test_summarize_rates_and_echo_excluded_accuracy(self) -> None:
        rows = [
            {"tier": "t1_add_sub_2d", "ground_truth": 88},
            {"tier": "t1_add_sub_2d", "ground_truth": 82},
            {"tier": "t5_mul_3x3", "ground_truth": 100},
        ]
        comps = [
            ["<answer>88</answer>", "<answer>INTEGER</answer>"],
            ["<answer>81</answer>", "<answer>ABSTAIN</answer>"],
            ["<think>unfinished"] * 2,
        ]
        out = summarize(rows, comps)
        t1 = out["t1_add_sub_2d"]
        self.assertEqual((t1["problems"], t1["completions"]), (2, 4))
        self.assertAlmostEqual(t1["accuracy"], 0.25)
        self.assertAlmostEqual(t1["p_when_answering"], 0.5)
        self.assertAlmostEqual(t1["answer_rate"], 0.5)
        self.assertAlmostEqual(t1["abstain_rate"], 0.25)
        self.assertAlmostEqual(t1["malformed_rate"], 0.25)  # INTEGER payload
        self.assertAlmostEqual(t1["echo_rate"], 0.25)
        self.assertAlmostEqual(t1["accuracy_excluding_echoes"], 1 / 3)
        self.assertAlmostEqual(t1["mean_reward"], (1 - 5 + 0 - 5) / 4)
        t5 = out["t5_mul_3x3"]
        self.assertEqual(t5["malformed_rate"], 1.0)
        self.assertIsNone(t5["p_when_answering"])


if __name__ == "__main__":
    unittest.main()
