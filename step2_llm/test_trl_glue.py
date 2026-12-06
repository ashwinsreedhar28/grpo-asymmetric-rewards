"""End-to-end exercise of `train_grpo.run()` and `check_trl_setup.main()` against stand-ins for torch / trl / datasets.

The stand-ins are injected into `sys.modules` for the duration of each test only, so no Hugging Face package is installed
or imported. They imitate the parts of TRL the glue code relies on (a config dataclass, a trainer that calls the reward
function with TRL's keyword arguments and fires `on_log` / `on_step_end` callbacks), which is enough to catch wiring
mistakes (wrong names, wrong call signatures, missing files) before a GPU job is queued. It cannot tell whether the real
TRL behaves the same way; `check_trl_setup.py` on the cluster is what checks that.

    python -m unittest test_trl_glue -v
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import check_trl_setup
import train_grpo

DATA = Path(__file__).parent / "data"


class _Tensor:
    def __matmul__(self, other):
        return self

    def sum(self):
        return self

    def __float__(self):
        return 8.0


def _fake_torch(cuda: bool = True) -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.__version__ = "2.14.1+cu126"
    mod.ones = lambda *a, **k: _Tensor()
    mod.cuda = SimpleNamespace(
        is_available=lambda: cuda, get_device_capability=lambda: (7, 0), get_device_name=lambda i=0: "Tesla V100",
        get_arch_list=lambda: ["sm_60", "sm_70", "sm_80"], max_memory_allocated=lambda: 5 * 2**30,
        get_device_properties=lambda i=0: SimpleNamespace(name="Tesla V100", total_memory=16 * 2**30))
    return mod


@dataclasses.dataclass
class FakeGRPOConfig:
    output_dir: str = "out"
    seed: int = 42
    learning_rate: float = 1e-6
    lr_scheduler_type: str = "linear"
    max_steps: int = -1
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_generations: int = 8
    max_completion_length: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    chat_template_kwargs: dict | None = None
    scale_rewards: str = "group"
    loss_type: str = "dapo"
    beta: float = 0.0
    logging_steps: int = 10
    save_strategy: str = "steps"
    report_to: str = "none"
    disable_tqdm: bool = False
    bf16: bool | None = None
    fp16: bool = False
    remove_unused_columns: bool = False
    gradient_checkpointing: bool = False
    optim: str = "adamw_torch"
    generation_batch_size: int | None = None  # note: no `shuffle_dataset`, so the glue must drop it and record that

    def __post_init__(self) -> None:
        self.generation_batch_size = self.per_device_train_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class FakeTokenizer:
    padding_side = "right"

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return "".join(m["content"] for m in messages) + "<|im_start|>assistant\n" + \
            ("<think>\n\n</think>\n\n" if not enable_thinking else "")


class FakeTrainer:
    """Calls the reward function exactly as TRL does, once per optimizer step, then fires the callbacks."""
    boom = False
    last_rewards: list = []

    def __init__(self, model, reward_funcs, args, train_dataset, callbacks=()):
        self.model_name, self.reward, self.args, self.dataset = model, reward_funcs, args, list(train_dataset)
        self.callbacks = list(callbacks)
        self.state = SimpleNamespace(global_step=0)
        self.processing_class = FakeTokenizer()
        self.model = SimpleNamespace(eval=lambda: None, config=SimpleNamespace(use_cache=False))
        self.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        self.generation_kwargs = dict(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                      max_new_tokens=args.max_completion_length, do_sample=True)
        self.saved: list[str] = []

    def train(self):
        if self.boom:
            raise RuntimeError("boom")
        g = self.args.num_generations
        prompts_per_step = self.args.generation_batch_size // g
        control = SimpleNamespace(should_training_stop=False)
        for step in range(self.args.max_steps):
            rows = [self.dataset[(step * prompts_per_step + i) % len(self.dataset)] for i in range(prompts_per_step)]
            completions, kwargs = [], {k: [] for k in rows[0] if k != "prompt"}
            for row in rows:
                for j in range(g):
                    text = ("<answer>ABSTAIN</answer>", f"<answer>{row['ground_truth']}</answer>",
                            f"<answer>{row['ground_truth'] + 1}</answer>")[j % 3]
                    completions.append([{"role": "assistant", "content": text}])
                    for k in kwargs:
                        kwargs[k].append(row[k])
            pending: dict[str, float] = {}
            FakeTrainer.last_rewards = self.reward(
                prompts=[r["prompt"] for r in rows for _ in range(g)], completions=completions,
                completion_ids=[[1]] * len(completions), trainer_state=self.state, log_extra=lambda *a: None,
                log_metric=pending.__setitem__, **kwargs)
            self.state.global_step = step + 1
            logs = {"loss": 0.0, "reward": sum(FakeTrainer.last_rewards) / len(FakeTrainer.last_rewards),
                    "entropy": 1.0, "frac_reward_zero_std": 0.0, **pending}
            for cb in self.callbacks:
                cb.on_log(self.args, self.state, control, logs=dict(logs))
            for cb in self.callbacks:
                cb.on_step_end(self.args, self.state, control)
            if control.should_training_stop:
                break

    def save_model(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.saved.append(path)


class _TrainerCallbackBase:
    """What transformers' TrainerCallback gives every subclass: a no-op for each event the trainer fires."""

    def on_log(self, args, state, control, **kwargs):
        return None

    def on_step_end(self, args, state, control, **kwargs):
        return None


def _modules(cuda: bool = True, config=FakeGRPOConfig) -> dict[str, types.ModuleType]:
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__version__ = "0.0-fake"
        m.__dict__.update(attrs)
        return m

    return {
        "torch": _fake_torch(cuda),
        "datasets": mod("datasets", Dataset=SimpleNamespace(from_list=lambda rows: list(rows))),
        "trl": mod("trl", GRPOConfig=config, GRPOTrainer=FakeTrainer),
        "transformers": mod("transformers", TrainerCallback=_TrainerCallbackBase, AutoTokenizer=FakeTokenizer),
        "accelerate": mod("accelerate"),
    }


def _canned_eval(policy, tok, rows, mode, batch, seed):
    return [["<answer>ABSTAIN</answer>"] * 8 for _ in rows]


def _args(out: str, *extra: str) -> list[str]:
    return ["--out", out, "--model", "fake_ckpt", "--train-data", str(DATA / "train.jsonl"),
            "--eval-data", str(DATA / "eval.jsonl"), "--steps", "4", "--train-limit-per-tier", "8",
            "--eval-limit-per-tier", "2", *extra]


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@unittest.skipUnless((DATA / "train.jsonl").exists(), "data/ not generated")
class TestTrainGrpoGlue(unittest.TestCase):
    def run_arm(self, arm: str, tmp: str, *extra: str, modules=None) -> Path:
        out = Path(tmp) / f"{arm}_s0"
        with mock.patch.dict(sys.modules, modules or _modules()), mock.patch.object(train_grpo, "run_mode", _canned_eval), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(train_grpo.main(["--arm", arm, *_args(str(out), *extra)]), 0)
        return out

    def test_a_full_run_writes_every_output_the_analysis_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_arm("group", tmp)
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["dropped_fields"], ["shuffle_dataset"])
            self.assertEqual(config["grpo_config_kwargs"]["scale_rewards"], "group")
            self.assertEqual(config["grpo_config_kwargs"]["top_k"], 0)
            self.assertEqual(config["train_tier_counts"]["t0_add_sub_3d_nocarry"], 8)
            self.assertEqual(config["versions"]["trl"], "0.0-fake")

            rewards = _lines(out / "reward_log.jsonl")
            self.assertEqual([r["call"] for r in rewards], [1, 2, 3, 4])
            self.assertAlmostEqual(rewards[0]["rate/abstain"], 3 / 8)  # per group of 8: 3 abstain, 3 correct, 2 wrong
            seen_tiers = {k.split("/")[1] for r in rewards for k in r if k.startswith("tier/")}
            self.assertIn("t0", seen_tiers)  # the control tier (listed last in train.jsonl) is mixed in, not left to the end

            train_log = _lines(out / "train_log.jsonl")
            self.assertEqual([r["step"] for r in train_log], [1, 2, 3, 4])
            self.assertIn("rate/answer", train_log[0])  # our log_metric values reached the trainer's log
            self.assertIn("entropy", train_log[0])

            summary = json.loads((out / "eval_summary.json").read_text(encoding="utf-8"))
            tiers = summary["modes"]["train_t1_g8"]["tiers"]
            self.assertEqual(len(tiers), 6)
            self.assertTrue(all(t["abstain_rate"] == 1.0 for t in tiers.values()))

            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertEqual((status["state"], status["steps_done"], status["peak_gpu_gb"]), ("finished", 4, 5.0))
            self.assertFalse(status["stopped_by_time_budget"])

    def test_each_arm_reaches_the_trainer_with_the_right_scale_and_reward_multiplier(self) -> None:
        expected = {"group": ("group", 1.0), "batch": ("batch", 1.0), "none": ("none", 1.0),
                    "fixed": ("none", 1 / 6), "rloo": ("none", 8 / 7)}
        for arm, (scale_rewards, multiplier) in expected.items():
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as tmp:
                out = self.run_arm(arm, tmp)
                kwargs = json.loads((out / "config.json").read_text(encoding="utf-8"))["grpo_config_kwargs"]
                self.assertEqual(kwargs["scale_rewards"], scale_rewards)
                # the fake trainer's last batch cycles abstain / correct / wrong: 0, +1, -5 before the multiplier
                self.assertAlmostEqual(FakeTrainer.last_rewards[0], 0.0)
                self.assertAlmostEqual(FakeTrainer.last_rewards[1], multiplier)
                self.assertAlmostEqual(FakeTrainer.last_rewards[2], -5 * multiplier)

    def test_time_budget_stops_early_but_still_evaluates_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_arm("none", tmp, "--time-budget-min", "0.000001")
            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertTrue(status["stopped_by_time_budget"])
            self.assertEqual(status["steps_done"], 1)
            self.assertTrue((out / "eval_summary.json").exists())

    def test_a_crash_leaves_a_failed_status_and_still_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(FakeTrainer, "boom", True):
            out = Path(tmp) / "group_s0"
            with mock.patch.dict(sys.modules, _modules()), contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(RuntimeError):
                train_grpo.main(["--arm", "group", *_args(str(out))])
            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "failed")
            self.assertIn("boom", status["error"])

    def test_a_trl_without_a_required_field_fails_loudly_and_a_missing_gpu_is_refused(self) -> None:
        no_top_k = dataclasses.make_dataclass("NoTopK", [(f.name, f.type, f) for f in dataclasses.fields(FakeGRPOConfig)
                                                         if f.name != "top_k"], bases=())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "group_s0"
            with mock.patch.dict(sys.modules, _modules(config=no_top_k)), self.assertRaisesRegex(RuntimeError, "top_k"):
                train_grpo.main(["--arm", "group", *_args(str(out))])
            self.assertEqual(json.loads((out / "status.json").read_text(encoding="utf-8"))["state"], "failed")
            with mock.patch.dict(sys.modules, _modules(cuda=False)), self.assertRaises(SystemExit):
                train_grpo.main(["--arm", "group", *_args(str(Path(tmp) / "cpu_s0"))])


@unittest.skipUnless((DATA / "train.jsonl").exists(), "data/ not generated")
class TestPreflightGlue(unittest.TestCase):
    def preflight(self, **module_kwargs) -> tuple[int, str]:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, _modules(**module_kwargs)), \
                mock.patch.object(train_grpo, "run_mode", _canned_eval), contextlib.redirect_stdout(buf):
            code = check_trl_setup.main(["--model", "fake_ckpt", "--data-dir", str(DATA), "--out", str(Path(tmp) / "chk"),
                                         "--steps", "3"])
        return code, buf.getvalue()

    def test_every_check_passes_against_a_well_behaved_trl(self) -> None:
        code, text = self.preflight()
        self.assertEqual(code, 0, msg=text)
        self.assertNotIn("FAIL", text)
        for needle in ("libraries import", "a CUDA matmul runs", "keeps the intended settings", "empty think block",
                       "a real GRPO run completes", "T=1.0, top_p=1.0, top_k=0", "per-tier rates", "checks passed"):
            self.assertIn(needle, text)
        self.assertEqual(text.count("GRPOConfig for arm"), 5)

    def test_a_missing_gpu_is_reported_as_a_failure(self) -> None:
        code, text = self.preflight(cuda=False)
        self.assertEqual(code, 1)
        self.assertIn("FAIL  a CUDA device is visible", text)

    def test_a_trl_that_silently_ignores_scale_rewards_is_caught(self) -> None:
        @dataclasses.dataclass
        class IgnoresScaleRewards(FakeGRPOConfig):
            def __post_init__(self) -> None:
                super().__post_init__()
                self.scale_rewards = "group"  # whatever we ask for, the trainer would normalise per group

        code, text = self.preflight(config=IgnoresScaleRewards)
        self.assertEqual(code, 1)
        failed = [line for line in text.splitlines() if line.startswith("FAIL")]
        self.assertEqual(len(failed), 4, msg=text)  # every arm except `group` is affected
        self.assertTrue(all("keeps the intended settings" in line and "scale_rewards='group'" in line for line in failed))


if __name__ == "__main__":
    unittest.main()
