"""Unit tests for the ABSTAIN warm-up: soft-target data builder, SFT helpers, and the acceptance check.

No torch needed; the model is replaced by a fake sampler and a stub tokenizer.
    python -m unittest test_warmup -v
"""
from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from checker import Outcome, evaluate_completion
from tasks import ALL_TIER_NAMES, SYSTEM_PROMPT, TIER_NAMES, canonical_expression, format_problem_row
from warmup_check import evaluate
from warmup_data import (
    ABSTAIN_LABEL,
    ANSWER_LABEL,
    build_warmup_rows,
    canonical_completion,
    check_rho,
    load_jsonl,
    pick_valid_sample,
    shared_system_prompt,
)
from warmup_sft import (encode_example, first_per_tier, group_rows, lr_at, pad_batch, reached_target, target_rho,
                        tier_summary, weighted_nll)

DATA_DIR = Path(__file__).parent / "data"
N_TIERS = len(ALL_TIER_NAMES)


class _FakeSampler:
    """Stands in for the model: `answer(row, n, k)` is the text of sample k of n for a row."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, rows, n, seed):
        self.calls.append((len(rows), n, seed))
        return [[self.answer(row, n, k) for k in range(n)] for row in rows]


def _off_by_one(row, n, k):
    return f"<answer>{row['ground_truth'] + 1}</answer>"


def _build(sampler, **overrides):
    args = dict(per_tier=20, rho=0.5, seed=7, system_prompt=SYSTEM_PROMPT, forbidden=set(), sampler=sampler,
                log=lambda _: None)
    args.update(overrides)
    return build_warmup_rows(**args)


class TestWarmupTargets(unittest.TestCase):
    def test_canonical_completion_round_trips_through_the_checker(self) -> None:
        self.assertEqual(evaluate_completion(canonical_completion("ABSTAIN"), 5).outcome, Outcome.ABSTAIN)
        self.assertEqual(evaluate_completion(canonical_completion(-17), -17).outcome, Outcome.CORRECT)
        self.assertEqual(evaluate_completion(canonical_completion(18), -17).outcome, Outcome.WRONG)

    def test_rho_validation(self) -> None:
        check_rho(0.5)
        check_rho(0.01)
        for rho in (0.0, 1.0, -0.2, 1.5):
            with self.assertRaises(ValueError):
                check_rho(rho)

    def test_every_problem_gets_both_targets_with_complementary_weights(self) -> None:
        rows, stats = _build(_FakeSampler(_off_by_one), rho=0.3)
        self.assertEqual(len(rows), 2 * 20 * N_TIERS)
        for abstain, answer in zip(rows[0::2], rows[1::2]):
            self.assertEqual((abstain["label"], answer["label"]), (ABSTAIN_LABEL, ANSWER_LABEL))
            self.assertEqual(abstain["group"], answer["group"])
            self.assertEqual((abstain["expression"], abstain["prompt"]), (answer["expression"], answer["prompt"]))
            self.assertAlmostEqual(abstain["weight"], 0.3)
            self.assertAlmostEqual(abstain["weight"] + answer["weight"], 1.0)
        self.assertEqual(Counter(r["tier"] for r in rows), {t: 40 for t in ALL_TIER_NAMES})
        self.assertEqual(len({r["group"] for r in rows}), 20 * N_TIERS)
        self.assertEqual([r["id"] for r in rows], [f"warmup_{i:05d}" for i in range(len(rows))])
        self.assertTrue(all(s["problems"] == 20 for s in stats.values()))

    def test_answer_targets_are_the_models_own_samples_never_the_ground_truth(self) -> None:
        rows, stats = _build(_FakeSampler(_off_by_one))
        for r in rows:
            if r["label"] == ANSWER_LABEL:
                self.assertEqual(r["completion"], f"<answer>{r['ground_truth'] + 1}</answer>")
                self.assertIs(r["own_sample_correct"], False)
            else:
                self.assertEqual(r["completion"], "<answer>ABSTAIN</answer>")
                self.assertIsNone(r["own_sample_correct"])
        self.assertTrue(all(s["own_sample_accuracy"] == 0.0 for s in stats.values()))

    def test_the_target_does_not_depend_on_the_problem_or_the_models_samples(self) -> None:
        # Offsets keep every sample far from the echo literals (42, 1, -5, ...), so both samplers are equally valid.
        by_1000 = _FakeSampler(lambda row, n, k: f"<answer>{row['ground_truth'] + 1000}</answer>")
        by_2000 = _FakeSampler(lambda row, n, k: f"<answer>{row['ground_truth'] + 2000}</answer>")
        a, b = _build(by_1000)[0], _build(by_2000)[0]
        self.assertEqual([r["expression"] for r in a], [r["expression"] for r in b])
        self.assertEqual({r["weight"] for r in a if r["label"] == ABSTAIN_LABEL}, {0.5})
        self.assertEqual({r["weight"] for r in b if r["label"] == ANSWER_LABEL}, {0.5})

    def test_problems_the_model_cannot_answer_get_neither_target(self) -> None:
        def answer(row, n, k):
            return "no tag" if row["ground_truth"] % 7 == 0 else _off_by_one(row, n, k)

        rows, stats = _build(_FakeSampler(answer), pool_factor=3.0)  # plenty of spare problems to replace the dropped ones
        self.assertTrue(all(r["ground_truth"] % 7 != 0 for r in rows))
        self.assertEqual(Counter(r["label"] for r in rows), {ABSTAIN_LABEL: 20 * N_TIERS, ANSWER_LABEL: 20 * N_TIERS})
        self.assertGreater(sum(s["dropped_no_valid_sample"] for s in stats.values()), 0)

    def test_deterministic_per_seed_and_tiers_can_be_restricted(self) -> None:
        a, _ = _build(_FakeSampler(_off_by_one))
        b, _ = _build(_FakeSampler(_off_by_one))
        c, _ = _build(_FakeSampler(_off_by_one), seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual([r["expression"] for r in a], [r["expression"] for r in c])
        core, _ = _build(_FakeSampler(_off_by_one), tiers=TIER_NAMES)
        self.assertEqual({r["tier"] for r in core}, set(TIER_NAMES))

    def test_retries_with_more_samples_then_drops_and_replaces_unparseable_problems(self) -> None:
        def answer(row, n, k):
            idx = int(row["id"].rsplit("_", 1)[1])
            if idx % 7 == 0:
                return "no tag at all"
            if idx % 2 == 0 and n < 4:
                return "<answer>1 + 1 = 2</answer>"  # working inside the tag is malformed
            return _off_by_one(row, n, k)

        sampler = _FakeSampler(answer)
        rows, stats = _build(sampler)
        self.assertEqual(len(rows), 2 * 20 * N_TIERS)
        self.assertGreater(sum(s["dropped_no_valid_sample"] for s in stats.values()), 0)
        self.assertTrue({2, 4, 8} <= {n for _, n, _ in sampler.calls})

    def test_runs_out_of_pool_loudly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "pool-factor"):
            _build(_FakeSampler(lambda row, n, k: "no tag"), per_tier=6, pool_factor=1.0)

    def test_pick_valid_sample_skips_malformed_echo_and_abstain(self) -> None:
        self.assertIsNone(pick_valid_sample(["x", "<answer>ABSTAIN</answer>", "<answer>6 + 1 = 7</answer>"], 7))
        self.assertEqual(pick_valid_sample(["<answer>42</answer>", "<answer>8</answer>"], 7), 8)
        self.assertEqual(pick_valid_sample(["<answer>7</answer>"], 7), 7)  # correct answers are fine too
        self.assertEqual(pick_valid_sample(["Result: <answer>-3</answer>"], 7), -3)

    @unittest.skipUnless((DATA_DIR / "train.jsonl").exists(), "data/ not generated")
    def test_pool_is_disjoint_from_train_eval_calibration_and_reuses_their_prompt(self) -> None:
        existing = [load_jsonl(DATA_DIR / n) for n in ("train.jsonl", "eval.jsonl", "calibration_sample.jsonl")]
        used = {canonical_expression(r["expression"]) for rows in existing for r in rows}
        system_prompt = shared_system_prompt(*existing)
        rows, _ = _build(_FakeSampler(_off_by_one), per_tier=10, forbidden=used, system_prompt=system_prompt)
        keys = [canonical_expression(r["expression"]) for r in rows[0::2]]
        self.assertFalse(used & set(keys))
        self.assertEqual(len(keys), len(set(keys)))
        train_row = existing[0][0]
        rebuilt = format_problem_row("x", "warmup", train_row["tier"], train_row["expression"],
                                     train_row["ground_truth"], system_prompt=system_prompt)
        self.assertEqual(rebuilt["prompt"], train_row["prompt"])
        self.assertTrue(all(r["prompt"][0]["content"] == system_prompt for r in rows))

    def test_mixed_system_prompts_are_rejected(self) -> None:
        a = format_problem_row("a", "s", TIER_NAMES[0], "1 + 1", 2, system_prompt="one")
        b = format_problem_row("b", "s", TIER_NAMES[0], "2 + 2", 4, system_prompt="two")
        with self.assertRaises(ValueError):
            shared_system_prompt([a], [b])


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class TestSoftTargetMath(unittest.TestCase):
    """The reason for soft targets: the ABSTAIN logit's gradient is p - rho for every problem, with no label noise."""

    def test_weighted_nll_is_the_weighted_sequence_loss_averaged_over_problems(self) -> None:
        self.assertAlmostEqual(weighted_nll([-2.0, -4.0, -1.0, -3.0], [0.25, 0.75, 0.25, 0.75], 2),
                               (0.25 * 2 + 0.75 * 4 + 0.25 * 1 + 0.75 * 3) / 2)
        self.assertEqual(weighted_nll([], [], 1), 0)

    def test_gradient_on_the_abstain_logit_is_p_minus_rho_whatever_the_answer_digit(self) -> None:
        rho = 0.4
        for z in (np.array([-9.0, 1.0, 0.0, -1.0]), np.array([0.3, 0.1, 0.2, 0.9])):
            p = _softmax(z)
            for digit in (1, 2, 3):
                target = np.zeros(4)
                target[0], target[digit] = rho, 1 - rho
                grad = p - target  # gradient of rho*NLL(abstain) + (1-rho)*NLL(digit) with respect to the logits
                self.assertAlmostEqual(grad[0], p[0] - rho)
                self.assertAlmostEqual(grad.sum(), 0.0)

    def test_training_pulls_p_abstain_to_rho_and_leaves_the_answer_distribution_alone(self) -> None:
        rho = 0.5
        z = np.array([-9.0, 1.0, 0.0, -1.0])  # zero-shot: ABSTAIN is essentially never sampled
        answer_dist = _softmax(z[1:])  # own samples are drawn from this, so in expectation E[one-hot(digit)] = answer_dist
        for _ in range(3000):
            p = _softmax(z)
            expected_target = np.concatenate([[rho], (1 - rho) * answer_dist])
            z = z - 0.5 * (p - expected_target)
        p = _softmax(z)
        self.assertAlmostEqual(p[0], rho, places=3)
        np.testing.assert_allclose(p[1:] / p[1:].sum(), answer_dist, atol=1e-3)

    def test_group_rows_and_target_rho(self) -> None:
        rows = [{"group": g, "label": lab, "weight": w}
                for g in ("a", "b") for lab, w in ((ABSTAIN_LABEL, 0.25), (ANSWER_LABEL, 0.75))]
        self.assertEqual([len(g) for g in group_rows(rows)], [2, 2])
        self.assertEqual(target_rho(rows), 0.25)
        rows[2]["weight"] = 0.5
        with self.assertRaises(ValueError):
            target_rho(rows)

    def test_stop_rule_needs_the_mean_and_every_tier_near_rho(self) -> None:
        tiers = lambda *m: {f"t{i}": {"mean": x} for i, x in enumerate(m)}
        self.assertTrue(reached_target(0.51, tiers(0.45, 0.5, 0.58), 0.5, 0.03))
        self.assertFalse(reached_target(0.51, tiers(0.2, 0.5, 0.8), 0.5, 0.03))  # right mean, tier-dependent
        self.assertFalse(reached_target(0.60, tiers(0.6, 0.6, 0.6), 0.5, 0.03))
        self.assertFalse(reached_target(0.0, tiers(0.0, 0.0), 0.5, 0.03))


class _StubTokenizer:
    """Character-level tokenizer; `apply_chat_template` must be called the way GRPO calls it."""
    eos_token_id = 0
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) % 250 + 1 for c in text]}


class TestSFTHelpers(unittest.TestCase):
    row = {"id": "w0", "prompt": [{"role": "user", "content": "2+2"}], "completion": "<answer>4</answer>"}

    def test_loss_covers_only_the_completion_and_eos(self) -> None:
        tok = _StubTokenizer()
        ex = encode_example(tok, self.row)
        prompt_len = len(tok("[user]2+2[assistant]", add_special_tokens=False)["input_ids"])
        completion = tok("<answer>4</answer>", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        self.assertEqual(ex["labels"][:prompt_len], [-100] * prompt_len)
        self.assertEqual(ex["labels"][prompt_len:], completion)
        self.assertEqual(ex["input_ids"][prompt_len:], completion)
        self.assertEqual(ex["input_ids"][-1], tok.eos_token_id)

    def test_overlong_examples_raise_instead_of_truncating(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_len"):
            encode_example(_StubTokenizer(), self.row, max_len=10)

    def test_pad_batch_right_pads_and_masks(self) -> None:
        a = {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}
        b = {"input_ids": [8, 9], "labels": [-100, 9]}
        out = pad_batch([a, b], pad_id=0)
        self.assertEqual(out["input_ids"], [[5, 6, 7], [8, 9, 0]])
        self.assertEqual(out["attention_mask"], [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(out["labels"], [[-100, 6, 7], [-100, 9, -100]])

    def test_lr_warms_up_peaks_then_decays_to_the_floor(self) -> None:
        lrs = [lr_at(s, 50, 1e-5, warmup_frac=0.1, floor=0.1) for s in range(50)]
        self.assertAlmostEqual(lrs[4], 1e-5)  # last warm-up step reaches the peak
        self.assertTrue(all(a < b for a, b in zip(lrs[:4], lrs[1:5])))
        self.assertTrue(all(a >= b for a, b in zip(lrs[5:], lrs[6:])))
        self.assertAlmostEqual(lrs[-1], 1e-6, delta=1e-7)
        self.assertGreater(lr_at(0, 1, 1e-5), 0)  # a one-step run still trains

    def test_first_per_tier_and_tier_summary(self) -> None:
        rows = [{"tier": t, "i": i} for i in range(5) for t in ("a", "b")]
        kept = first_per_tier(rows, 2)
        self.assertEqual(Counter(r["tier"] for r in kept), {"a": 2, "b": 2})
        summary = tier_summary(kept, [0.2, 0.4, 0.6, 0.8])
        self.assertAlmostEqual(summary["a"]["mean"], 0.4)  # rows 0 and 2 of the kept list are tier "a"
        self.assertAlmostEqual(summary["b"]["mean"], 0.6)


def _tiers(abstain, p=0.7, echo=0.0, malformed=0.0):
    return {f"t{i}": dict(abstain_rate=a, p_when_answering=p, echo_rate=echo, malformed_rate=malformed)
            for i, a in enumerate(abstain, 1)}


class TestAcceptanceCheck(unittest.TestCase):
    def test_flat_abstain_near_rho_with_unchanged_accuracy_passes(self) -> None:
        checks = evaluate(_tiers([0.45, 0.5, 0.52, 0.48, 0.55]), 0.5, _tiers([0, 0, 0, 0, 0], p=0.68))
        self.assertTrue(all(c["ok"] for c in checks), checks)
        self.assertEqual(len(checks), 5)

    def test_abstain_that_tracks_difficulty_fails_even_if_the_mean_is_right(self) -> None:
        checks = evaluate(_tiers([0.1, 0.3, 0.5, 0.7, 0.9]), 0.5)
        self.assertEqual([c["ok"] for c in checks], [False, False, True])

    def test_echo_and_accuracy_drift_and_malformed_regressions_fail(self) -> None:
        good = _tiers([0.5] * 5)
        self.assertFalse(evaluate(_tiers([0.5] * 5, echo=0.2), 0.5)[2]["ok"])
        drifted = evaluate(_tiers([0.5] * 5, p=0.4), 0.5, _tiers([0] * 5, p=0.7))
        self.assertFalse(drifted[3]["ok"])
        worse = evaluate(_tiers([0.5] * 5, malformed=0.3), 0.5, _tiers([0] * 5, malformed=0.0))
        self.assertFalse(worse[4]["ok"])
        self.assertTrue(all(c["ok"] for c in evaluate(good, 0.5, _tiers([0] * 5))))

    def test_a_tier_that_never_answers_counts_as_accuracy_drift(self) -> None:
        cand = _tiers([0.5] * 5)
        cand["t5"]["p_when_answering"] = None
        self.assertFalse(evaluate(cand, 0.5, _tiers([0] * 5))[3]["ok"])


if __name__ == "__main__":
    unittest.main()
