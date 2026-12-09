"""Step 4 (GRPO course project): learn WHEN the VRU classifier should commit -- classify now or wait 0.5 s for more data
-- with GRPO-style policy gradient under the project's asymmetric rewards, for each advantage-scaling rule.

Episode (one decision moment, extract_moments.py): steps k = 0..3 have 0.5, 1, 1.5, 2 s of data and the classifier's
class probabilities. At each step the gate commits (reward +1 if the classifier's class is right, -5 if wrong) or
waits (0.5 s more data; WAIT_COST per wait). Waiting past 2 s = abstain (0). Gate: commit probability
sigmoid(theta_k . phi_k), one parameter block per step; phi = [1, logit(top prob), top - second prob, seed agreement].

Training (validation-role recordings): each step samples B moments class-balanced, G rollouts each (one group = one
moment), advantages by rule, policy gradient sum over the visited steps of (a - pi) phi, Adam. Rules (as Steps 1-3):
  group  (r - group mean) / (group std + 1e-4)       standard GRPO, TRL scale_rewards='group' (Bessel std)
  batch  (r - group mean) / (batch std + 1e-4)       TRL 'batch'
  none   r - group mean                              Dr. GRPO, TRL 'none'
  rloo   r - mean of the other G - 1
  fixed  (r - group mean) / 6                        kappa = c + 1
Evaluation (test-role recordings, never trained on by the classifier or the gate): the greedy gate (commit if pi > 0.5)
against baselines -- always classify at 0.5 s, always wait to 2 s, never commit, and confidence-threshold policies
(commit at the first step whose top probability >= tau; tau = 5/6, and tau tuned on validation) -- class-balanced
(mean over the three VRU types) and overall. -> data/results.json, data/curves.npz

    python rl_gate.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'data'                       # moments.npz in, results.json / curves.npz out
C_WRONG = 5.0
RULES = ['group', 'batch', 'none', 'rloo', 'fixed']
WAIT_COSTS = [0.0, 0.1]
SEEDS = [0, 1, 2]
B, G = 16, 8
STEPS, LR = 3000, 0.02
TYPES = ['pedestrian', 'bicycle', 'e-scooter']


def features(P, seed_pred):
    """phi (n, 4 steps, 4), predicted class (n, 4), top prob (n, 4)."""
    srt = np.sort(P, axis=2)
    top, second = srt[:, :, -1], srt[:, :, -2]
    pred = P.argmax(axis=2)
    agree = (seed_pred == pred[:, :, None]).mean(axis=2)
    q = np.clip(top, 1e-4, 1 - 1e-4)
    phi = np.stack([np.ones_like(top), np.log(q / (1 - q)), top - second, agree], axis=2)
    return phi.astype(np.float64), pred, top


class Data:
    def __init__(self, z, role):
        m = z['role'] == role
        self.P, self.label = z['probs'][m], z['labels'][m].astype(int)
        self.phi, self.pred, self.top = features(self.P, z['seed_pred'][m])
        self.correct = self.pred == self.label[:, None]
        self.view = z['viewing_deg'][m]
        self.record, self.end0 = z['record'][m], z['end0'][m]
        self.by_class = [np.flatnonzero(self.label == k) for k in range(3)]


def step_rewards(correct, wait_cost):
    """reward if committing at step k (n, 4) and abstain reward."""
    r = np.where(correct, 1.0, -C_WRONG) - wait_cost * np.arange(4)[None, :]
    return r, -wait_cost * 3


def advantages(r, rule):
    """r (B, G) -> A (B, G)."""
    m = r.mean(axis=1, keepdims=True)
    if rule == 'group':
        return (r - m) / (r.std(axis=1, ddof=1, keepdims=True) + 1e-4)
    if rule == 'batch':
        return (r - m) / (r.std(ddof=1) + 1e-4)
    if rule == 'none':
        return r - m
    if rule == 'rloo':
        return (r - m) * G / (G - 1)
    if rule == 'fixed':
        return (r - m) / (C_WRONG + 1.0)
    raise ValueError(rule)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def train(D, rule, wait_cost, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros((4, D.phi.shape[2]))
    mom, vel = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    rk, r_abs = step_rewards(D.correct, wait_cost)
    hist = []
    for it in range(STEPS):
        idx = np.concatenate([rng.choice(D.by_class[k], B // 3 + (1 if k < B % 3 else 0)) for k in range(3)])
        phi = D.phi[idx]                                         # (B, 4, f)
        pi = sigmoid(np.einsum('bkf,kf->bk', phi, theta))       # (B, 4)
        u = rng.random((len(idx), G, 4))
        commit = u < pi[:, None, :]                              # (B, G, 4)
        first = np.where(commit.any(axis=2), commit.argmax(axis=2), 4)   # step committed at, 4 = abstained
        r = np.where(first < 4, rk[idx][np.arange(len(idx))[:, None], np.minimum(first, 3)], r_abs)
        A = advantages(r, rule)
        visited = np.arange(4)[None, None, :] <= np.minimum(first, 3)[:, :, None]
        a = np.zeros_like(commit, dtype=float)
        a[np.arange(len(idx))[:, None], np.arange(G)[None, :], np.minimum(first, 3)] = (first < 4)
        coef = np.where(visited, a - pi[:, None, :], 0.0) * A[:, :, None]     # (B, G, 4)
        grad = np.einsum('bgk,bkf->kf', coef, phi) / (len(idx) * G)
        mom = b1 * mom + (1 - b1) * grad                          # Adam ascent
        vel = b2 * vel + (1 - b2) * grad ** 2
        theta += LR * (mom / (1 - b1 ** (it + 1))) / (np.sqrt(vel / (1 - b2 ** (it + 1))) + eps)
        if it % 50 == 0:
            hist.append((it, float(r.mean()), float((first < 4).mean()), float(np.mean(first[first < 4])) if (first < 4).any() else np.nan))
    return theta, np.array(hist)


def evaluate_policy(D, commit_mask, wait_cost):
    """commit_mask (n, 4) bool: commit at the first True step, else abstain. Returns metrics (overall + per class)."""
    rk, r_abs = step_rewards(D.correct, wait_cost)
    first = np.where(commit_mask.any(axis=1), commit_mask.argmax(axis=1), 4)
    done = first < 4
    k = np.minimum(first, 3)
    r = np.where(done, rk[np.arange(len(k)), k], r_abs)
    right = done & D.correct[np.arange(len(k)), k]
    wrong = done & ~D.correct[np.arange(len(k)), k]
    t = np.where(done, 0.5 * (k + 1), 2.0)

    def summ(m):
        return {'reward': float(r[m].mean()), 'commit': float(done[m].mean()), 'wrong': float(wrong[m].mean()),
                'acc_when_commit': float(right[m].sum() / max(done[m].sum(), 1)), 'abstain': float((~done[m]).mean()),
                'time_s': float(t[m].mean()), 'commit_at': [float(np.mean(first[m] == j)) for j in range(5)]}
    per = {TYPES[c]: summ(D.label == c) for c in range(3)}
    bal = {key: float(np.mean([per[c][key] for c in TYPES])) for key in ('reward', 'commit', 'wrong', 'acc_when_commit',
                                                                         'abstain', 'time_s')}
    return {'overall': summ(np.ones(len(r), bool)), 'balanced': bal, 'per_type': per, '_first': first, '_r': r}


def greedy_mask(D, theta):
    return sigmoid(np.einsum('nkf,kf->nk', D.phi, theta)) > 0.5


def tau_mask(D, tau):
    return D.top >= np.asarray(tau)[None, :] if np.ndim(tau) else D.top >= tau


def best_tau(D, wait_cost):
    grid = np.r_[np.linspace(0.34, 0.99, 66), 0.995, 0.999, 1.01]
    scores = [evaluate_policy(D, tau_mask(D, t), wait_cost)['balanced']['reward'] for t in grid]
    return float(grid[int(np.argmax(scores))])


def strip(m):
    return {k: v for k, v in m.items() if not k.startswith('_')}


def main():
    z = np.load(OUT / 'moments.npz', allow_pickle=False)
    V, T = Data(z, 'validation'), Data(z, 'test')
    print('moments: validation', len(V.label), np.bincount(V.label), '| test', len(T.label), np.bincount(T.label))
    res = {'setup': {'C_WRONG': C_WRONG, 'B': B, 'G': G, 'STEPS': STEPS, 'LR': LR, 'seeds': SEEDS,
                     'n_val': int(len(V.label)), 'n_test': int(len(T.label)),
                     'test_per_type': np.bincount(T.label).tolist(),
                     'step_accuracy_test': T.correct.mean(axis=0).tolist(),
                     'step_accuracy_test_per_type': [T.correct[T.label == c].mean(axis=0).tolist() for c in range(3)]},
           'wait_costs': {}}
    curves = {}
    for wc in WAIT_COSTS:
        out = {'baselines': {}, 'rules': {}}
        never = np.zeros_like(T.correct)
        out['baselines']['classify at 0.5 s'] = strip(evaluate_policy(T, np.c_[np.ones(len(T.label), bool), never[:, 1:]], wc))
        out['baselines']['wait to 2 s, always classify'] = strip(evaluate_policy(T, np.c_[never[:, :3], np.ones(len(T.label), bool)], wc))
        out['baselines']['never commit'] = strip(evaluate_policy(T, never, wc))
        out['baselines']['top prob >= 5/6'] = strip(evaluate_policy(T, tau_mask(T, 5 / 6), wc))
        tau = best_tau(V, wc)
        out['baselines'][f'top prob >= tau (tuned on validation, {tau:.3f})'] = strip(evaluate_policy(T, tau_mask(T, tau), wc))
        for rule in RULES:
            runs = []
            for s in SEEDS:
                theta, hist = train(V, rule, wc, s)
                m = evaluate_policy(T, greedy_mask(T, theta), wc)
                runs.append({'test': strip(m), 'theta': theta.tolist()})
                curves[f'{wc}_{rule}_{s}'] = hist
            agg = {}
            for key in ('reward', 'commit', 'wrong', 'acc_when_commit', 'abstain', 'time_s'):
                v = [x['test']['balanced'][key] for x in runs]
                agg[key] = [float(np.mean(v)), float(np.std(v))]
            out['rules'][rule] = {'balanced_mean_sd': agg, 'runs': runs}
            print(f'wait cost {wc} {rule:6s} reward {agg["reward"][0]:+.3f}±{agg["reward"][1]:.3f} commit {agg["commit"][0]:.3f}'
                  f' wrong {agg["wrong"][0]:.4f} acc|commit {agg["acc_when_commit"][0]:.3f} time {agg["time_s"][0]:.2f} s', flush=True)
        for name, m in out['baselines'].items():
            b = m['balanced']
            print(f'wait cost {wc} baseline {name:40s} reward {b["reward"]:+.3f} commit {b["commit"]:.3f} wrong {b["wrong"]:.4f}'
                  f' acc|commit {b["acc_when_commit"]:.3f} time {b["time_s"]:.2f} s', flush=True)
        res['wait_costs'][str(wc)] = out
    (OUT / 'results.json').write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / 'curves.npz', **curves)


if __name__ == '__main__':
    main()
