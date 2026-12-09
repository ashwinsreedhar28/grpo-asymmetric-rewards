"""Step 4 figures and extra numbers from data/{moments.npz, results.json, curves.npz} (figures -> figures/,
numbers -> data/analysis.json). The example figure also reads the 2 s V-T windows from the classifier's data folder:
set VRU_CLASSIFIER_DIR to the vru-radar-classifier analysis folder (directvt_2026-11-27).
  figures/fig_step4_calibration.png  accuracy vs classifier confidence per window length (test), where it is confidently wrong
  figures/fig_step4_rules.png        reward / wrong commits / time per rule and baseline, both wait costs
  figures/fig_step4_curves.png       training reward per rule
  figures/fig_step4_examples.png     test moments: the 2 s V-T, the class probabilities at each step, what each gate did
  analysis.json              boundary accuracy per rule (vs 5/6), who waits / abstains by VRU type and viewing band,
                             what waiting fixes
    python report.py"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os

import rl_gate as R

HERE = Path(__file__).resolve().parent
OUT = R.OUT
FIG = HERE / 'figures'
CLS = Path(os.environ.get('VRU_CLASSIFIER_DIR', HERE))
plt.rcParams.update({'font.family': 'Arial', 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
COL = {'group': '#c8414e', 'batch': '#eb6834', 'none': '#2a78d6', 'rloo': '#1baf7a', 'fixed': '#7e57c2'}
TCOL = ['#2a78d6', '#eb6834', '#1baf7a']
VB = [(0, 45, 'away'), (45, 80, 'oblique away'), (80, 100, 'tangential'), (100, 135, 'oblique appr.'), (135, 181, 'approach')]


def calibration_fig(T):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    edges = np.array([0.34, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0001])
    mid = np.arange(len(edges) - 1)
    for k, L in enumerate(['0.5 s', '1 s', '1.5 s', '2 s']):
        b = np.digitize(T.top[:, k], edges) - 1
        acc = [T.correct[b == i, k].mean() if (b == i).sum() >= 20 else np.nan for i in mid]
        axs[0].plot(mid, acc, 'o-', label=L, color=plt.cm.viridis(k / 3.5))
    axs[0].axhline(5 / 6, color='k', ls='--', lw=1)
    axs[0].text(0.1, 5 / 6 + 0.01, 'break-even 5/6', fontsize=8)
    axs[0].set_xticks(mid, [f'{edges[i]:.2f}-\n{min(edges[i + 1], 1):.3f}' for i in mid], fontsize=7)
    axs[0].set_xlabel('classifier confidence (top class probability)')
    axs[0].set_ylabel('accuracy')
    axs[0].legend(title='data so far', fontsize=8, frameon=False)
    axs[0].set_title('Confidence vs accuracy (test moments)')
    # what waiting fixes: wrong at 0.5 s -> right at 2 s, by confidence at 0.5 s
    w0 = ~T.correct[:, 0]
    for c in range(3):
        m = w0 & (T.label == c)
        axs[1].bar(c - 0.2, m.sum(), 0.4, color=TCOL[c], alpha=0.45)
        axs[1].bar(c + 0.2, (m & T.correct[:, 3]).sum(), 0.4, color=TCOL[c])
    axs[1].set_xticks(range(3), R.TYPES)
    axs[1].set_ylabel('test moments')
    axs[1].set_title('Wrong at 0.5 s (light) and of those right at 2 s (dark)')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_calibration.png', dpi=160)
    plt.close(fig)


def rules_fig(res):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
    for row, wc in enumerate(['0.0', '0.1']):
        o = res['wait_costs'][wc]
        names = list(o['rules']) + ['classify at 0.5 s', 'wait to 2 s, always classify', 'top prob >= 5/6',
                                    next(k for k in o['baselines'] if k.startswith('top prob >= tau'))]
        lab = [n if n in o['rules'] else {'classify at 0.5 s': 'always 0.5 s', 'wait to 2 s, always classify': 'always 2 s',
                                          'top prob >= 5/6': 'conf ≥ 5/6'}.get(n, 'conf ≥ τ (tuned)') for n in names]
        for ax, key, title in zip(axs[row], ('reward', 'wrong', 'time_s'),
                                  ('mean reward (class-balanced)', 'wrong commits (share of moments)', 'decision time (s)')):
            vals, errs, cols = [], [], []
            for n in names:
                if n in o['rules']:
                    m, s = o['rules'][n]['balanced_mean_sd'][key]
                    cols.append(COL[n])
                else:
                    m, s = o['baselines'][n]['balanced'][key], 0.0
                    cols.append('#9a9890')
                vals.append(m)
                errs.append(s)
            ax.bar(range(len(names)), vals, yerr=errs, color=cols, capsize=3)
            ax.set_xticks(range(len(names)), lab, rotation=40, ha='right', fontsize=8)
            ax.set_title(f'{title}, wait cost {wc}', fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_rules.png', dpi=160)
    plt.close(fig)


def curves_fig():
    c = np.load(OUT / 'curves.npz')
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, wc in zip(axs, ('0.0', '0.1')):
        for rule in R.RULES:
            h = np.mean([c[f'{wc}_{rule}_{s}'] for s in R.SEEDS], axis=0)
            ax.plot(h[:, 0], h[:, 1], color=COL[rule], label=rule, lw=1.4)
        ax.set_xlabel('training step')
        ax.set_ylabel('mean reward of the training rollouts')
        ax.set_title(f'wait cost {wc}')
    axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_curves.png', dpi=160)
    plt.close(fig)


def analysis(T, res):
    out = {}
    for wc in ('0.0', '0.1'):
        o = res['wait_costs'][wc]
        out[wc] = {}
        for rule in R.RULES:
            theta = np.array(o['rules'][rule]['runs'][0]['theta'])
            pi = R.sigmoid(np.einsum('nkf,kf->nk', T.phi, theta))
            m = R.evaluate_policy(T, pi > 0.5, float(wc))
            first = m['_first']
            # boundary accuracy: accuracy of the committed decisions whose commit probability was closest to 0.5
            k = np.minimum(first, 3)
            done = first < 4
            p_at = pi[np.arange(len(k)), k]
            sel = done & (p_at <= np.quantile(p_at[done], 0.1)) if done.any() else done
            per_view = {}
            for v0, v1, name in VB:
                mv = (T.view >= v0) & (T.view < v1)
                per_view[name] = {'n': int(mv.sum()), 'abstain': float((first[mv] == 4).mean()),
                                  'time_s': float(np.where(done[mv], 0.5 * (k[mv] + 1), 2.0).mean()),
                                  'wrong': float((done[mv] & ~T.correct[np.flatnonzero(mv), k[mv]]).mean())}
            out[wc][rule] = {'boundary_accuracy': float(T.correct[np.flatnonzero(sel), k[sel]].mean()) if sel.any() else None,
                             'commit_at_step': [float(np.mean(first == j)) for j in range(5)],
                             'per_type': {t: strip_first(m['per_type'][t]) for t in R.TYPES}, 'per_view': per_view}
    w0 = ~T.correct[:, 0]
    out['waiting_fixes'] = {'wrong_at_05s': int(w0.sum()), 'of_which_right_at_2s': int((w0 & T.correct[:, 3]).sum()),
                            'right_at_05s_wrong_at_2s': int((~w0 & ~T.correct[:, 3]).sum()),
                            'confidently_wrong_at_05s(conf>=0.9)': int((w0 & (T.top[:, 0] >= 0.9)).sum())}
    return out


def strip_first(m):
    return {k: v for k, v in m.items() if not k.startswith('_')}


def examples_fig(T, res):
    """4 test moments: wrong at 0.5 s and the 'none' gate (wait cost 0.1) waited and got it right; one it abstained on."""
    theta = np.array(res['wait_costs']['0.1']['rules']['none']['runs'][0]['theta'])
    pi_n = R.sigmoid(np.einsum('nkf,kf->nk', T.phi, theta))
    first_n = R.evaluate_policy(T, pi_n > 0.5, 0.1)['_first']
    thg = np.array(res['wait_costs']['0.1']['rules']['group']['runs'][0]['theta'])
    first_g = R.evaluate_policy(T, R.sigmoid(np.einsum('nkf,kf->nk', T.phi, thg)) > 0.5, 0.1)['_first']
    picks = []
    for c in (1, 2, 0):
        cand = np.flatnonzero((T.label == c) & ~T.correct[:, 0] & (first_n >= 1) & (first_n < 4) &
                              T.correct[np.arange(len(T.label)), np.minimum(first_n, 3)] & (first_g == 0))
        if len(cand):
            picks.append(cand[np.argmax(T.top[cand, 0])])
    ab = np.flatnonzero(first_n == 4)
    if len(ab):
        picks.append(ab[np.argmin(T.correct[ab].sum(axis=1) + 0.01 * T.top[ab, 3])])
    vt2 = load_vt2(T, picks)
    fig, axs = plt.subplots(2, len(picks), figsize=(3.6 * len(picks), 6.2), gridspec_kw={'height_ratios': [1.3, 1]})
    for j, i in enumerate(picks):
        ax = axs[0, j]
        v, tt, vel = vt2[j]
        if v is not None:
            ax.imshow(np.where(v > 0, v, np.nan), aspect='auto', origin='lower', cmap='jet', interpolation='nearest',
                      extent=[tt[0], tt[-1], vel[0], vel[-1]], vmin=0, vmax=45)
            ax.set_facecolor('#0b0b3b')
            rows = np.flatnonzero((v > 0).any(axis=1))
            if len(rows):
                ax.set_ylim(vel[rows[0]] - 0.5, vel[rows[-1]] + 0.5)
            for x in (-1.5, -1.0, -0.5):
                ax.axvline(x, color='white', lw=0.8, ls=':')
        ax.set_title(f'true: {R.TYPES[T.label[i]]}', fontsize=10)
        ax.set_xlabel('time (s, 0 = end of 2 s window)', fontsize=8)
        ax.set_ylabel('speed (m/s)', fontsize=8)
        ax2 = axs[1, j]
        for c in range(3):
            ax2.plot([0.5, 1, 1.5, 2], T.P[i, :, c], 'o-', color=TCOL[c], label=R.TYPES[c])
        fn, fg = first_n[i], first_g[i]
        ax2.axvline(0.5 * (fg + 1) if fg < 4 else 2.2, color=COL['group'], lw=2, alpha=0.6)
        ax2.axvline(0.5 * (fn + 1) if fn < 4 else 2.2, color=COL['none'], lw=2, alpha=0.6, ls='--')
        ax2.text(0.02, 0.97, f"group: {'abstain' if fg == 4 else f'commit {0.5 * (fg + 1):g} s'} "
                 f"({'right' if fg < 4 and T.correct[i, fg] else ('wrong' if fg < 4 else '-')})\n"
                 f"none: {'abstain' if fn == 4 else f'commit {0.5 * (fn + 1):g} s'} "
                 f"({'right' if fn < 4 and T.correct[i, min(fn, 3)] else ('wrong' if fn < 4 else '-')})",
                 transform=ax2.transAxes, va='top', fontsize=8)
        ax2.set_ylim(0, 1.15)
        ax2.set_xticks([0.5, 1, 1.5, 2])
        ax2.set_xlabel('data so far (s)', fontsize=8)
        ax2.set_ylabel('class probability', fontsize=8)
    axs[1, 0].legend(fontsize=7, frameon=False, loc='lower right')
    fig.suptitle('Test moments, wait cost 0.1: solid line = where standard GRPO (group) commits, dashed = none (Dr. GRPO)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_examples.png', dpi=160)
    plt.close(fig)
    return [{'record': str(T.record[i]), 'end0': int(T.end0[i]), 'label': R.TYPES[T.label[i]],
             'probs': T.P[i].round(3).tolist(), 'group_commit_step': int(first_g[i]), 'none_commit_step': int(first_n[i])}
            for i in picks]


def load_vt2(T, picks):
    out = []
    parts = [dict(np.load(CLS / 'data' / 'train_2s' / f'{r}.npz', allow_pickle=False)) for r in ('train', 'validation', 'test')]
    for i in picks:
        got = (None, None, None)
        for p in parts:
            m = np.flatnonzero((p['record_ids'] == T.record[i]) & (p['end_index'] == T.end0[i] + 3 * 8))
            if len(m):
                got = (p['vt'][m[0]], p['times'][m[0]], p['velocity_mps'])
                break
        out.append(got)
    return out


def main():
    z = np.load(OUT / 'moments.npz', allow_pickle=False)
    T = R.Data(z, 'test')
    res = json.loads((OUT / 'results.json').read_text())
    calibration_fig(T)
    rules_fig(res)
    curves_fig()
    a = analysis(T, res)
    a['examples'] = examples_fig(T, res)
    (OUT / 'analysis.json').write_text(json.dumps(a, indent=1))
    for wc in ('0.0', '0.1'):
        for rule in R.RULES:
            x = a[wc][rule]
            print(wc, rule, 'boundary acc', None if x['boundary_accuracy'] is None else round(x['boundary_accuracy'], 3),
                  'commit at step', [round(v, 2) for v in x['commit_at_step']],
                  '| abstain by type', {t: round(x['per_type'][t]['abstain'], 3) for t in R.TYPES},
                  '| tangential abstain %.3f time %.2f' % (x['per_view']['tangential']['abstain'], x['per_view']['tangential']['time_s']))
    print(a['waiting_fixes'])


if __name__ == '__main__':
    main()
