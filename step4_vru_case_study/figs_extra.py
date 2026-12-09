"""Extra Step 4 material: V-T samples per VRU type, the before/after figure (classifier alone vs + RL gate), and the
classifier's training / validation / test numbers.
-> figures/fig_step4_vt_samples.png, figures/fig_step4_improvement.png, data/classifier_summary.json.
Needs the radar project's data and results: set VRU_CLASSIFIER_DIR to its analysis folder (directvt_2026-11-27)."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os

import rl_gate as R

OUT = R.OUT
FIG = Path(__file__).resolve().parent / 'figures'
HERE = Path(os.environ.get('VRU_CLASSIFIER_DIR', '.')).resolve()      # the radar project's analysis folder
plt.rcParams.update({'font.family': 'Arial', 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
TYPES = ['Pedestrian', 'Bicycle', 'E-scooter']
TCOL = ['#2a78d6', '#eb6834', '#1baf7a']


def vt_samples(T):
    parts = [dict(np.load(HERE / 'data' / 'train_2s' / f'{r}.npz', allow_pickle=False)) for r in ('train', 'validation', 'test')]
    vel = parts[0]['velocity_mps']
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for c in range(3):
        cand = np.flatnonzero((T.label == c) & T.correct.all(axis=1) & (T.top[:, 3] > 0.98) &
                              (np.abs(T.view - 90) > 30))
        picks, used = [], set()
        for i in rng.permutation(cand):
            if T.record[i] in used:
                continue
            used.add(T.record[i])
            picks.append(i)
            if len(picks) == 2:
                break
        for row, i in enumerate(picks):
            v = tt = None
            for p in parts:
                m = np.flatnonzero((p['record_ids'] == T.record[i]) & (p['end_index'] == T.end0[i] + 24))
                if len(m):
                    v, tt = p['vt'][m[0]], p['times'][m[0]]
                    break
            ax = axs[row, c]
            ax.imshow(np.where(v > 0, v, np.nan), aspect='auto', origin='lower', cmap='jet', interpolation='nearest',
                      extent=[0, tt[-1] - tt[0], vel[0], vel[-1]], vmin=0, vmax=45)
            ax.set_facecolor('#0b0b3b')
            rows = np.flatnonzero((v > 3).any(axis=1))
            lo, hi = vel[rows[0]] - 0.5, vel[rows[-1]] + 0.5
            mid = 0.5 * (lo + hi)
            half = max((hi - lo) / 2, 3.0)
            ax.set_ylim(mid - half, mid + half)
            ax.set_title(f'{TYPES[c]}  (viewing angle {T.view[i]:.0f}°)', fontsize=10, color=TCOL[c], weight='bold')
            ax.set_xlabel('time (s)', fontsize=9)
            ax.set_ylabel('radial speed (m/s)', fontsize=9)
            if c == 0 and row == 0:
                body = float(np.average(vel, weights=np.clip(v, 0, None).sum(axis=1) ** 2))
                ax.annotate('body (torso)', xy=(1.0, body), xytext=(1.2, body + 0.45 * half), color='white', fontsize=9,
                            arrowprops=dict(arrowstyle='->', color='white'))
                ax.annotate('swinging arms / legs:\nmicro-Doppler spread', xy=(0.6, body - 0.6 * half / 1.5),
                            xytext=(0.05, mid - 0.92 * half), color='white', fontsize=8,
                            arrowprops=dict(arrowstyle='->', color='white'))
    fig.suptitle('2 s V-T graphs (test recordings): colour = reflected power (dB); 0 m/s = not moving toward / away from '
                 'the radar', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_vt_samples.png', dpi=160)
    plt.close(fig)


def improvement(T, res):
    o = res['wait_costs']['0.1']
    theta = np.array(o['rules']['none']['runs'][0]['theta'])
    gate = R.evaluate_policy(T, R.sigmoid(np.einsum('nkf,kf->nk', T.phi, theta)) > 0.5, 0.1)
    n = len(T.label)
    alone05 = R.evaluate_policy(T, np.c_[np.ones(n, bool), np.zeros((n, 3), bool)], 0.1)
    alone2 = R.evaluate_policy(T, np.c_[np.zeros((n, 3), bool), np.ones(n, bool)], 0.1)
    pols = [('classifier alone, 0.5 s', alone05, '#9a9890'), ('classifier alone, 2 s', alone2, '#5d5c56'),
            ('classifier + RL gate', gate, '#2a78d6')]
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, key, title, fmt in zip(axs, ('wrong', 'time_s', 'reward'),
                                   ('wrong classifications (share of moments)', 'decision time (s)',
                                    'reward per moment (+1 right, -5 wrong, -0.1 per wait)'), ('{:.1%}', '{:.2f}', '{:+.2f}')):
        for j, (name, m, col) in enumerate(pols):
            vals = [m['per_type'][t][key] for t in R.TYPES]
            x = np.arange(3) + (j - 1) * 0.27
            ax.bar(x, vals, 0.26, color=col, label=name)
            for xx, vv in zip(x, vals):
                ax.text(xx, vv + (0.002 if key == 'wrong' else 0.02) * (1 if vv >= 0 else -4), fmt.format(vv),
                        ha='center', va='bottom', fontsize=6.5)
        ax.set_xticks(range(3), TYPES)
        ax.set_title(title, fontsize=9)
        ax.axhline(0, color='k', lw=0.6)
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_step4_improvement.png', dpi=160)
    plt.close(fig)
    return {name: {t: {k: m['per_type'][t][k] for k in ('wrong', 'time_s', 'reward', 'abstain')} for t in R.TYPES}
            for name, m, _ in pols}


def classifier_summary():
    S = json.loads((HERE / 'results_v6' / 'summary.json').read_text())
    split = json.loads((HERE / 'results' / 'split_v6_report.json').read_text())
    rv = json.loads((HERE / 'report_2026-12-01' / 'slides' / 'results_v6.json').read_text())
    out = {'selected': S['selected'], 'systems': rv['systems'],
           'test_macro_f1': {L: rv['table'][rv['model'][L]][L]['test'] for L in rv['model']},
           'val_macro_f1': {L: rv['table'][rv['model'][L]][L]['val'] for L in rv['model']},
           'test_f1_per_type': {L: rv['per_type'][L]['f1'] for L in rv['per_type']},
           'all_systems_test': {s: {L: rv['table'][s][L]['test'] for L in rv['table'][s]} for s in rv['table']},
           'windows_per_type': {L: split['lengths'][L]['per_type'] for L in split['lengths']},
           'recordings': split['types']}
    return out


def main():
    z = np.load(OUT / 'moments.npz', allow_pickle=False)
    T = R.Data(z, 'test')
    res = json.loads((OUT / 'results.json').read_text())
    vt_samples(T)
    imp = improvement(T, res)
    cs = classifier_summary()
    cs['improvement_wait_cost_0.1'] = imp
    (OUT / 'classifier_summary.json').write_text(json.dumps(cs, indent=1))
    print(json.dumps({k: cs[k] for k in ('selected', 'test_macro_f1', 'windows_per_type', 'recordings')}, indent=0)[:1500])
    for name, d in imp.items():
        print(name, {t: (round(v['wrong'], 3), round(v['time_s'], 2), round(v['reward'], 2)) for t, v in d.items()})


if __name__ == '__main__':
    main()
