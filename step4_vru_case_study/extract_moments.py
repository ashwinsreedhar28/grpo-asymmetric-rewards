"""Step 4 (GRPO course project) input: for every decision MOMENT of the validation- and test-role recordings of split v6,
the pre-trained classifier's class probabilities with 0.5, 1, 1.5 and 2 s of data.

A moment = (recording, end frame e of its 0.5 s window). "Wait" = 0.5 s more data: the 1 s window ending at e + 8, the
1.5 s window at e + 16, the 2 s window at e + 24 (windows every 8 frames, ~0.5 s; each longer window covers the
previous one plus the new data). All four must exist. Classifier: the split-v6 model picked at each length
(results_v6/summary.json), its 3 training seeds, NOT retrained; recordings in the validation / test roles were never
trained on. Softmax of each seed; stored: mean probabilities, per-seed predicted class.
-> data/moments.npz

    VRU_CLASSIFIER_DIR=<vru-radar-classifier/analysis/directvt_2026-11-27> python extract_moments.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# run against the classifier's analysis folder (data/, data_v6/, runs_v6/, results_v6/, models_ext.py)
HERE = Path(os.environ.get('VRU_CLASSIFIER_DIR', '.')).resolve()
sys.path.insert(0, str(HERE))
OUT = Path(__file__).resolve().parent / 'data'
LS = ['05s', '1s', '15s', '2s']
SEEDS = [17, 41, 83]
STEP = 8                                    # frames between window ends (~0.5 s)


def load_all(L):
    parts = [dict(np.load(HERE / 'data' / f'train_{L}' / f'{r}.npz', allow_pickle=False))
             for r in ('train', 'validation', 'test')]
    keys = ['vt', 'times', 'labels', 'record_ids', 'end_index', 'mean_viewing_deg', 'mean_range_m', 'mean_azimuth_deg']
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out['velocity_mps'] = parts[0]['velocity_mps']
    return out


def probs(L, system, vt, tt, vel):
    import models_ext  # noqa: F401
    from vru_radar import core
    P = []
    for s in SEEDS:
        net, cp = core.load_checkpoint(HERE / 'runs_v6' / f'train_{L}' / system / f's{s}' / 'model.pt', vel)
        net = net.cpu().eval()
        x, t = core.to_tensors(vt, tt, cp['mean'], cp['scale'], 'cpu')
        z = core.predict_logits(net, x, t)
        z = z - z.max(axis=1, keepdims=True)
        P.append(np.exp(z) / np.exp(z).sum(axis=1, keepdims=True))
    return np.stack(P)                        # (seeds, n, 3)


def main():
    OUT.mkdir(exist_ok=True)
    sel = json.loads((HERE / 'results_v6' / 'summary.json').read_text())['selected']
    role_of = json.loads((HERE / 'data_v6' / 'split_v6.json').read_text())
    D = {L: load_all(L) for L in LS}
    keep = lambda d: np.array([role_of.get(str(r)) in ('validation', 'test') for r in d['record_ids']])
    idx = {}
    for k, L in enumerate(LS):
        d = D[L]
        m = keep(d)
        idx[L] = {(r, int(e) - STEP * k): i for i, (r, e) in enumerate(zip(d['record_ids'], d['end_index'])) if m[i]}
    moments = sorted(set.intersection(*[set(v) for v in idx.values()]))
    print('moments with all four lengths:', len(moments), flush=True)
    rec = np.array([m[0] for m in moments])
    P = np.zeros((len(moments), 4, 3), np.float32)
    seed_pred = np.zeros((len(moments), 4, len(SEEDS)), np.int8)
    labels = None
    for k, L in enumerate(LS):
        d = D[L]
        ii = np.array([idx[L][m] for m in moments])
        pr = probs(L, sel[L], d['vt'][ii], d['times'][ii], d['velocity_mps'])
        P[:, k] = pr.mean(axis=0)
        seed_pred[:, k] = pr.argmax(axis=2).T
        lab = d['labels'][ii]
        assert labels is None or np.array_equal(labels, lab)
        labels = lab
        if k == 3:
            view, rng, az = d['mean_viewing_deg'][ii], d['mean_range_m'][ii], d['mean_azimuth_deg'][ii]
        print(L, sel[L], 'accuracy %.3f' % (P[:, k].argmax(1) == labels).mean(), flush=True)
    np.savez_compressed(OUT / 'moments.npz', probs=P, seed_pred=seed_pred, labels=labels.astype(np.int8),
                        role=np.array([role_of[r] for r in rec]), record=rec,
                        end0=np.array([m[1] for m in moments]), viewing_deg=view, range_m=rng, azimuth_deg=az,
                        lengths_s=np.array([0.5, 1.0, 1.5, 2.0]), systems=np.array([sel[L] for L in LS]))
    print('saved', OUT / 'moments.npz')


if __name__ == '__main__':
    main()
