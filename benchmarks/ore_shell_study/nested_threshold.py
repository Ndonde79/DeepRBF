# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Section 3.6. Threshold set inside the training holes only (nested folds) against the threshold set on the scored field. Base case of Table 4."""
import json, time, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True)
from deeprbf.workflow import shell
B = str(HERE / 'settings') + '/'
def fold_ids(comp, folds, seed):
    holes = np.random.default_rng(seed).permutation(comp.hole.unique()); g = np.zeros(len(comp), int)
    for i in range(folds): g[comp.hole.isin(holes[i::folds]).to_numpy()] = i
    return g
for S in ('west', 'east'):
    c = json.load(open(f'{B}{S}_surface.json')); comp, _ = shell.prepare(c, B); ore = comp.value.to_numpy() >= c['cutoff']; X = comp[['X', 'Y', 'Z']].to_numpy(); h = comp.hole.astype(str).to_numpy()
    f1 = lambda p: 2 * (p & ore).sum() / (p.sum() + ore.sum())
    for seed in (1, 0, 2):
        t = time.time(); fw = shell.withheld_field(c, comp, ore, 5, seed, B); T = float(np.quantile(fw, 1 - ore.mean())); g = fold_ids(comp, 5, seed); p = np.zeros(len(ore), bool); th = []
        for i in range(5):
            tr = g != i; ct = comp[tr].reset_index(drop=True); fi = shell.withheld_field(c, ct, ore[tr], 5, seed + 100, B); th.append(float(np.quantile(fi, 1 - ore[tr].mean()))); p[~tr] = fw[~tr] >= th[-1]
        print(json.dumps(dict(seam=S, seed=seed, threshold=round(T, 3), f1_same_field=round(f1(fw >= T), 4), nested_thresholds=np.round(th, 3).tolist(), f1_nested=round(f1(p), 4), share_called_nested=round(float(p.mean()), 4), ore=round(float(ore.mean()), 4), s=round(time.time() - t))), flush=True)
