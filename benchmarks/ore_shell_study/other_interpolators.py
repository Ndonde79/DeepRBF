# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Table 10, SciPy, indicator kriging and nearest neighbour on the same folds and frame. Prints one JSON line per case (kriging uses 48-sample indicator kriging of the package, as in north_lib)."""
import sys, os, json, numpy as np; 
import seam_lib as N, deeprbf_recovered as M
D = N.load()
for seam in ('West', 'East'):
    d = D[D.seam == seam].reset_index(drop=True); X = d[['X', 'Y', 'Z']].to_numpy() + np.random.default_rng(3).normal(0, .005, (len(d), 3)); o = d.o.to_numpy(); h = d.hole.to_numpy().astype(str)
    for seed in (0, 1, 2):
        fo = N.folds(h, 5, seed)
        for m in ('SciPy', 'IK', 'NN'):
            p = np.full(len(o), np.nan)
            for i in range(5): k = fo != i; U = N.Unfold(X[k], o[k] == 1, h[k], 40); p[~k] = N.predict(U(X[k]), o[k], U(X[~k]), 240., 20., .75, m)
            b = p > .5 if m == 'NN' else p >= np.quantile(p, 1 - o.mean())                     # nearest neighbour gives ore or waste directly
            print(json.dumps(dict(seam=seam, seed=seed, method=m, F1=float(N.f1(o, b*1.)), AUC=float(N.auc(o, p)), Brier=float(N.brier(o, p)), share=float(b.mean()))), flush=True)
