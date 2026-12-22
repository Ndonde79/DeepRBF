"""Thalanga (VHMS; GSQ dataset DS100103, NEQ Deposit Atlas - Thalanga, CC BY 4.0) - ore-horizon (OH) geometry test for DeepRBF 4.0.

Data: the 2 m composites of the Thalanga geometry study (geometry_v2/out/composites.csv), indicator
f_OH (ore-horizon fraction of the composite). A window of about 5,000 coded composites is taken where the
ore horizon is densest, to keep every fold's dense factorisation quick.
Test (3 folds of withheld whole holes): P(OH) calibration at withheld composites and ore-horizon
classification, plain isotropic model against the learned warp (accepted only by its own rules).
"""
import sys, time, pathlib
import numpy as np, pandas as pd
from deeprbf.uncertainty import _reference as d4
from scipy.stats import norm, rankdata

# usage: python thalanga_geometry.py <composites.csv of the Thalanga geometry study>
COMPOSITES = sys.argv[1] if len(sys.argv) > 1 else 'composites.csv'
c = pd.read_csv(COMPOSITES, low_memory=False)
c = c[c.coded == 1.0].dropna(subset=['X', 'Y', 'Z', 'f_OH']).reset_index(drop=True)
print(f'coded composites: {len(c)}, holes {c.hole.nunique()}, OH share {np.mean(c.f_OH >= 0.5):.3f}')
oh = c[c.f_OH >= 0.5]
cx, cy, cz = oh.X.median(), oh.Y.median(), oh.Z.median()
d = np.sqrt((c.X - cx) ** 2 + (c.Y - cy) ** 2 + ((c.Z - cz) * 1.0) ** 2)
c = c.loc[d.sort_values().index[:5000]].reset_index(drop=True)
print(f'window: {len(c)} composites, {c.hole.nunique()} holes, radius {d.sort_values().iloc[4999]:.0f} m, OH share {np.mean(c.f_OH >= 0.5):.3f}')
ctr = c[['X', 'Y', 'Z']].mean().to_numpy(); X = c[['X', 'Y', 'Z']].to_numpy() - ctr
f = np.where(c.f_OH.to_numpy() >= 0.5, -1.0, 1.0); hid = c.hole.to_numpy()
uh = np.random.default_rng(0).permutation(np.unique(hid)); fold = np.array([dict(zip(uh, np.arange(len(uh)) % 3))[h] for h in hid])

def auc(p, y):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

rows, cal = [], []
t0 = time.time()
for k in range(3):
    tr, te = fold != k, fold == k
    tau, sc = d4.tune_nugget(X[tr], f[tr], hid[tr], taus=(0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0))
    rng = np.random.default_rng(k)
    gchk = X[tr][rng.choice(tr.sum(), 500, replace=False)]
    warp, wf = d4.fit_warp(X[tr], f[tr], gchk, nfeat=4, tau=tau, hole_id=hid[tr], maxiter=400, seed=k, max_points=2500)
    y = (f[te] < 0).astype(float)
    for name, W in (('plain', None), ('final', warp if wf.accepted else None)):
        Utr = W(X[tr]) if W else X[tr]; Ute = W(X[te]) if W else X[te]
        sysm = d4.LinearSystem(Utr, tau); lo = d4.loo_exact(sysm, f[tr])
        R = d4.conditional_realisations(sysm, f[tr], Ute, 100, lo.b_hat, seed=k, keep=True, target_nugget=0.0)
        sd_n = np.sqrt(lo.b_hat * tau)
        p = norm.cdf(-R.fields / sd_n).mean(0) if sd_n > 0 else (R.fields < 0).mean(0)
        s_star = R.fields.mean(0)
        clim = float((f[tr] < 0).mean())
        rows.append(dict(fold=k, model=name, tau=tau, warp=wf.message, n_test=int(te.sum()),
                         brier=float(np.mean((p - y) ** 2)), brier_climatology=float(np.mean((clim - y) ** 2)),
                         auc=auc(p, y), accuracy_p50=float(np.mean((p > 0.5) == (y == 1)))))
        if name == 'final':
            cal.append(pd.DataFrame({'fold': k, 'p': p, 'y': y}))
    print(f'fold {k}: tau={tau}, {wf.message} (check MSE {wf.loss0:.3f} -> {wf.loss1:.3f}); {time.time()-t0:.0f}s', flush=True)
res = pd.DataFrame(rows); res.to_csv('thalanga_oh_folds.csv', index=False)
print(res.round(4).to_string(index=False))
cal = pd.concat(cal, ignore_index=True)
cal['pbin'] = pd.cut(cal.p, [0, .05, .2, .4, .6, .8, .95, 1.0001], right=False)
rel = cal.groupby('pbin', observed=True).agg(n=('y', 'size'), mean_p=('p', 'mean'), observed=('y', 'mean'))
rel.to_csv('thalanga_oh_reliability.csv'); print(rel.round(3).to_string())
