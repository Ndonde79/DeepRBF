"""Thalanga OH: does the withheld-hole slope fix the overconfidence above P = 0.6? (no warp; same folds/window)."""
import sys
import numpy as np, pandas as pd
import pathlib
from deeprbf.uncertainty import _reference as d4
from scipy.stats import norm
# usage: python thalanga_slope.py <composites.csv>  (reuses the setup of thalanga_geometry.py)
src = (pathlib.Path(__file__).with_name('thalanga_geometry.py')).read_text().split('rows, cal = [], []')[0]
ns = {}; exec(compile(src, 'thal_setup', 'exec'), ns)
X, f, hid, fold, auc = ns['X'], ns['f'], ns['hid'], ns['fold'], ns['auc']
taus = {0: 3.0, 1: 10.0, 2: 3.0}                       # chosen per fold in the first run
rows, cals = [], []
for k in range(3):
    tr, te = fold != k, fold == k; tau = taus[k]
    sysm = d4.LinearSystem(X[tr], tau)
    b_r = d4.loo_exact(sysm, f[tr]).b_hat
    b_h = d4.slope_loho(sysm, f[tr], hid[tr], max_holes=80)
    y = (f[te] < 0).astype(float)
    for name, b in (('REML', b_r), ('withheld-hole', b_h)):
        R = d4.conditional_realisations(sysm, f[tr], X[te], 100, b, seed=k, keep=True, target_nugget=0.0)
        p = norm.cdf(-R.fields / np.sqrt(b * tau)).mean(0)
        rows.append(dict(fold=k, slope=name, b=b, brier=float(np.mean((p - y) ** 2)), auc=auc(p, y)))
        cals.append(pd.DataFrame({'slope': name, 'fold': k, 'p': p, 'y': y}))
    print(f'fold {k}: REML b={b_r:.4g}, withheld-hole b={b_h:.4g}', flush=True)
res = pd.DataFrame(rows); print(res.round(4).to_string(index=False)); res.to_csv('thalanga_oh_slope_check.csv', index=False)
cal = pd.concat(cals); cal['pbin'] = pd.cut(cal.p, [0, .05, .2, .4, .6, .8, .95, 1.0001], right=False)
rel = cal.groupby(['slope', 'pbin'], observed=True).agg(n=('y', 'size'), mean_p=('p', 'mean'), observed=('y', 'mean'))
print(rel.round(3).to_string()); rel.to_csv('thalanga_oh_reliability_by_slope.csv')

# isotonic recalibration, cross-fold: map learned on the other two folds' withheld predictions
from deeprbf.uncertainty import _decision_reference as dd
c2 = pd.concat(cals); c2 = c2[c2.slope == 'withheld-hole'].copy()
c2['p_cal'] = np.nan
for k in range(3):
    M = dd.IsotonicMap.fit(c2.p[c2.fold != k].to_numpy(), c2.y[c2.fold != k].to_numpy(), 20)
    c2.loc[c2.fold == k, 'p_cal'] = M(c2.p[c2.fold == k].to_numpy())
c2.to_csv('thalanga_oh_withheld_predictions.csv', index=False)
for col in ('p', 'p_cal'):
    c2['bin'] = pd.cut(c2[col], [0, .05, .2, .4, .6, .8, .95, 1.0001], right=False)
    r = c2.groupby('bin', observed=True).agg(n=('y', 'size'), mean_p=(col, 'mean'), observed=('y', 'mean'))
    print(f'{col}: Brier {np.mean((c2[col] - c2.y) ** 2):.4f}, AUC {auc(c2[col].to_numpy(), c2.y.to_numpy()):.4f}')
    print(r.round(3).to_string()); r.to_csv(f'thalanga_oh_reliability_{col}.csv')
