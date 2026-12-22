"""SYN-LODE (synthetic orogenic gold) - MAIN lode geometry test for DeepRBF 4.0.

Truth: the generator's own geometry (generate_synthetic_db.py, seed 20261109), evaluated
anywhere in space. Data: drillholes (collar/survey) + the MAIN pierce intervals from the
answer key, as a geologist's MAIN interpretation would give them.

Implicit field: signed along-hole distance to the MAIN intercept centre (+ hanging wall),
clipped at +/-30 m, sampled every 3 m, plus the intercept centres at 0.
Tests (3 folds of withheld whole holes):
  1. Position error of the MAIN mid-surface at withheld holes (plain vs learned warp).
  2. Calibration of P(hanging-wall side) at withheld sample points against the true side.
"""
import json, sys, time, pathlib
import numpy as np, pandas as pd
from deeprbf.uncertainty import _reference as d4

# usage: python syn_lode_geometry.py <SYN-LODE folder with collar.csv, survey.csv, answer_key/>
SRC = pathlib.Path(sys.argv[1])
OUT = pathlib.Path('.')

# ---- truth from the generator (function definitions only; no files written) -------------
code = (SRC / 'generate_synthetic_db.py').read_text().split('# ----------------------------------------------------------- weathering')[0]
code = code.replace('os.makedirs(os.path.join(OUT, "answer_key"), exist_ok=True)', '')
G = {'__file__': str(SRC / 'generate_synthetic_db.py'), '__name__': 'syn_truth'}
exec(compile(code, 'generate_synthetic_db_truth', 'exec'), G)

def true_side(P):
    """signed normal distance to the true MAIN mid-surface (+ = hanging wall)."""
    u, w = G['uw_from_en'](P[:, 0], P[:, 1])
    s, d = G['plane_coords'](u, w, P[:, 2])
    return s - G['undulation']('MAIN', u, d)

# ---- desurvey (tangential, 1 m) -----------------------------------------------------------
col = pd.read_csv(SRC / 'collar.csv'); sur = pd.read_csv(SRC / 'survey.csv')
lod = pd.read_csv(SRC / 'answer_key' / 'true_lode_intervals.csv')
def trace(h):
    c = col[col.hole_id == h].iloc[0]; s = sur[sur.hole_id == h].sort_values('depth_m')
    md = np.arange(0, c.max_depth + 1e-9, 1.0)
    az = np.interp(md, s.depth_m, s.azimuth); dp = np.interp(md, s.depth_m, s.dip)
    a, p = np.radians(az), np.radians(dp)
    step = np.column_stack([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
    xyz = np.vstack([[c.easting, c.northing, c.rl], np.cumsum(step[:-1], 0) + [c.easting, c.northing, c.rl]])
    return md, xyz
rows = []
main = lod[lod.lode == 'MAIN']
for h, m in main.groupby('hole_id'):
    md, xyz = trace(h); mid = float((m.from_m.iloc[0] + m.to_m.iloc[0]) / 2)
    for t in np.arange(max(0, mid - 30), min(md[-1], mid + 30) + 1e-9, 3.0):
        rows.append((h, *[np.interp(t, md, xyz[:, k]) for k in range(3)], -(t - mid)))   # up-hole = hanging wall
    rows.append((h, *[np.interp(mid, md, xyz[:, k]) for k in range(3)], 0.0))
D = pd.DataFrame(rows, columns=['hole', 'X', 'Y', 'Z', 'f']).drop_duplicates(['hole', 'X', 'Y', 'Z'])
ctr = D[['X', 'Y', 'Z']].mean().to_numpy()
X = D[['X', 'Y', 'Z']].to_numpy() - ctr; f = D.f.to_numpy(); hid = D.hole.to_numpy()
truth = true_side(D[['X', 'Y', 'Z']].to_numpy())
print(f'MAIN intercept holes: {D.hole.nunique()}, data points: {len(D)}; '
      f'corr(data value, true normal distance) = {np.corrcoef(f, truth)[0,1]:.3f}')

uh = np.random.default_rng(0).permutation(np.unique(hid)); fold = np.array([dict(zip(uh, np.arange(len(uh)) % 3))[h] for h in hid])

def mid_error(Xtr, ftr, warp, tau, Xte_holes):
    """distance (m) between predicted zero crossing along each withheld hole and the true pierce point."""
    U = warp(Xtr) if warp else Xtr
    sysm = d4.LinearSystem(U, tau); coef = sysm.fit(ftr)
    errs = []
    for h in Xte_holes:
        md, xyz = trace(h); P = xyz - ctr
        s = d4.evaluate(coef, U, warp(P) if warp else P)
        k = np.flatnonzero(np.diff(np.sign(s)) != 0)
        m = main[main.hole_id == h]; mid = float((m.from_m.iloc[0] + m.to_m.iloc[0]) / 2)
        if len(k) == 0: errs.append(np.nan); continue
        cross = md[k] + s[k] / (s[k] - s[k + 1])          # linear interpolation of zero crossings
        errs.append(float(np.min(np.abs(cross - mid))))
    return np.array(errs)

results, calib = [], []
t0 = time.time()
for k in range(3):
    tr, te = fold != k, fold == k
    tau, _ = d4.tune_nugget(X[tr], f[tr], hid[tr], taus=(0.0, 0.03, 0.1, 0.3, 1.0))
    # plain model
    e_plain = mid_error(X[tr], f[tr], None, tau, np.unique(hid[te]))
    # learned warp, tuned on training holes only (its own tune/check split inside)
    rng = np.random.default_rng(k)
    gchk = X[tr][rng.choice(tr.sum(), min(400, tr.sum()), replace=False)]
    warp, wf = d4.fit_warp(X[tr], f[tr], gchk, nfeat=4, tau=tau, hole_id=hid[tr], maxiter=600, seed=k)
    e_warp = mid_error(X[tr], f[tr], warp if wf.accepted else None, tau, np.unique(hid[te]))
    # calibration of the latent field at withheld points (geometry: no target nugget)
    U = warp(X) if wf.accepted else X
    sysm = d4.LinearSystem(U[tr], tau); lo = d4.loo_exact(sysm, f[tr])
    R = d4.conditional_realisations(sysm, f[tr], U[te], 200, lo.b_hat, seed=k, keep=True, target_nugget=0.0)
    z = (truth[te] - R.fields.mean(0)) / R.fields.std(0)
    p_hw = (R.fields > 0).mean(0)
    calib.append(pd.DataFrame({'fold': k, 'p_hw': p_hw, 'true_hw': (truth[te] > 0).astype(int), 'z': z}))
    results.append(dict(fold=k, tau=tau, warp=wf.message, warp_check_mse_before=wf.loss0, warp_check_mse_after=wf.loss1,
                        median_mid_error_plain_m=np.nanmedian(e_plain), median_mid_error_final_m=np.nanmedian(e_warp),
                        p90_mid_error_plain_m=np.nanpercentile(e_plain, 90), p90_mid_error_final_m=np.nanpercentile(e_warp, 90),
                        missed_plain=int(np.isnan(e_plain).sum()), b_hat=lo.b_hat))
    print(f'fold {k}: tau={tau}, {wf.message}; median mid-surface error plain {np.nanmedian(e_plain):.2f} m, '
          f'final {np.nanmedian(e_warp):.2f} m; {time.time()-t0:.0f}s', flush=True)
res = pd.DataFrame(results); res.to_csv(OUT / 'synlode_main_geometry_folds.csv', index=False)
cal = pd.concat(calib, ignore_index=True); cal.to_csv(OUT / 'synlode_main_calibration.csv', index=False)
z = cal.z.to_numpy(); z = z[np.isfinite(z)]
print(res.round(3).to_string(index=False))
print(f'calibration: std of standardised true distance = {z.std():.3f} (ideal 1), '
      f'90% interval coverage = {np.mean(np.abs(z) < 1.645):.3f}')
cal['pbin'] = pd.cut(cal.p_hw, [0, .1, .3, .5, .7, .9, 1.0001], right=False)
print(cal.groupby('pbin', observed=True).agg(n=('true_hw', 'size'), mean_p=('p_hw', 'mean'), observed=('true_hw', 'mean')).round(3).to_string())
