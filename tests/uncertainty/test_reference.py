"""Verification of the Python reference implementations in deeprbf.uncertainty._reference."""
import sys, time, pathlib
import numpy as np
from deeprbf.uncertainty import _reference as d4

rng = np.random.default_rng(42)
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def drillholes(nh=40, ns=12, L=100.0, seed=1):
    r = np.random.default_rng(seed)
    pts, hid = [], []
    for h in range(nh):
        x0, y0 = r.uniform(0, L, 2)
        dip = np.deg2rad(r.uniform(55, 80)); az = r.uniform(0, 2 * np.pi)
        d = np.array([np.cos(dip) * np.cos(az), np.cos(dip) * np.sin(az), -np.sin(dip)])
        t = np.linspace(0, 0.8 * L, ns)
        pts.append(np.array([x0, y0, 0.0]) + t[:, None] * d); hid += [h] * ns
    return np.vstack(pts), np.array(hid)


def folded_sd(P, A=12.0, lam=70.0, z0=-40.0):
    """Signed distance-like value to a folded surface z = z0 + A sin(2 pi x/lam)."""
    return P[:, 2] - (z0 + A * np.sin(2 * np.pi * P[:, 0] / lam))


# --- 1. Rippa exact vs brute force -----------------------------------------
X, hid = drillholes(25, 8)
f = folded_sd(X)
sysd = d4.LinearSystem(X, tau=0.0)
lo = d4.loo_exact(sysd, f)
brute = np.empty(len(X))
for k in range(len(X)):
    m = np.ones(len(X), bool); m[k] = False
    s = d4.LinearSystem(X[m]); c = s.fit(f[m])
    brute[k] = f[k] - d4.evaluate(c, X[m], X[k:k + 1])[0]
check("Rippa LOO == brute-force refit", np.allclose(lo.e, brute, atol=1e-7),
      f"max|diff|={np.abs(lo.e-brute).max():.2e}")

# with nugget
sysn = d4.LinearSystem(X, tau=0.5)
lon = d4.loo_exact(sysn, f)
brute = np.empty(len(X))
for k in range(len(X)):
    m = np.ones(len(X), bool); m[k] = False
    s = d4.LinearSystem(X[m], tau=0.5); c = s.fit(f[m])
    brute[k] = f[k] - d4.evaluate(c, X[m], X[k:k + 1])[0]
check("Rippa LOO with nugget == brute force", np.allclose(lon.e, brute, atol=1e-7),
      f"max|diff|={np.abs(lon.e-brute).max():.2e}")

# --- 2. leave-one-hole-out --------------------------------------------------
lh = d4.loho_exact(sysd, f, hid)
mx = 0.0
for h in np.unique(hid):
    m = hid != h
    s = d4.LinearSystem(X[m]); c = s.fit(f[m])
    bf = f[~m] - d4.evaluate(c, X[m], X[~m])
    mx = max(mx, np.abs(bf - lh[h]).max())
check("Block Rippa leave-one-hole-out == brute force", mx < 1e-6, f"max|diff|={mx:.2e}")

# --- 3. probing vs exact diagonal -----------------------------------------
X3, h3 = drillholes(150, 12, L=400.0, seed=3)
f3 = folded_sd(X3, lam=250.0)
s3 = d4.LinearSystem(X3)
ex = d4.loo_exact(s3, f3)
for rad in [30.0, 60.0, 100.0, 150.0]:
    pr = d4.loo_probing(s3, f3, radius=rad)
    rel = np.abs(pr.dinv - ex.dinv) / ex.dinv
    print(f"   probing radius={rad}: solves={pr.nsolves}, median rel err diag={np.median(rel):.2%}, p95={np.percentile(rel,95):.2%}, "
          f"RMSE LOO exact={np.sqrt(np.mean(ex.e**2)):.4f} probe={np.sqrt(np.mean(pr.e**2)):.4f}")
hu = d4.loo_hutchinson(s3, f3, nprobe=64)
print(f"   Hutchinson 64 probes: median rel err diag="
      f"{np.median(np.abs(hu.dinv-ex.dinv)/ex.dinv):.1%} (for comparison)")

# --- 4. iterative path == dense -------------------------------------------
si = d4.LinearSystem(X, mode="gmres")
check("GMRES path == dense LU", np.allclose(si.fit(f), sysd.fit(f), atol=1e-6))

# --- 5. slope estimate on simulated IRF data ------------------------------
bs = []
L = 400.0
for sd in range(20):
    Zf = d4.SpectralField(b=2.0, a=20 * L, nfeat=4000, seed=100 + sd)
    zf = Zf(X3)
    bs.append(d4.loo_exact(d4.LinearSystem(X3), zf).b_hat)
check("REML slope recovers b=2 (mean of 20 fields within 10%)",
      abs(np.mean(bs) - 2.0) < 0.2, f"mean={np.mean(bs):.3f}, sd={np.std(bs):.3f}")

# --- 6. conditional realisations honour data and are calibrated ------------
Xc, hc = drillholes(60, 10, L=200.0, seed=7)
sc = d4.LinearSystem(Xc)
grid = np.column_stack([rng.uniform(0, 200, 300), rng.uniform(0, 200, 300), rng.uniform(-150, 0, 300)])
zs, covs, bh = [], [], []
t0 = time.time()
for tr in range(12):
    truth = d4.SpectralField(b=1.0, a=20 * 200.0, nfeat=4000, seed=999 + tr)
    fc = truth(Xc)
    lo_c = d4.loo_exact(sc, fc); bh.append(lo_c.b_hat)
    R = d4.conditional_realisations(sc, fc, np.vstack([Xc[:20], grid]), nreal=150, b=lo_c.b_hat,
                                    keep=True, seed=5 + tr)
    if tr == 0:
        check("Realisations honour data exactly (tau=0)",
              np.abs(R.fields[:, :20] - fc[:20]).max() < 1e-6,
              f"max dev={np.abs(R.fields[:, :20] - fc[:20]).max():.1e}")
    mu = R.fields[:, 20:].mean(0); sd_ = R.fields[:, 20:].std(0)
    zs.append((truth(grid) - mu) / sd_)
dt = time.time() - t0
zt = np.concatenate(zs)
print(f"   REML b_hat over 12 truths (true 1.0): mean={np.mean(bh):.3f} sd={np.std(bh):.3f}")
check("Calibration over 12 truths: std of standardised truth in [0.85, 1.15]", 0.85 < zt.std() < 1.15,
      f"std={zt.std():.3f}, mean={zt.mean():.3f}; {dt:.1f}s for 12x150 realisations")
cov = np.mean(np.abs(zt) < 1.645)
check("Nominal 90% interval coverage in [0.85, 0.95]", 0.85 < cov < 0.95, f"coverage={cov:.3f}")

# --- 6b. nugget at the prediction points (sample support) ------------------
zs0, zs1 = [], []
for tr in range(8):
    truth = d4.SpectralField(b=1.0, a=20 * 200.0, nfeat=4000, seed=1999 + tr)
    nug = 400.0                                     # nugget variance b*tau with b=1, tau=400
    rngn = np.random.default_rng(77 + tr)
    fc = truth(Xc) + np.sqrt(nug) * rngn.standard_normal(len(Xc))
    yt = truth(grid) + np.sqrt(nug) * rngn.standard_normal(len(grid))
    sn = d4.LinearSystem(Xc, tau=400.0)
    for tn, store in ((1.0, zs1), (0.0, zs0)):
        Rn = d4.conditional_realisations(sn, fc, grid, 150, 1.0, keep=True, seed=5 + tr, target_nugget=tn)
        store.append((yt - Rn.fields.mean(0)) / Rn.fields.std(0))
z1, z0 = np.concatenate(zs1), np.concatenate(zs0)
print(f"   sample-support truth: std of standardised error with target nugget={z1.std():.2f}, without={z0.std():.2f}")
check("Target nugget makes sample-support predictions calibrated (std in [0.85, 1.15]); without it they are overconfident",
      0.85 < z1.std() < 1.15 and z0.std() > 1.5)

# --- 7. learned warp on a folded surface -----------------------------------
Xw, hw = drillholes(35, 10, L=120.0, seed=11)
fw = folded_sd(Xw, A=15.0, lam=90.0)
gchk = np.column_stack([rng.uniform(0, 120, 600), rng.uniform(0, 120, 600), rng.uniform(-100, 0, 600)])
t0 = time.time()
tw, _ = d4.tune_nugget(Xw, fw, hw)
print(f"   fold data: tuned nugget ratio tau={tw}")
warp, wf = d4.fit_warp(Xw, fw, gchk, nfeat=4, tau=tw, hole_id=hw, maxiter=1500, seed=2)
dt = time.time() - t0
print(f"   warp: {wf.message}; check-hole MSE {wf.loss0:.3f} -> {wf.loss1:.3f}; "
      f"min detJ={wf.min_detJ:.3f}; {dt:.0f}s")
check("Warp accepted: gain >10% with det J inside [0.2, 5]", wf.accepted)
# compare plain vs warped leave-one-hole-out RMSE
plain = d4.loho_exact(d4.LinearSystem(Xw, tw), fw, hw)
wl = d4.loho_exact(d4.LinearSystem(warp(Xw), tw), fw, hw)
rp = np.sqrt(np.mean(np.concatenate(list(plain.values()))**2))
rw = np.sqrt(np.mean(np.concatenate(list(wl.values()))**2))
print(f"   leave-one-hole-out RMSE: unwarped={rp:.3f}, warped={rw:.3f}")

# fallback triggers on structure-free data
fn = rng.standard_normal(len(Xw))
tn, _ = d4.tune_nugget(Xw, fn, hw)
print(f"   noise data: tuned nugget ratio tau={tn}")
_, wf2 = d4.fit_warp(Xw, fn, gchk, nfeat=2, tau=tn, hole_id=hw, maxiter=200, seed=2)
print(f"   noise data: {wf2.message}")
print(f"   noise check-hole MSE {wf2.loss0:.4f} -> {wf2.loss1:.4f}")
check("Fallback to identity on structure-free (noise) data", not wf2.accepted)

# --- 8. end-to-end pipeline ------------------------------------------------
t0 = time.time()
res = d4.run_pipeline(Xw, fw, gchk, nreal=100, hole_id=hw, nfeat=4, maxiter=800, seed=4)
truth_in = folded_sd(gchk, A=15.0, lam=90.0) < 0
p = res.real.p_inside
brier = np.mean((p - truth_in) ** 2)
print(f"   pipeline: warp {res.warp.message}; b_hat={res.loo.b_hat:.3f}; Brier={brier:.4f}; "
      f"misclassified at P50={np.mean((p>0.5)!=truth_in):.3%}; {time.time()-t0:.0f}s")
check("Pipeline runs end to end with Brier score < 0.05", brier < 0.05)

print("\nALL PASS" if ok_all else "\nSOME TESTS FAILED")


def test_all_checks_pass():
    """Every check above (run at import) must pass."""
    assert ok_all
