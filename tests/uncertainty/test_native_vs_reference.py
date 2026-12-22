"""C++ ports of the withheld-hole statistics, slope calibration and decision layer vs the Python reference."""
import sys, pathlib
import numpy as np
from deeprbf.uncertainty import _reference as d4
from deeprbf.uncertainty import _decision_reference as dd
import deeprbf_recovered as _e
core = _e.v4

ok_all = True
def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

rng = np.random.default_rng(4)
nh, ns = 30, 12
xy = rng.uniform(0, 200, (nh, 2))
X = np.vstack([np.column_stack([np.full(ns, a), np.full(ns, b), np.linspace(0, -110, ns)]) for a, b in xy])
hid = np.repeat(np.arange(nh), ns)
surf = lambda P: P[:, 2] + 55 - 12 * np.sin(2 * np.pi * P[:, 0] / 140)
f = surf(X); f[::7] = 0.0                    # some exact contacts
tau = 0.2

# leave-one-hole-out
ref = d4.loho_exact(d4.LinearSystem(X, tau), f, hid)
cpp = core.loho(X, f, hid.tolist(), tau=tau)
mx = max(np.abs(cpp[h] - ref[h]).max() for h in ref)
check("C++ leave-one-hole-out == Python", mx < 1e-8, f"max|diff|={mx:.1e}")

# slopes
s_py = d4.slope_loho(d4.LinearSystem(X, tau), f, hid, max_holes=1000)
s_cp = core.slope_loho(X, f, hid.tolist(), tau=tau, max_holes=1000)
check("C++ slope_loho == Python", abs(s_py - s_cp) < 1e-9 * max(1, abs(s_py)), f"{s_py:.6g} vs {s_cp:.6g}")
c_py = d4.slope_contacts(d4.LinearSystem(X, tau), f, hid, max_holes=1000)
c_cp = core.slope_contacts(X, f, hid.tolist(), tau=tau, max_holes=1000)
check("C++ slope_contacts == Python", abs(c_py - c_cp) < 1e-9 * max(1, abs(c_py)), f"{c_py:.6g} vs {c_cp:.6g}")

# categorical
A = rng.random(400) < 0.4; Bm = rng.random(400) < 0.3
lab_c = core.categorical([A, Bm], [1, 0]); lab_p = dd.categorical([A, Bm], [1, 0])
check("C++ categorical == Python", np.array_equal(lab_c, lab_p))

# faults
P = rng.uniform(-50, 50, (500, 3))
fp = np.array([[0, 0, 0], [10, 0, 0]], float); fn = np.array([[1, 0, 0], [0, 1, 0.2]], float)
fb_c = core.fault_block_id(P, fp, fn)
fb_p = dd.FaultBlocks([dd.PlaneFault(fp[0], fn[0]), dd.PlaneFault(fp[1], fn[1])]).block_id(P)
check("C++ fault_block_id == Python", np.array_equal(fb_c, fb_p))

# octree: same leaves and clipped volume as the Python reference
fun = lambda Q: Q[:, 2] + 40 - 8 * np.sin(Q[:, 0] / 25.0)
oc_c = core.adaptive_evaluate(fun, np.array([0, 0, -100.0]), np.array([150, 150, 0.0]), 17.0, 3, 2.0)
oc_p = dd.adaptive_evaluate(fun, [0, 0, -100.0], [150, 150, 0.0], 17.0, 3, 2.0)
vc = oc_c["volumes"][oc_c["values"] < 0].sum(); vp = oc_p.volumes[oc_p.values < 0].sum()
check("C++ octree == Python (evaluations and inside volume)", oc_c["n_evals"] == oc_p.n_evals and abs(vc - vp) < 1e-6 * vp,
      f"evals {oc_c['n_evals']} vs {oc_p.n_evals}, volume {vc:,.1f} vs {vp:,.1f}")

# drill targeting: same estimator family; the cross-fitting split is seeded differently in C++, so
# compare picks loosely and check the honesty properties instead of equal numbers
grid = np.stack(np.meshgrid(np.linspace(5, 195, 16), np.linspace(5, 195, 16), np.linspace(-5, -115, 10), indexing="ij"), -1).reshape(-1, 3)
Xs = X[hid < 14]; hs = hid[hid < 14]
Zt = d4.SpectralField(1.0, 20 * 300.0, 4000, seed=901)
off = np.median(Zt(grid)) - 0.3 * np.std(Zt(grid)); fs = Zt(Xs) - off
sysx = d4.LinearSystem(Xs, 0.0)
R = d4.conditional_realisations(sysx, fs, grid, 200, d4.slope_loho(sysx, fs, hs), keep_masks=True, seed=3, target_nugget=0.0)
cands = [dd.Candidate(np.array([x, y, 0.0]), 0.0, -90.0, 120.0) for x, y in rng.uniform(10, 190, (25, 2))]
bt = np.full(len(grid), 1.0)
res_c = core.select_holes(R.masks, grid, np.array([c.collar for c in cands]), np.zeros(25), np.full(25, -90.0),
                          np.full(25, 120.0), 3, 12.0, 8.0, bt)
res_p = dd.select_holes(R.masks, grid, cands, 3, 12.0, 8.0, bt)
print(f"   C++ picks {res_c['order']} fractions {np.round(res_c['gain_frac'], 3)} | Python picks {res_p.order} fractions {np.round(res_p.gain_frac, 3)}")
check("C++ select_holes: gains positive, fractions increasing and below 1",
      len(res_c["order"]) > 0 and np.all(np.asarray(res_c["gain"]) > 0) and np.all(np.diff(res_c["gain_frac"]) >= -1e-12) and res_c["gain_frac"][-1] < 1.0)
check("C++ and Python agree: first pick of one is in the other's top 3",
      len(res_c["order"]) > 0 and len(res_p.order) > 0 and (res_c["order"][0] in res_p.order[:3] or res_p.order[0] in res_c["order"][:3]))
# isotonic recalibration
pw = rng.random(3000); yw = (rng.random(3000) < pw ** 2).astype(float)     # overconfident truth: P(y)=p^2
qa = rng.random(500)
iso_c = core.isotonic_fit_apply(pw, yw, qa, 20.0); iso_p = dd.IsotonicMap.fit(pw, yw, 20)(qa)
check("C++ isotonic map == Python", np.allclose(iso_c, iso_p), f"max|diff|={np.abs(iso_c - iso_p).max():.1e}")
check("Isotonic map recovers P(y)=p^2 within 0.06 on average", np.mean(np.abs(iso_p - qa ** 2)) < 0.06,
      f"mean abs err {np.mean(np.abs(iso_p - qa ** 2)):.3f}")
print("\nALL PASS" if ok_all else "\nSOME TESTS FAILED")


def test_all_checks_pass():
    """Every check above (run at import) must pass."""
    assert ok_all
