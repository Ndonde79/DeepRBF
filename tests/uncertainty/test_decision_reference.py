"""Verification of the decision-layer reference in deeprbf.uncertainty._decision_reference."""
import sys, time, pathlib
import numpy as np
from deeprbf.uncertainty import _reference as d4
from deeprbf.uncertainty import _decision_reference as dd

ok_all = True
def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")

def vholes(nh, L, depth, ns, seed):
    r = np.random.default_rng(seed)
    xy = r.uniform(0, L, (nh, 2)); z = np.linspace(0, -depth, ns)
    X = np.vstack([np.column_stack([np.full(ns, a), np.full(ns, b), z]) for a, b in xy])
    return X, np.repeat(np.arange(nh), ns)

def box_grid(L, depth, nxy, nz):
    g = np.meshgrid(np.linspace(L/(2*nxy), L - L/(2*nxy), nxy),
                    np.linspace(L/(2*nxy), L - L/(2*nxy), nxy),
                    np.linspace(-depth/(2*nz), -depth + depth/(2*nz), nz), indexing="ij")
    return np.stack(g, -1).reshape(-1, 3), (L/nxy)**2 * (depth/nz)

L, D = 200.0, 120.0
grid, bv = box_grid(L, D, 14, 10)

# --- 1. tonnage uncertainty: coverage over simulated truths ----------------
X, hid = vholes(30, L, D, 10, 1)
sysX = d4.LinearSystem(X)
inside_cnt, t0 = 0, time.time()
ntr = 20
for tr in range(ntr):
    Zt = d4.SpectralField(1.0, 20 * 300.0, 4000, seed=500 + tr)
    off = np.median(Zt(grid)) - 0.3 * np.std(Zt(grid))         # ~38% of space inside
    truth = lambda P: Zt(P) - off
    f = truth(X)
    bh = d4.loo_exact(sysX, f).b_hat
    R = d4.conditional_realisations(sysX, f, grid, 150, bh, seed=tr, keep_masks=True)
    T = dd.tonnage(R.masks, bv, 2.7)
    tv = np.sum(truth(grid) < 0) * bv * 2.7
    if tr == 0:
        check("Tonnage equals mask sums", np.allclose(T.tonnes, R.masks.sum(1) * bv * 2.7))
    inside_cnt += T.p10 <= tv <= T.p90
cov = inside_cnt / ntr
check("P10-P90 tonnage band brackets the true tonnes in 60-100% of 20 truths (nominal 80%)",
      0.6 <= cov <= 1.0, f"coverage={cov:.2f}; {time.time()-t0:.0f}s")

# --- 2. drill targeting: does the chosen hole reduce real uncertainty? -----
r = np.random.default_rng(3)
cands = [dd.Candidate(np.array([x, y, 0.0]), 0.0, -90.0, D, f"C{i}")
         for i, (x, y) in enumerate(r.uniform(10, L - 10, (40, 2)))]
best_red, worst_red, rand_red = [], [], []
t0 = time.time()
for tr in range(6):
    Zt = d4.SpectralField(1.0, 20 * 300.0, 4000, seed=900 + tr)
    off = np.median(Zt(grid)) - 0.3 * np.std(Zt(grid))
    truth = lambda P: Zt(P) - off
    f = truth(X)
    bh = d4.loo_exact(sysX, f).b_hat
    R = d4.conditional_realisations(sysX, f, grid, 200, bh, seed=tr, keep_masks=True)
    var0 = np.var(dd.tonnage(R.masks, bv).tonnes, ddof=1)
    sel = dd.select_holes(R.masks, grid, cands, 1, spacing=D/10, max_dist=12.0, block_volume=bv)
    single = []
    for j in range(len(cands)):
        s1 = dd.select_holes(R.masks, grid, [cands[j]], 1, D/10, 12.0, bv)
        single.append(s1.gain[0] if s1.gain else 0.0)
    worst = int(np.argmin(single)); best = sel.order[0]
    def posterior_var(j):
        P = cands[j].trace(D / 10)
        X2 = np.vstack([X, P]); f2 = np.concatenate([f, truth(P)])
        s2 = d4.LinearSystem(X2)
        R2 = d4.conditional_realisations(s2, f2, grid, 200, bh, seed=50 + tr, keep_masks=True)
        return np.var(dd.tonnage(R2.masks, bv).tonnes, ddof=1)
    best_red.append(1 - posterior_var(best) / var0)
    worst_red.append(1 - posterior_var(worst) / var0)
    rand_red.append(1 - posterior_var(int(r.integers(len(cands)))) / var0)
print(f"   actual tonnage-variance reduction after drilling (mean of 6 truths): "
      f"VOI pick={np.mean(best_red):.1%}, random={np.mean(rand_red):.1%}, worst={np.mean(worst_red):.1%}; "
      f"{time.time()-t0:.0f}s")
check("VOI-selected hole removes more real uncertainty than the worst and a random hole",
      np.mean(best_red) > np.mean(rand_red) > np.mean(worst_red) - 0.02 and np.mean(best_red) > np.mean(worst_red))
sel3 = dd.select_holes(R.masks, grid, cands, 3, D/10, 12.0, bv)
print(f"   greedy 3-hole plan: {[cands[i].name for i in sel3.order]}, cumulative variance removed "
      f"{[f'{g:.0%}' for g in sel3.gain_frac]}")
check("Greedy gains are non-negative and cumulative fraction increases",
      all(g >= 0 for g in sel3.gain) and np.all(np.diff(sel3.gain_frac) >= -1e-12))

# --- 3. multi-domain categorical model -------------------------------------
rng = np.random.default_rng(0)
A = rng.random((50, 500)) < 0.4; B = rng.random((50, 500)) < 0.3   # overlapping domains
lab = dd.categorical([A, B], precedence=[1, 0])
pr = dd.domain_probabilities(lab, 2)
check("Categorical: exactly one label per block, probabilities sum to 1",
      np.allclose(pr.sum(0), 1.0) and np.all((lab == 2) == B) and np.all((lab == 1) == (A & ~B)))

# --- 4. known-fault blocks (experimental) ----------------------------------
fault = dd.PlaneFault(np.array([100.0, 0, 0]), np.array([1.0, 0, 0]))   # vertical, x = 100
def contact(P):  # dipping contact, thrown 30 m down east of the fault; inside = below
    zc = -50.0 + 0.1 * P[:, 0] - np.where(P[:, 0] > 100, 30.0, 0.0)
    return zc - P[:, 2]
gF, _ = box_grid(L, D, 40, 48)
Xf, hf = vholes(25, L, D, 40, 7)
ff = contact(Xf)
plain = d4.LinearSystem(Xf).fit(ff)
fb = dd.FaultBlocks([fault]).fit(Xf, ff)
tg = contact(gF) < 0
band = np.abs(gF[:, 0] - 100) < 40
mis_plain = np.mean(((d4.evaluate(plain, Xf, gF) < 0) != tg)[band])
mis_fault = np.mean(((fb.evaluate(gF) < 0) != tg)[band])
check("Fault blocks cut misclassification within 40 m of the fault by more than half",
      mis_fault < 0.5 * mis_plain, f"plain={mis_plain:.2%}, fault blocks={mis_fault:.2%}")
mk = fb.realisations(grid, 30, seed=1)
check("Fault-block realisations run, every grid block modelled", mk.shape == (30, len(grid)) and not fb.unmodelled.any())

# --- 5. adaptive octree -----------------------------------------------------
Xo, ho = vholes(40, L, D, 12, 9)
fo = Xo[:, 2] + 60 - 15 * np.sin(2 * np.pi * Xo[:, 0] / 150)
co = d4.LinearSystem(Xo).fit(fo)
fun = lambda P: d4.evaluate(co, Xo, P)
fine = 2.5
t0 = time.time()
oc = dd.adaptive_evaluate(fun, [0, 0, -D], [L, L, 0], base=20.0, levels=3, band=3.0)
t_oc = time.time() - t0
v_oc = np.sum(oc.volumes[oc.values < 0])
gf, bvf = box_grid(L, D, int(L / fine), int(D / fine))
t0 = time.time(); vf_vals = fun(gf); t_full = time.time() - t0
v_full = np.sum(vf_vals < 0) * bvf
print(f"   octree volume exact: {v_oc:.1f} vs {v_full:.1f}")
print(f"   octree: {oc.n_evals} evaluations vs {len(gf)} on the full {fine} m grid "
      f"({len(gf)/oc.n_evals:.1f}x fewer, {t_full/t_oc:.1f}x faster); volume {v_oc:,.0f} vs {v_full:,.0f} m3")
check("Octree volume within 0.5% of full fine grid, with >5x fewer evaluations",
      abs(v_oc - v_full) / v_full < 0.005 and len(gf) / oc.n_evals > 5)
oc2 = dd.adaptive_evaluate(fun, [0, 0, -D], [L, L, 0], base=17.0, levels=3, band=3.0)
v2 = np.sum(oc2.volumes[oc2.values < 0])
check("Octree off-lattice (base 17 m, overhanging edge cells) volume within 1% of fine grid",
      abs(v2 - v_full) / v_full < 0.01, f"{v2:,.0f} vs {v_full:,.0f}; box volume check "
      f"{oc2.volumes.sum():,.0f} vs {L*L*D:,.0f}")

print("\nALL PASS" if ok_all else "\nSOME TESTS FAILED")


def test_all_checks_pass():
    """Every check above (run at import) must pass."""
    assert ok_all
