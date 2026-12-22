"""Engine v4 submodule vs a NumPy-only reference (no SciPy needed)."""
import sys, pathlib
import numpy as np
import deeprbf_recovered as eng
v4 = eng.v4

def ref_system(X, tau):
    n = len(X); D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    B = np.zeros((n + 4, n + 4)); B[:n, :n] = -D + tau * np.eye(n)
    P = np.hstack([np.ones((n, 1)), X]); B[:n, n:] = P; B[n:, :n] = P.T
    return B

rng = np.random.default_rng(2)
X = np.column_stack([rng.uniform(0, 200, 500), rng.uniform(0, 200, 500), rng.uniform(-120, 0, 500)])
f = X[:, 2] + 60 - 15 * np.sin(2 * np.pi * X[:, 0] / 150)
B = ref_system(X, 0.2); Bi = np.linalg.inv(B); n = len(X)
coef = Bi @ np.concatenate([f, np.zeros(4)])
dinv = np.diag(Bi)[:n]; e_ref = coef[:n] / dinv; b_ref = coef[:n] @ f / (n - 4)
r = v4.loo(X, f, tau=0.2, method="exact")
print("exact LOO max diff", np.abs(r["e"] - e_ref).max(), "| b_hat", r["b_hat"], b_ref, "| solver", r["solver"])
p = v4.loo(X, f, tau=0.2, method="probing", radius=60.0)
pe = np.median(np.abs(p["dinv"] - dinv) / dinv)
print("probing median rel diag err", pe, "solves", p["nsolves"])
g = X[:40]
R = v4.realisations(X, f, g, b=b_ref, nreal=30, keep_masks=True, block_tonnes=np.full(40, 337.5))
tons = np.allclose(R["tonnes"], R["masks"].astype(float) @ np.full(40, 337.5))
hon = np.array_equal(R["p_inside"], (f[:40] < 0).astype(float))
print("masks", R["masks"].shape, "| tonnes consistent", tons, "| P(inside) at data == data sign", hon)
W = v4.VelocityWarp(rng.normal(0, 1 / 60, 9), rng.uniform(0, 6.28, 3), rng.normal(0, 3, 18), X.mean(0))
det = W.jacobian_det(X[:200])
print("warp det J min", det.min(), "| Lipschitz", W.lipschitz())
ok = np.abs(r["e"] - e_ref).max() < 1e-6 and abs(r["b_hat"] - b_ref) < 1e-8 * abs(b_ref) and pe < 0.02 and tons and hon and det.min() > 0
print("V4 MODULE", "PASS" if ok else "FAIL")


def test_native_module_matches_reference():
    assert ok
