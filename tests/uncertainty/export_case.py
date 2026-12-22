"""Export a case from the Python reference for the C++ cross-check (tests/uncertainty/test_core.cpp, run by ctest)."""
import sys, pathlib
import numpy as np
from deeprbf.uncertainty import _reference as d4

out = pathlib.Path(sys.argv[1])
rng = np.random.default_rng(5)
n = 300
X = np.column_stack([rng.uniform(0, 100, n), rng.uniform(0, 100, n), rng.uniform(-80, 0, n)])
f = X[:, 2] + 40 - 10 * np.sin(2 * np.pi * X[:, 0] / 80)
lo = d4.loo_exact(d4.LinearSystem(X, tau=0.2), f)

w = d4.VelocityWarp(3, 50.0, X.mean(0), seed=9)
w.set(rng.normal(0, 4.0, w.nparams))
U = w(X[:20])
det = np.linalg.det(w.jacobian(X[:20]))

with open(out, "w") as fh:
    fh.write(f"{n}\n")
    for p, v in zip(X, f):
        fh.write(f"{p[0]:.17g} {p[1]:.17g} {p[2]:.17g} {v:.17g}\n")
    fh.write(" ".join(f"{e:.17g}" for e in lo.e) + "\n")
    fh.write(f"{lo.b_hat:.17g}\n")
    fh.write(f"{w.nfeat}\n")
    fh.write(" ".join(f"{v:.17g}" for v in w.Om.ravel()) + "\n")
    fh.write(" ".join(f"{v:.17g}" for v in w.ph) + "\n")
    fh.write(" ".join(f"{v:.17g}" for v in w.theta.ravel()) + "\n")
    fh.write(" ".join(f"{v:.17g}" for v in w.centre) + "\n")
    for u in U:
        fh.write(f"{u[0]:.17g} {u[1]:.17g} {u[2]:.17g}\n")
    fh.write(" ".join(f"{v:.17g}" for v in det) + "\n")
print("exported", out)
