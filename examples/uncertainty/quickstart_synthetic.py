"""DeepRBF 4.0 quickstart on synthetic data (about three minutes on two cores, no input files).

Two vertical east-west lodes, 20 m apart, cut at a range of depths by holes dipping 45-70 degrees:
  1. lode modelling: intercepts, frame comparison, linking, one field per lode, one categorical model;
  2. geometry uncertainty for the first lode: nugget, slope, realisations, P10/P50/P90 volumes.
"""
import numpy as np
import pandas as pd

import deeprbf
from deeprbf import lodes, uncertainty as u

rng = np.random.default_rng(7)
rows, hid = [], 0
for x in np.arange(0, 240, 12.0):
    for dip in (45.0, 52.0, 60.0, 68.0):
        hid += 1
        dr = np.radians(dip + rng.uniform(-2, 2))
        d = np.array([0.0, np.cos(dr), -np.sin(dr)])
        c = np.array([x + rng.uniform(-1, 1), -25.0, 0.0])
        for k in range(120):
            p = c + (k + 0.5) * d
            ore = (abs(p[1]) < 2.0 or abs(p[1] - 20.0) < 2.0) and p[2] > -100
            rows.append((hid, float(k), k + 1.0, *p, int(ore)))
S = pd.DataFrame(rows, columns=["HID", "FROM", "TO", "X", "Y", "Z", "ORE"])
print(f"DeepRBF {deeprbf.__version__}: {S.HID.nunique()} holes, {len(S)} samples, {S.ORE.sum()} ore samples")

# 1. lodes
I, M = lodes.build_intercepts(S, max_internal_waste=2.0)
frames = [lodes.VeinFrame(s, d) for s in (60, 90, 120) for d in (60, 90)]
print(lodes.compare_frames(I, M, S, frames, min_holes=3).head(3).to_string(index=False))
L = lodes.link_intercepts(I, M, S, lodes.VeinFrame(90, 90), min_holes=3)
gx, gy, gz = np.meshgrid(np.arange(0, 240, 3.0), np.arange(-10, 31, 1.5), np.arange(-98, -2, 3.0), indexing="ij")
nodes = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
aniso = deeprbf.Anisotropy(strike=90, dip=90, ratios=(4.0, 2.0, 1.0))
F = lodes.lode_fields(S, L, M, nodes, aniso, tau=0.1, close_range=6.0)
label = lodes.assemble_categorical(F)
cell = 3.0 * 1.5 * 3.0
for k in sorted(set(label) - {0}):
    print(f"lode {k}: {int((L.LODE == k).sum())} intercepts, volume {np.sum(label == k) * cell:,.0f} m3")

# 2. uncertainty for lode 1: signed distance to its walls (negative inside), clipped at 10 m
X = S[["X", "Y", "Z"]].to_numpy()
f = np.clip(np.abs(S.Y.to_numpy()) - 2.0, -2.0, 10.0)
keep = (np.abs(S.Y.to_numpy()) < 12) & (S.Z.to_numpy() > -100)
Xk, fk, hk = X[keep], f[keep], S.HID.to_numpy()[keep]
tau, _ = u.tune_nugget(Xk, fk, hk, taus=[0.0, 0.1, 1.0])
b = u.slope_contacts(Xk, fk, hk, tau=tau)
grid = nodes[np.abs(nodes[:, 1]) < 10]
r = u.realisations(Xk, fk, grid, b=max(b, 1e-6), tau=tau, nreal=100, seed=1, keep_masks=True,
                   block_tonnes=np.full(len(grid), cell * 2.7))
t10, t50, t90 = np.percentile(r["tonnes"], [10, 50, 90])
print(f"lode 1 uncertainty: tau={tau}, slope={b:.3g}, tonnes P10/P50/P90 = {t10:,.0f} / {t50:,.0f} / {t90:,.0f}")
print("QUICKSTART OK")
