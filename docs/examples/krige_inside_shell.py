# Estimate Au inside the 0.3 g/t shell on block support, then run SGS and SIS (GSLIB conventions).
#
# 4.0.1: samples are selected by DOMAIN (membership of the solid), not by assay. Selecting only composites at or
# above the cut-off removes the internal dilution the shell contains and biases grades high (review, 18 Dec 2026:
# the mean over 25,573 common estimates moved from 2.431 to 2.004 g/t when only the selector changed). Blocks are
# estimated as blocks (explicit discretisation), and tonnes and metal use the share of each block inside the solid.
import numpy as np, pandas as pd
import deeprbf_recovered as d
from deeprbf.workflow import mesh
from deeprbf.workflow.blocks import block_ordinary_kriging, discretise, fraction_inside
from deeprbf.uncertainty import resolve_collocated

comp = pd.read_csv("out/Kilamongo_Au_0.3_indicator_composites.csv")
# Composites sharing a location (twinned or repeated intervals) make kriging singular; the estimators refuse them.
# Here they are averaged, an explicit replicate rule (the Kilamongo study did the same); choose rule='support'
# to keep the longer interval instead.
xyz, au, groups = resolve_collocated(comp[["X", "Y", "Z"]].to_numpy(), comp["value"].to_numpy(), tol=1e-6, rule="mean")
print(f"{len(comp)} composites, {sum(len(g) > 1 for g in groups)} shared locations averaged")
shell = mesh.read_wireframe("out/Kilamongo_Au_0.3_indicator.dtm")

# Domain selection: every composite inside the solid, whatever its grade (exact shared-edge rule).
inside, on_boundary = mesh.inside(shell, xyz, return_boundary=True)
print(f"composites inside the shell: {inside.sum()} ({on_boundary.sum()} on its surface, listed for review)")

# 5 x 5 x 2.5 m blocks; keep those with any part inside the shell, weighted by the share inside.
size = np.array([5.0, 5.0, 2.5])
V = shell.reshape(-1, 3); lo, hi = V.min(0), V.max(0)       # blocks over the solid's extent
axes = [np.arange(lo[i] + size[i] / 2, hi[i], size[i]) for i in range(3)]
centres = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
frac, _ = fraction_inside(shell, centres, size, nd=(2, 2, 2))   # finer nd for a more exact share
keep = frac > 0
centres, frac = centres[keep], frac[keep]
block_id = np.flatnonzero(keep)                       # stable IDs: position in the full grid

# Variogram: nugget + one spherical structure, GSLIB angles (azimuth, dip, rake)
vario = d.GSLIBVariogram(0.3, [d.GSLIBStructure("spherical", 0.7, 52.6, 43.9, 11.7,
                                                  azimuth=68.0, dip=18.0, rake=0.0)])
search = d.SearchEllipsoid(100.0, 80.0, 25.0, azimuth=68.0, dip=18.0, rake=0.0)

ok = block_ordinary_kriging(xyz[inside], au[inside], centres, size, vario, search,
                            max_data=24, min_data=4, nd=(3, 3, 3))
est = ok["estimate"].copy()
density = 2.7
tonnes = np.prod(size) * frac * density               # block volume inside the solid only
good = ok["status"] == "ok"
metal = np.nansum(tonnes[good] * est[good])
print(f"{len(centres)} blocks touching the shell ({(~good).sum()} unestimated: "
      f"{dict(zip(*np.unique(ok['status'][~good], return_counts=True)))}); "
      f"{tonnes[good].sum():,.0f} t at {metal / tonnes[good].sum():.2f} g/t inside the solid")
blocks = pd.DataFrame(dict(block_id=block_id, X=centres[:, 0], Y=centres[:, 1], Z=centres[:, 2],
                           fraction_inside=frac, grade=est, status=ok["status"], n_samples=ok["n_samples"]))

# Ten SGS realisations at the discretisation points, averaged to blocks (normal-score transform inside)
P = discretise(centres, size, nd=(2, 2, 2))
sim = d.sgs_gslib(xyz[inside].tolist(), au[inside].tolist(), P.reshape(-1, 3).tolist(), vario, search,
                  n_realizations=10, seed=69069)
sim_blocks = np.asarray(sim).reshape(len(centres), P.shape[1], 10).mean(1)   # (nodes, realisations) -> blocks
print("SGS block realisations (blocks x realisations)", sim_blocks.shape, f"mean {sim_blocks.mean():.2f} g/t")

# SIS of ore / waste at block centroids (probabilities, not grades), one standardised variogram per category
cat = (au >= 0.3).astype(int)                         # indicator of the merged composites
v1 = d.GSLIBVariogram(0.1, [d.GSLIBStructure("spherical", 0.9, 52.6, 43.9, 11.7,
                                                68.0, 18.0, 0.0)])
real = d.sis_gslib(xyz.tolist(), cat.tolist(), centres.tolist(), [0, 1], [v1, v1], search,
                   n_realizations=10, seed=69069)
print("SIS", np.asarray(real).shape, f"P(ore) mean {(np.asarray(real) == 1).mean():.2f}")
