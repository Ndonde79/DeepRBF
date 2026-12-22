# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""SNESIM 4.0.1 regressions (MPS check, 18 Dec 2026):
rotation/affinity must transform simulated features; hard data off a coarse lattice must condition that grid
(relocation); soft data equal to the target must change nothing; realisation seeds must not collide; native draws
must not depend on the C++ standard library."""
import dataclasses
import numpy as np
import pytest
from deeprbf.snesim import SNESIMConfig, simulate_snesim, transform_training_image, UNKNOWN


def stripes(ny, nx, period=10, width=4):
    yy, xx = np.mgrid[0:ny, 0:nx]
    return (((yy + np.round(2 * np.sin(xx / 9.0))) % period) < width).astype(np.int64)


def gamma(s, dy, dx):
    s = np.asarray(s, float)
    return float(np.mean([np.mean((r[dy:, dx:] - r[:r.shape[0] - dy, :r.shape[1] - dx]) ** 2) / 2 for r in s]))


CFG = SNESIMConfig(max_conditioning_nodes=20, min_replicates=5, n_multigrids=2, search_radii=(5., 5., 0.), seed=7, n_realizations=2)


def test_training_image_transform():
    ti = stripes(20, 30)
    assert transform_training_image(ti) is ti
    r = transform_training_image(ti, (90., 0., 0.))
    assert r.shape == (30, 20) and set(np.unique(r)) <= {0, 1}
    # azimuth is counterclockwise in the (x = column, y = row) frame, as for the search ellipse since 3.x
    assert np.array_equal(r, np.rot90(ti, -1))
    a = transform_training_image(ti, affinity=(1., 2., 1.))
    assert a.shape == (39, 30) and np.array_equal(a[0::2], ti) and np.array_equal(a[1::2], ti[:-1])


def test_rotation_turns_features():
    ti = stripes(60, 60)
    s0, _ = simulate_snesim(ti, (40, 40), config=CFG)
    s9, _ = simulate_snesim(ti, (40, 40), config=dataclasses.replace(CFG, search_angles_deg=(90., 0., 0.)))
    assert gamma(s0, 0, 3) < 0.5 * gamma(s0, 3, 0)          # E-W continuity as in the training image
    assert gamma(s9, 3, 0) < 0.6 * gamma(s9, 0, 3)          # N-S after a 90 degree rotation (4.0.0: unchanged)
    sm, _ = simulate_snesim(ti, (40, 40), config=CFG, rotation_map=np.full((40, 40), 90.))
    assert gamma(sm, 3, 0) < 0.6 * gamma(sm, 0, 3)


def test_affinity_thickens_features():
    ti = stripes(60, 60)
    s0, _ = simulate_snesim(ti, (40, 40), config=CFG)
    s2, _ = simulate_snesim(ti, (40, 40), config=dataclasses.replace(CFG, affinity=(1., 2., 1.)))
    assert run_length(s2) > 1.4 * run_length(s0)            # stripe thickness along y (4.0.0: unchanged)


def run_length(s):
    """Mean length of runs of equal category down the columns."""
    runs = []
    for r in s:
        for col in r.T:
            cut = np.flatnonzero(np.diff(col)) + 1
            runs += list(np.diff(np.r_[0, cut, len(col)]))
    return float(np.mean(runs))


@pytest.mark.parametrize("backend", ["python", "native"])
def test_hard_data_off_coarse_lattice_condition_coarse_grids(backend):
    ti = stripes(60, 60); truth = stripes(48, 48); hard = np.full((48, 48), UNKNOWN, np.int64); cols = [5, 15, 23, 33, 41]
    for c in cols: hard[::3, c] = truth[::3, c]
    cfg = SNESIMConfig(max_conditioning_nodes=24, min_replicates=5, n_multigrids=3, search_radii=(6., 6., 0.), seed=3, n_realizations=6)
    s, d = simulate_snesim(ti, (48, 48), config=cfg, hard_data=hard, backend=backend)
    assert all(x['relocated_hard'] > 0 for x in d)
    assert np.all(s[:, ::3][:, :, cols] == truth[::3][:, cols])
    agree = np.mean([r[y, c + dx] == truth[y, c] for r in s for c in cols for y in range(0, 48, 3) for dx in (-2, -1, 1, 2)])
    assert agree > 0.85                                       # 4.0.0: 0.65 (training image 0.955)


@pytest.mark.parametrize("backend", ["python", "native"])
def test_uninformative_soft_data_change_nothing(backend):
    ti = stripes(60, 60); p1 = float(ti.mean()); tgt = {0: p1, 1: 1 - p1}    # target differs from TI prior
    soft = np.empty((40, 40, 2)); soft[..., 0] = tgt[0]; soft[..., 1] = tgt[1]
    cfg = dataclasses.replace(CFG, target_proportions=tgt, seed=5)
    a, _ = simulate_snesim(ti, (40, 40), config=cfg, backend=backend)
    b, _ = simulate_snesim(ti, (40, 40), config=cfg, soft_probabilities=soft, backend=backend)
    assert np.array_equal(a, b)                               # 4.0.0: P(1) moved from 0.48 to 0.55


@pytest.mark.parametrize("backend", ["python", "native"])
def test_realisation_seeds_do_not_collide(backend):
    ti = stripes(40, 40); cfg = dataclasses.replace(CFG, max_conditioning_nodes=12, search_radii=(4., 4., 0.))
    a, _ = simulate_snesim(ti, (24, 24), config=cfg, seed=0, backend=backend)
    b, _ = simulate_snesim(ti, (24, 24), config=cfg, seed=104729, backend=backend)
    assert not np.array_equal(a[1], b[0])                     # 4.0.0: identical (seed + 104729 r)
    c, _ = simulate_snesim(ti, (24, 24), config=cfg, seed=0, backend=backend)
    assert np.array_equal(a, c)


def test_native_golden_realisation_is_platform_independent():
    """Pinned draws: std::shuffle / discrete_distribution replaced by explicit algorithms on mt19937_64."""
    ti = stripes(30, 30, period=6, width=2)
    cfg = SNESIMConfig(max_conditioning_nodes=8, min_replicates=3, n_multigrids=2, search_radii=(3., 3., 0.), seed=11, n_realizations=1)
    s, _ = simulate_snesim(ti, (8, 8), config=cfg, backend='native')
    assert int(s.sum()) == GOLDEN_SUM and int((s[0] * np.arange(64).reshape(8, 8)).sum()) == GOLDEN_WEIGHTED


GOLDEN_SUM, GOLDEN_WEIGHTED = 18, 408   # Linux GCC 11, 18 Dec 2026; must match the Windows MSVC build
