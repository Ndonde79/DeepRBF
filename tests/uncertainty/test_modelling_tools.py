"""Tiled evaluator, anisotropy frame, lode linking and categorical assembly on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from deeprbf.evaluate import Anisotropy, evaluate_tiled
from deeprbf.uncertainty import interpolate, realisations
from deeprbf import lodes


def _field_case(seed=3, n=400):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(0, 300, n), rng.uniform(0, 200, n), rng.uniform(-100, 0, n)]
    f = X[:, 2] + 50 - 10 * np.sin(X[:, 0] / 40)
    G = np.c_[rng.uniform(0, 300, 500), rng.uniform(0, 200, 500), rng.uniform(-100, 0, 500)]
    return X, f, G


def test_interpolate_honours_data_and_is_deterministic():
    X, f, _ = _field_case()
    s = interpolate(X, f, X[:50], tau=0.0)
    assert np.allclose(s, f[:50], atol=1e-6)
    assert np.array_equal(interpolate(X, f, X[:50], 0.1), interpolate(X, f, X[:50], 0.1))


def test_realisation_mean_is_not_the_interpolant():
    """Documented trap: one realisation's mean_field carries simulation noise."""
    X, f, G = _field_case()
    s = interpolate(X, f, G, tau=0.1)
    r = realisations(X, f, G, b=1.0, tau=0.1, nreal=1, seed=0)
    assert np.abs(r["mean_field"] - s).max() > 1e-3


def test_tiled_equals_global_when_one_tile_covers_all():
    X, f, G = _field_case()
    g = interpolate(X - X.mean(0), f, G - X.mean(0), tau=0.05)
    t = evaluate_tiled(X, f, G, tau=0.05, tile=10_000, margin=0, max_points=10_000)
    assert np.abs(t - g).max() < 1e-8


def test_tiled_close_to_global_with_small_tiles():
    X, f, G = _field_case(n=900)
    g = interpolate(X - X.mean(0), f, G - X.mean(0), tau=0.05)
    t = evaluate_tiled(X, f, G, tau=0.05, tile=60, margin=60, max_points=10_000)
    assert np.median(np.abs(t - g)) < 0.5


def test_anisotropy_axes_orthonormal_and_scaling():
    A = Anisotropy(strike=75, dip=80, plunge=15, ratios=(4, 2, 1))
    M = A.axes()
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-12)
    major = M[0]
    p = A.transform(np.vstack([np.zeros(3), 8 * major]))
    assert np.isclose(np.linalg.norm(p[1] - p[0]), 2.0)


def _stacked_veins(seed=0):
    """Two vertical E-W veins (y = 0 and y = 20, 4 m wide, down to -100 m), drilled from y = -25 by holes
    dipping 45-70 degrees north on 12 m sections, so the veins are cut at a range of depths."""
    rng = np.random.default_rng(seed)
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
                rows.append((hid, float(k), float(k + 1), *p, int(ore)))
    return pd.DataFrame(rows, columns=["HID", "FROM", "TO", "X", "Y", "Z", "ORE"])


def test_sample_types_filter():
    S = _stacked_veins()
    S["SAMPLE_TYPE"] = "drillhole"; S.loc[S.index[:10], "SAMPLE_TYPE"] = "channel"
    assert len(lodes.geometry_samples(S)) == len(S) - 10
    S.loc[S.index[0], "SAMPLE_TYPE"] = "mystery"
    with pytest.raises(ValueError):
        lodes.geometry_samples(S)


def test_linking_separates_stacked_veins_and_one_intercept_per_hole():
    S = _stacked_veins()
    I, M = lodes.build_intercepts(S, max_internal_waste=2.0)
    L = lodes.link_intercepts(I, M, S, lodes.VeinFrame(strike=90, dip=90), min_holes=3)
    k = L[L.LODE > 0]
    assert k.LODE.nunique() == 2
    assert k.groupby("LODE").HID.apply(lambda h: h.is_unique).all()
    w_by_lode = k.groupby("LODE").w.agg(["min", "max"])
    assert (w_by_lode["max"] - w_by_lode["min"]).max() < 6.0       # no chaining across the 20 m gap
    assert k.ORE_LENGTH.sum() / I.ORE_LENGTH.sum() > 0.95


def test_compare_frames_prefers_true_orientation():
    S = _stacked_veins()
    I, M = lodes.build_intercepts(S, max_internal_waste=2.0)
    T = lodes.compare_frames(I, M, S, [lodes.VeinFrame(90, 30), lodes.VeinFrame(0, 90), lodes.VeinFrame(60, 60),
                                       lodes.VeinFrame(90, 60), lodes.VeinFrame(90, 90)],
                             min_holes=3)
    assert (T.iloc[0].strike, T.iloc[0].dip) == (90, 90)


def test_lode_fields_and_categorical_no_overlap():
    S = _stacked_veins()
    I, M = lodes.build_intercepts(S, max_internal_waste=2.0)
    L = lodes.link_intercepts(I, M, S, lodes.VeinFrame(90, 90), min_holes=3)
    gx, gy, gz = np.meshgrid(np.arange(0, 240, 3.0), np.arange(-10, 31, 1.5), np.arange(-98, -2, 3.0), indexing="ij")
    N = np.c_[gx.ravel(), gy.ravel(), gz.ravel()]
    A = Anisotropy(strike=90, dip=90, ratios=(4.0, 2.0, 1.0))
    F = lodes.lode_fields(S, L, M, N, A, tau=0.1, close_range=6.0)
    lab = lodes.assemble_categorical(F)
    assert set(np.unique(lab)) <= {0, 1, 2}
    inside = [np.isin(np.arange(len(N)), F.index[k][F.value[k] < 0]) for k in F.index]
    assert (lab > 0).sum() <= sum(m.sum() for m in inside)
    # each lode sits on its own vein: mean |y - vein centre| small
    for k in (1, 2):
        y = N[lab == k, 1]
        assert len(y) > 0
        assert min(abs(np.median(y) - 0.0), abs(np.median(y) - 20.0)) < 2.0
    # honouring: ore samples inside the categorical model
    from scipy.spatial import cKDTree
    _, nn = cKDTree(N).query(S[["X", "Y", "Z"]].to_numpy())
    ore = S.ORE.to_numpy() == 1
    inbox = (S.Z.to_numpy() < -3) & (S.Z.to_numpy() > -97) & (S.X.to_numpy() < 237)
    assert (lab[nn][ore & inbox] > 0).mean() > 0.85
    assert (lab[nn][~ore & inbox] > 0).mean() < 0.10
