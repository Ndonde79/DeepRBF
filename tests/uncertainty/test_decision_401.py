"""Isotonic ties and adaptive-grid clipping (system audit, 18 Dec 2026, release criteria 4 and 5)."""
import numpy as np
import pytest
from deeprbf.uncertainty import isotonic_fit_apply, adaptive_evaluate
from deeprbf.uncertainty import _decision_reference as dd


@pytest.mark.parametrize("order", ["pos_first", "neg_first", "mixed"])
def test_tied_predictions_are_pooled(order):
    p = np.full(40, 0.5); y = np.r_[np.ones(20), np.zeros(20)]
    if order == "neg_first": y = y[::-1]
    if order == "mixed": y = np.tile([1.0, 0.0], 20)
    assert np.allclose(isotonic_fit_apply(p, y, [0.5], min_block=20), 0.5)        # 4.0.0: 0.0 or 0.5 by order
    assert np.allclose(dd.IsotonicMap.fit(p, y, 20)(np.array([0.5])), 0.5)


def test_adaptive_grid_evaluates_clipped_cells():
    plane = lambda P: np.asarray(P)[:, 0] - 1.2                                   # inside where x < 1.2
    for impl in (lambda *a, **k: adaptive_evaluate(*a, **k), lambda *a, **k: _as_dict(dd.adaptive_evaluate(*a, **k))):
        r = impl(plane, [0, 0, 0], [1.1, 1, 1], 1.0, 0, 0.0)
        c = np.asarray(r["centres"]); assert c[:, 0].max() <= 1.1                 # 4.0.0: a centre at x = 1.5
        vol = np.asarray(r["volumes"]); v = np.asarray(r["values"])
        assert abs(vol.sum() - 1.1) < 1e-12 and abs(vol[v < 0].sum() - 1.1) < 1e-12   # 4.0.0: 1.0 of 1.1 inside
        r = impl(plane, [0, 0, 0], [3.3, 1, 1], 1.0, 3, 0.05)
        vol = np.asarray(r["volumes"]); v = np.asarray(r["values"])
        assert abs(vol.sum() - 3.3) < 1e-12 and abs(vol[v < 0].sum() - 1.2) <= 0.125
    # a steep field needs its gradient bound to be refined at all
    steep = lambda P: 50.0 * (np.asarray(P)[:, 0] - 1.03)
    a = adaptive_evaluate(steep, [0, 0, 0], [2, 1, 1], 1.0, 3, 0.0)
    b = adaptive_evaluate(steep, [0, 0, 0], [2, 1, 1], 1.0, 3, 0.0, lipschitz=50.0)
    assert len(b["values"]) > len(a["values"])


def _as_dict(r):
    return dict(centres=r.centres, values=r.values, volumes=r.volumes)
