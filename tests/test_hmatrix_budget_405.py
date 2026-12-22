"""4.0.5: H-matrix low-rank memory budget; over budget the iterative fit uses the exact matrix-free product."""
import numpy as np, pytest, deeprbf_recovered as d
from test_large_rbf_solver import drillholes
M = d.NativeExactRBFImplicitModel


@pytest.fixture(autouse=True)
def _reset():
    yield
    M.set_hmatrix_lowrank_memory_mb(4096.0); M.force_iterative_solver(False); M.set_hmatrix('auto')


def _fit(budget):
    M.set_hmatrix_lowrank_memory_mb(budget); M.force_iterative_solver(True); M.set_hmatrix('on')
    x, y = drillholes(holes=30, samples=60, seed=5)
    m = M('linear', 1.0, 0.0); m.set_drift('linear'); m.fit(x.tolist(), y.tolist()); return m, x, y


def test_budget_validates():
    for bad in (0.0, -1.0, float('nan')):
        with pytest.raises((ValueError, RuntimeError)): M.set_hmatrix_lowrank_memory_mb(bad)
    assert M.hmatrix_lowrank_memory_mb() == 4096.0


def test_over_budget_falls_back_with_same_answer():
    a, x, y = _fit(4096.0); b, _, _ = _fit(0.01)
    ia, ib = a.iterative_info(), b.iterative_info()
    assert ia['hmatrix_budget_fallback'] == 0.0 and ib['hmatrix_budget_fallback'] == 1.0
    assert 'after_hmatrix_memory_budget' in b.solver_backend()
    q = np.random.default_rng(1).uniform(x.min(0), x.max(0), (300, 3)).tolist()
    pa, pb = np.asarray(a.predict(q)), np.asarray(b.predict(q))
    assert np.abs(pa - pb).max() < 1e-3 * max(1.0, np.abs(pa).max())
    f = np.asarray(b.predict(x.tolist())); nz = y != 0
    assert np.all(np.sign(f[nz]) == np.sign(y[nz]))
