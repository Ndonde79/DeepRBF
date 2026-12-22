# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""4.0.1 regressions for two optional native classes (system audit, 18 Dec 2026, section 02):
weighted-trend regularisation sign; geological gradient constraints for spherical / exponential / Cauchy kernels."""
import numpy as np
import pytest
import deeprbf_recovered as n


def _data(seed=0, m=48):
    r = np.random.default_rng(seed); X = r.uniform(0, 100, (m, 3)); v = np.sin(X[:, 0] / 25) + X[:, 1] / 100 - X[:, 2] / 80
    return X, v


def _saddle(X, v, kernel, eps, reg):
    """Independent signed reference: [[K + s*reg*I, P], [P^T, 0]] with s = -1 for order-1 CPD kernels."""
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    K = {'linear': d, 'multiquadric': np.hypot(d, eps), 'gaussian': np.exp(-(d / eps) ** 2)}[kernel]
    s = -1.0 if kernel in ('linear', 'multiquadric') else 1.0
    m = len(X); P = np.c_[np.ones(m), X]; A = np.block([[K + s * reg * np.eye(m), P], [P.T, np.zeros((4, 4))]])
    c = np.linalg.solve(A, np.r_[v, np.zeros(4)])
    def pred(Y):
        dy = np.linalg.norm(Y[:, None] - X[None], axis=2)
        Ky = {'linear': dy, 'multiquadric': np.hypot(dy, eps), 'gaussian': np.exp(-(dy / eps) ** 2)}[kernel]
        return Ky @ c[:m] + c[m] + Y @ c[m + 1:]
    return pred


@pytest.mark.parametrize("kernel", ["linear", "multiquadric", "gaussian"])
def test_weighted_trend_unit_weights_equal_exact_fit(kernel):
    X, v = _data(); T = np.random.default_rng(1).uniform(0, 100, (16, 3)); eps, reg = 30.0, 0.5
    trend = n.NativeTrendImplicitModel(kernel, eps, reg); trend.fit_signed_constraints(X.tolist(), v.tolist(), [1.0] * len(X))
    ref = _saddle(X, v, kernel, eps, reg)(T)
    assert np.max(np.abs(np.asarray(trend.predict(T.tolist())) - ref)) < 1e-8     # 4.0.0: 0.30 (linear), 5.9 (MQ)
    w = np.linspace(0.5, 2.0, len(X)); t2 = n.NativeTrendImplicitModel(kernel, eps, reg); t2.fit_signed_constraints(X.tolist(), v.tolist(), w.tolist())
    assert np.isfinite(t2.predict(T.tolist())).all()


@pytest.mark.parametrize("kernel", ["gaussian", "cubic", "multiquadric", "inverse_multiquadric", "thin_plate", "gen_cauchy:1:2"])
@pytest.mark.parametrize("drift", [False, True])
def test_gradient_constraint_slope_is_honoured(kernel, drift):
    r = np.random.default_rng(3); P = r.uniform(0, 40, (16, 3))
    m = n.NativeGeologicalImplicitModel(kernel, 20.0 if kernel.startswith("gen_cauchy") else 10.0, 1e-9); m.set_use_polynomial_drift(drift)
    g = np.array([[20.3, 19.7, 20.1]])
    for sign in (1.0, -1.0):
        m.fit_constraints_with_gradients(P[:8].tolist(), P[8:12].tolist(), P[12:].tolist(), g.tolist(), [[1.0, 0.0, 0.0]], [sign],
                                         inside_value=1e-6, outside_value=-1e-6, interface_weight=1.0, inside_weight=1.0,
                                         outside_weight=1.0, gradient_weight=10.0)
        h = 1e-4; s = (m.predict((g + [h, 0, 0]).tolist())[0] - m.predict((g - [h, 0, 0]).tolist())[0]) / (2 * h)
        assert abs(s - sign) < 0.01, f'{kernel}: slope {s:.3f} for target {sign}'


@pytest.mark.parametrize("kernel", ["spherical", "exponential", "linear", "gen_cauchy"])
def test_gradient_constraints_rejected_for_cusp_kernels(kernel):
    """4.0.0 fitted these with the derivative of r: requested +1, measured -0.647 (spherical), -0.275 (exponential),
    -0.463 (default generalised Cauchy, power 1.667). Gradient points are centres, where these kernels have a cusp."""
    P = np.random.default_rng(4).uniform(0, 40, (12, 3))
    m = n.NativeGeologicalImplicitModel(kernel, 60.0, 1e-6)
    with pytest.raises(Exception, match="not differentiable"):
        m.fit_constraints_with_gradients(P[:6].tolist(), P[6:9].tolist(), P[9:].tolist(), P[:1].tolist(), [[1.0, 0, 0]], [1.0])
