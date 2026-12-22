import numpy as np, pytest
from deeprbf import kernels as k


def test_catalogue_matches_engine_rules():
    import deeprbf_recovered as n
    for name, e in k.CATALOGUE.items():
        m = n.NativeExactRBFImplicitModel(name, 1.0, 0.0)
        for drift in ('none', 'constant', 'linear'):
            ok = {'none': 0, 'constant': 1, 'linear': 2}[drift] >= {'none': 0, 'constant': 1, 'linear': 2}[e['min_drift']]
            if e['min_drift'] == 'none' and drift == 'none': ok = True
            try: m.set_drift(drift); accepted = True
            except (ValueError, RuntimeError): accepted = False
            if name in ('linear', 'multiquadric') and drift == 'none': assert not accepted
            elif ok: assert accepted, (name, drift)


def test_values_and_ranges():
    assert k.values('spherical', [0, 50, 100, 150], 100).tolist() == [1.0, 0.3125, 0.0, 0.0]
    assert abs(k.practical_range('exponential', 100) - 100) < 0.2
    assert abs(k.practical_range('gen_cauchy', 100, level=0.04) - 100) < 0.2
    with pytest.raises(ValueError): k.practical_range('linear', 1)
    with pytest.raises(ValueError): k.values('nope', [1], 1)


def test_compare_reproduces_review_figures():
    c = k.compare('gen_cauchy', 1.0, 'spherical', 1.04, 1.0)
    assert abs(c['max_abs_diff'] - 0.0542) < 5e-4 and abs(c['abs_diff_at_r_max'] - 0.0378) < 5e-4
    assert k.compare('gaussian', 2.0, 'gaussian', 2.0, 5.0)['max_abs_diff'] == 0.0
