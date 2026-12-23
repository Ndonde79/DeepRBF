"""4.2.0: 3D kriging (nested, rotated structures; rotated search) against frozen results of the GSLIB kt3d Fortran code.
The reference is written by benchmarks/kt3d_check/run_kt3d_check.py --freeze."""
import json, os, numpy as np, pytest
import deeprbf_recovered as n

R = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'kt3d_reference.json')))


@pytest.mark.parametrize('c', R['cases'], ids=lambda c: c['name'] + ' ' + c['kriging'])
def test_kriging_matches_kt3d(c):
    V = n.GSLIBVariogram(c['nugget'], [n.GSLIBStructure(*s) for s in c['structures']])
    r = n.kriging_gslib(R['X'], R['v'], R['Q'], V, n.SearchEllipsoid(*c['search']), max_data=R['max_data'], min_data=1, kriging_type=c['kriging'], mean=R['mean'])
    ok = np.asarray(r['n_samples']) > 1; assert ok.sum() >= 10
    assert np.allclose(np.asarray(r['estimate'])[ok], np.asarray(c['estimate'])[ok], atol=1e-7) and np.allclose(np.asarray(r['variance'])[ok], np.asarray(c['variance'])[ok], atol=1e-7)
