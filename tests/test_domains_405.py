"""4.0.5: multi-domain categorical model from one factorisation; consistent wireframes and block model."""
import numpy as np, pandas as pd, pytest
import deeprbf_recovered as native
from deeprbf.workflow import domains as dm

M = native.NativeExactRBFImplicitModel


def test_multi_rhs_matches_separate_fits():
    rng = np.random.default_rng(0); P = rng.uniform(-1, 1, (300, 3)); Y = rng.uniform(0, 1, (300, 3)); Q = rng.uniform(-1, 1, (200, 3))
    for kern, drift, reg in (('spherical', 'none', 0.1), ('linear', 'linear', 0.0), ('cubic', 'linear', 1e-6)):
        F = np.asarray(M.fit_predict_multi(kern, 2.0, reg, drift, P.tolist(), Y.ravel().tolist(), 3, Q.tolist())).reshape(200, 3)
        for k in range(3):
            m = M(kern, 2.0, reg); m.set_drift(drift); m.fit(P.tolist(), Y[:, k].tolist())
            assert np.allclose(F[:, k], m.predict(Q.tolist()), atol=1e-7 * max(1, np.abs(F).max())), kern
    with pytest.raises((ValueError, RuntimeError)): M.fit_predict_multi('spherical', 1.0, 0.1, 'none', P.tolist(), [0.0] * 5, 3, Q.tolist())


@pytest.fixture(scope='module')
def layered(tmp_path_factory):
    d = tmp_path_factory.mktemp('dom'); col, sur, itv = [], [], []; k = 0
    def c1(x, y): return 80 + 8 * np.sin(x / 40)              # OX / TR contact (elevation)
    def c2(x, y): return 50 + 10 * np.cos(y / 50)             # TR / FR contact
    for x in range(0, 201, 25):
        for y in range(0, 201, 25):
            k += 1; h = f'D{k}'; col.append((h, x, y, 100.0)); sur.append((h, 0.0, 90.0, 0.0))
            for a in np.arange(0, 90, 2.0):
                z = 100 - a - 1; code = 'OX' if z > c1(x, y) else ('TR' if z > c2(x, y) else 'FR'); itv.append((h, a, a + 2, code))
    pd.DataFrame(col, columns=['hole', 'x', 'y', 'z']).to_csv(d / 'collar.csv', index=False)
    pd.DataFrame(sur, columns=['hole', 'depth', 'dip', 'azimuth']).to_csv(d / 'survey.csv', index=False)
    pd.DataFrame(itv, columns=['hole', 'from', 'to', 'weath']).to_csv(d / 'logs.csv', index=False)
    cfg = dict(name='weath', domain='weath', drillholes=dict(collar='collar.csv', survey='survey.csv', intervals='logs.csv',
               columns=dict(hole='hole', x='x', y='y', z='z', depth='depth', dip='dip', azimuth='azimuth', from_='from', to='to'), composite_length=4.0),
               trend=dict(dip=0, dip_azimuth=90, pitch=0, ranges=[120, 120, 15]), interpolant=dict(kernel='spherical', sill=1.0, nugget=0.05),
               surface=dict(bounds=[[0, 0, 12], [200, 200, 98]], spacing=5.0), blocks=dict(size=[10, 10, 5]), output_dir='out')
    return d, cfg, dm.run(cfg, str(d))


def test_partition_is_consistent(layered):
    from deeprbf.workflow import mesh as ms
    d, cfg, r = layered; ax = ms.grid_axes(np.array([0, 0, 12.0]), np.array([200, 200, 98.0]), 5.0)
    box = float(np.prod([a[-1] - a[0] for a in ax]))
    assert r['model']['backend'] == 'dense_one_factorisation_multi_rhs' and set(r['model']['domains']) == {'OX', 'TR', 'FR'}
    rng = np.random.default_rng(2); P = rng.uniform([6, 6, 18], [194, 194, 91], (1500, 3))             # interior points
    cnt = sum(ms.inside(ms.read_wireframe(w['files'][2]), P).astype(int) for w in r['wireframes'].values())
    assert (cnt == 1).mean() > 0.995                                                                   # no gaps, no overlaps
    assert abs(sum(w['volume_m3'] for w in r['wireframes'].values()) / box - 1) < 0.005
    assert r['honouring']['composites_in_logged_domain'] > 0.97
    bm = pd.read_csv(d / 'out' / 'weath_blocks.csv'); fr = bm[[c for c in bm.columns if c.startswith('frac_')]].sum(axis=1)
    assert np.allclose(fr, 1.0) and abs(sum(r['blocks']['volume_m3_by_domain'].values()) / box - 1) < 0.005
    for dn in ('OX', 'TR', 'FR'):                                        # blocks agree with the wireframes
        assert abs(r['blocks']['volume_m3_by_domain'][dn] / r['wireframes'][dn]['volume_m3'] - 1) < 0.01


def test_boundary_fields():
    F = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]]); G = dm.boundary_fields(F)
    assert np.allclose(G, [[-0.3, 0.2, -0.2], [0.3, -0.5, -0.3]]) and ((G >= 0).sum(1) == 1).all()
