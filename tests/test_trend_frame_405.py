"""4.0.5: trend-line unfolding, smooth limits and no-data intervals in the shell workflow (synthetic arch)."""
import os, numpy as np, pandas as pd, pytest
from deeprbf.workflow import shell, mesh as ms
from deeprbf.workflow.trend_frame import TrendFrame


def zc(x): return 200 - 0.004 * (np.asarray(x, float) - 500) ** 2


@pytest.fixture(scope='module')
def arch(tmp_path_factory):
    d = tmp_path_factory.mktemp('arch'); rng = np.random.default_rng(0); col, sur, asy = [], [], []; k = 0
    for x in np.arange(300, 701, 40):
        for y in (50, 150, 250):
            k += 1; h = f'H{k}'; col.append((h, x, y, 260.0)); sur.append((h, 0.0, 90.0, 0.0))
            for f in np.arange(0, 260 - (zc(x) - 30), 2.0):
                ore = abs(260 - f - 1 - zc(x)) < 15
                asy.append((h, f, f + 2, float(rng.uniform(0.6, 1.5) if ore else rng.uniform(0, 0.1))))
    pd.DataFrame(col, columns=['hole', 'x', 'y', 'z']).to_csv(d / 'collar.csv', index=False)
    pd.DataFrame(sur, columns=['hole', 'depth', 'dip', 'azimuth']).to_csv(d / 'survey.csv', index=False)
    pd.DataFrame(asy, columns=['hole', 'from', 'to', 'cu']).to_csv(d / 'assay.csv', index=False)
    pd.DataFrame([(x, y, 262.0) for x in range(250, 760, 50) for y in range(0, 310, 50)], columns=['x', 'y', 'z']).to_csv(d / 'topo.csv', index=False)
    pd.DataFrame([('H1', 0, 300)], columns=['hole', 'from', 'to']).to_csv(d / 'nodata.csv', index=False)
    return d


def cfg(mode):
    c = dict(name=mode, drillholes=dict(collar='collar.csv', survey='survey.csv', intervals='assay.csv', value='cu',
             columns=dict(hole='hole', x='x', y='y', z='z', depth='depth', dip='dip', azimuth='azimuth', from_='from', to='to'),
             composite_length=4.0), cutoff=0.3, interpolant=dict(kernel='spherical', sill=1.0, nugget=0.1, drift='none'),
             surface=dict(iso=0.5, spacing=15.0, padding=40.0, topography='topo.csv'), output_dir='out')
    if mode == 'plane': c['trend'] = dict(dip=0, dip_azimuth=90, pitch=0, ranges=[300, 300, 40])
    else: c['trend'] = dict(ranges=[300, 300, 40], line=dict(plane='xz', points=[[x, float(zc(x))] for x in np.arange(300, 701, 25.0)], smooth=20))
    return c


def test_frame_unfolds_arch():
    xs = np.arange(300, 701, 25.0); F = TrendFrame([[x, float(zc(x))] for x in xs], [100, 100, 10], 'xz', smooth=0)
    on = np.c_[xs, np.full(len(xs), 5.0), zc(xs)]; u = F.rotate(on)
    assert np.abs(u[:, 2]).max() < 1.0 and np.all(np.diff(u[:, 0]) > 0) and np.allclose(u[:, 1], 5.0)
    above = F.rotate(on + [0, 0, 10.0])[:, 2]; assert np.all(above > 0)          # across axis points up
    with pytest.raises(ValueError): TrendFrame([[0, 0]], [1, 1, 1])
    with pytest.raises(ValueError): TrendFrame([[0, 0], [1, 1]], [1, 0, 1])


def test_trend_line_follows_arch_and_plane_does_not(arch):
    rp = shell.run(cfg('plane'), str(arch)); rl = shell.run(cfg('line'), str(arch))
    true_vol = 30.0 * (rl['wireframe']['grid']['hi'][0] - rl['wireframe']['grid']['lo'][0]) * 300.0
    assert rl['wireframe']['bodies_kept'] == 1 and rl['honouring']['f1'] > 0.95 and rl['honouring']['f1'] >= rp['honouring']['f1']
    assert abs(rl['wireframe']['volume_m3'] / true_vol - 1) < 0.25
    assert rp['wireframe']['volume_m3'] > 1.4 * rl['wireframe']['volume_m3']
    assert rl['model']['frame']['type'] == 'trend_line'


def test_soft_limits_and_no_data(arch):
    c = cfg('line'); c['name'] = 'soft'
    c['surface'].update(topography_ramp=10.0, distance_limit=dict(lengths=[120, 120, 30], ramp=10.0), write_unlimited=True)
    c['drillholes']['no_data'] = dict(intervals='nodata.csv')
    r = shell.run(c, str(arch))
    assert r['drillholes']['no_data_assay_intervals'] > 0 and r['limits']['topography'].startswith('soft')
    assert r['unlimited']['volume_m3'] >= r['wireframe']['volume_m3'] > 0
    assert all(os.path.exists(f) for f in r['unlimited']['files'])


def test_soft_cap_is_smooth():
    f = np.ones((3, 3, 5)); ex = np.broadcast_to(np.array([-10, 0, 5, 10, 20.0]), f.shape)
    g = ms.soft_cap(f, ex, 0.5, 10.0)
    assert g[0, 0].tolist() == [1.0, 0.5, 0.0, -0.5, -1.5]
    with pytest.raises(ValueError): ms.soft_cap(f, ex, 0.5, 0.0)
