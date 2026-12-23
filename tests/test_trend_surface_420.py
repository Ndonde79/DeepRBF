"""4.2.0: trend-surface frame, withheld-share threshold, per-axis spacing and value naming in the shell workflow, on a
synthetic warped seam (known surface, 6 m thick)."""
import json, os, numpy as np, pandas as pd, pytest
from deeprbf.workflow import shell, mesh as ms
from deeprbf.workflow.anisotropy import Frame, axes
from deeprbf.workflow.trend_surface import SurfaceFrame, hole_centres, local_plane, make_frame


def zs(x, y):                                                              # seam dipping about 17 degrees west, warped along strike
    return 100 + 0.3 * (np.asarray(x) - 300) + 14 * np.sin(np.asarray(y) / 70.0) + 5 * np.cos(np.asarray(x) / 60.0)


@pytest.fixture(scope='module')
def seam(tmp_path_factory):
    pytest.importorskip('skimage'); d = tmp_path_factory.mktemp('seam'); r = np.random.default_rng(1); col, sur, asy = [], [], []; k = 0
    for y in np.arange(0, 451, 50.0):
        for x in np.arange(150, 451, 50.0):
            k += 1; h = f'H{k}'; X, Y = x + r.uniform(-4, 4), y + r.uniform(-4, 4); col.append((h, X, Y, 200.0)); sur.append((h, 0.0, 90.0, 0.0))
            for f in np.arange(20, 160, 1.0): asy.append((h, f, f + 1, 25.0 + r.uniform(-5, 5) if abs(200 - f - .5 - zs(X, Y)) < 3 else r.uniform(0, 5)))
    pd.DataFrame(col, columns=['BHID', 'XCOLLAR', 'YCOLLAR', 'ZCOLLAR']).to_csv(d / 'collar.csv', index=False)
    pd.DataFrame(sur, columns=['BHID', 'AT', 'DIP', 'BRG']).to_csv(d / 'survey.csv', index=False)
    pd.DataFrame(asy, columns=['BHID', 'FROM', 'TO', 'MN']).to_csv(d / 'assay.csv', index=False); return d


def cfg(**trend):
    return dict(name='seam', drillholes=dict(collar='collar.csv', survey='survey.csv', intervals='assay.csv', value='MN'), cutoff=15.0,
                trend=dict(ranges=[150.0, 150.0, 8.0], pitch=0.0, **trend), interpolant=dict(kernel='spherical', sill=1.0, nugget=0.2, drift='constant'),
                surface=dict(iso='withheld_share', spacing=[10, 10, 1], min_volume=500.0, distance_limit=dict(lengths=[40, 40, 20], ramp=10, data='all')),
                validation=dict(folds=5), geometry=dict(enabled=False), output_dir='out')


def test_flat_points_give_the_flat_frame():
    A = axes(25.0, 260.0, 30.0); r = np.random.default_rng(0); P = np.c_[r.uniform(-200, 200, (60, 2)), np.zeros(60)] @ A + [500, 900, 50]
    o = P.mean(0); Q = o + r.normal(0, 80, (200, 3)); R = [100, 60, 10]
    F, S = Frame(25.0, 260.0, 30.0, R, o), SurfaceFrame(P, R, 25.0, 260.0, 30.0, origin=o)
    assert np.allclose(F(Q), S(Q), atol=1e-9)
    dip, az = local_plane(P); assert dip == pytest.approx(25.0, abs=1e-6) and az == pytest.approx(260.0, abs=1e-6)


def test_pitch_only_turns_the_in_plane_axes():
    r = np.random.default_rng(3); xy = r.uniform(0, 500, (80, 2)); P = np.c_[xy, zs(*xy.T)]; Q = P[:30] + r.normal(0, 5, (30, 3))
    a, b = (SurfaceFrame(P, [1, 1, 1], 17.0, 270.0, p) for p in (0.0, 65.0)); ua, ub = a.rotate(Q), b.rotate(Q)
    assert np.allclose(np.abs(ua[:, 2]), np.abs(ub[:, 2]), atol=1e-8) and np.allclose(np.hypot(ua[:, 0], ua[:, 1]), np.hypot(ub[:, 0], ub[:, 1]))


def test_follows_a_warped_surface_and_selects_a_bandwidth():
    r = np.random.default_rng(0); xy = r.uniform([150, 0], [450, 600], (200, 2)); P = np.c_[xy, zs(*xy.T)]
    S = SurfaceFrame(P, [100, 100, 10], bandwidth='auto'); q = r.uniform([180, 40], [420, 560], (300, 2)); T = np.c_[q, zs(*q.T)]
    flat = Frame(S.dip, S.dip_azimuth, 90.0, [1, 1, 1], S.c)
    assert np.sqrt(np.mean(S.rotate(T)[:, 2] ** 2)) < 0.25 * np.std(flat.rotate(T)[:, 2])
    e = S.bandwidth_errors; assert S.bandwidth == min(e, key=e.get) and S.describe()['type'] == 'trend_surface'


def test_bad_input():
    P = np.random.default_rng(0).normal(size=(10, 3)) * 50
    for bad in (dict(points=P[:2]), dict(points=P, dip=10.0), dict(points=P, bandwidth=0.0), dict(points=P, ranges=[1, 0, 1]), dict(points=P, neighbours=2)):
        with pytest.raises(ValueError): SurfaceFrame(**{'ranges': [1, 1, 1], **bad})
    with pytest.raises(ValueError): hole_centres(P, np.zeros(10), np.arange(10))
    with pytest.raises(ValueError): make_frame(dict(ranges=[1, 1, 1], surface={}))
    with pytest.raises(ValueError): make_frame(dict(ranges=[1, 1, 1], surface={}, line=dict(points=[[0, 0], [1, 1]])))


def test_shell_on_a_warped_seam_beats_the_flat_plane(seam):
    c = cfg(surface=dict(bandwidth=30, neighbours=12)); json.dump(c, open(seam / 's.json', 'w')); assert shell.main([str(seam / 's.json')]) == 0
    a = json.load(open(seam / 'out' / 'seam_report.json')); b = shell.run({**cfg(dip=16.7, dip_azimuth=270.0), 'output_dir': 'flat'}, str(seam))
    assert a['withheld_holes']['f1'] > b['withheld_holes']['f1'] + 0.1 and a['withheld_holes']['auc'] > b['withheld_holes']['auc'] and a['withheld_holes']['brier'] < b['withheld_holes']['brier']
    assert a['wireframe']['bodies_kept'] == 1 and a['model']['frame']['type'] == 'trend_surface'
    f = np.load(seam / 'out' / 'seam_field.npy'); g = a['wireframe']['grid']; ax = ms.grid_axes(g['lo'], g['hi'], g['spacing'])
    x, y = np.meshgrid(ax[0], ax[1], indexing='ij'); m = (x > 170) & (x < 430) & (y > 20) & (y < 430); t = (f >= a['wireframe']['iso']).sum(2)[m] * 1.0
    assert abs(t.mean() / 6.0 - 1) < 0.15                                                   # known vertical thickness 6 m
    h = a['honouring']; assert h['value_inside_share'] == h['gold_inside_share'] and a['wireframe']['iso_source'] == 'withheld_share'
    assert set(a['timing']) == {'fit', 'field_evaluation', 'limits_and_small_bodies', 'marching_cubes', 'grid_megabytes'}


def test_frame_is_rebuilt_from_the_training_holes(seam, monkeypatch):
    import deeprbf.workflow.trend_surface as tsf
    seen = []; orig = tsf.hole_centres
    monkeypatch.setattr(tsf, 'hole_centres', lambda x, o, h: (seen.append(set(h)), orig(x, o, h))[1])
    c = cfg(surface={}); c['output_dir'] = 'leak'; shell.run(c, str(seam)); full = max(seen, key=len)
    assert len(seen) == 6 and sorted(len(full - s) for s in seen)[1] >= 14                 # five folds, each without its own holes
    out = [full - s for s in seen if s != full]; assert set().union(*out) == full and sum(map(len, out)) == len(full)


def test_skipping_far_nodes_does_not_change_the_shell(seam):
    c = cfg(surface={}); c['validation'] = dict(folds=0); c['surface']['iso'] = 0.4; c['geometry'] = dict(contact_support=False); c['output_dir'] = 'a'; a = shell.run(c, str(seam))
    c['surface'] = dict(c['surface'], write_unlimited=True); c['output_dir'] = 'b'; b = shell.run(c, str(seam))
    n = a['model']['nodes']; assert n['evaluated'] < n['total'] and b['model']['nodes']['evaluated'] == n['total']
    A, B = (ms.read_wireframe(str(seam / d / 'seam.dtm')) for d in 'ab'); assert A.shape == B.shape and np.allclose(A, B)
    va, vb = ({k: v['volume_m3'] for k, v in r['geometry']['offset_volumes'].items()} for r in (a, b))
    assert all(va[k] == pytest.approx(vb[k], rel=0.01) for k in va) and va['+1 m'] < 1.6 * va['+0 m']


def test_bridging_footprint():
    rot = lambda P: np.asarray(P, float); D = np.array([[0, 0, 0], [70, 0, 0], [0, 70, 0], [70, 70, 0], [270, 35, 0]], float)
    e = ms.footprint_excess(rot, D, [25, 25, 25], 50, 1.0); at = lambda x, y: float(e(np.array([[x, y, 9.0]]))[0])
    assert at(35, 35) < 0 and at(35, 0) < 0                                  # all of the 70 m square is within 50 m of a corner
    assert at(-24, 35) > at(-10, 35) and abs(at(-25, 0)) < 1.6 and at(-40, 0) > 13                    # 25 m past the edge hole
    assert at(170, 35) > 20 and at(5000, 35) > 4000                          # a 200 m gap is not bridged; far outside the raster
    with pytest.raises(ValueError): ms.footprint_excess(rot, D, [25, 25, 25], 10, 1.0)


def test_bridging_joins_the_seam_and_keeps_the_edge(seam):
    c = cfg(surface={}); c['validation'] = dict(folds=0); c['surface'].update(iso=0.4, padding=40.0, distance_limit=dict(lengths=[15, 15, 15], ramp=10, data='all')); c['output_dir'] = 'nb'; a = shell.run(c, str(seam))
    c['surface']['distance_limit']['bridge'] = 45; c['output_dir'] = 'br'; b = shell.run(c, str(seam))
    assert a['wireframe']['bodies_kept'] > 5 and b['wireframe']['bodies_kept'] == 1
    P = np.concatenate([ms.read_wireframe(str(seam / 'br' / 'seam.dtm')).reshape(-1, 3)]); col = pd.read_csv(seam / 'collar.csv')
    assert P[:, 0].min() > col.XCOLLAR.min() - 19 and P[:, 1].max() < col.YCOLLAR.max() + 19
    c['trend'].pop('surface'); c['trend'].update(dip=16.7, dip_azimuth=270.0)
    with pytest.raises(ValueError): shell.run(c, str(seam))


def test_threshold_rules(seam):
    c = cfg(surface={}); c['validation'] = dict(folds=0)
    with pytest.raises(ValueError): shell.run(c, str(seam))
    c['surface']['iso'] = 'half'
    with pytest.raises(ValueError): shell.run(c, str(seam))
