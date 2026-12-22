"""4.0.5: geometry checks with every shell: true widths along the contact normal, boundary-offset volumes, contact support."""
import numpy as np, pandas as pd, pytest
from deeprbf.workflow import shell
from deeprbf import geometry as gm


@pytest.fixture(scope='module')
def lode(tmp_path_factory):
    """Planar lode, true thickness 10 m, dipping 45 degrees west; vertical holes."""
    d = tmp_path_factory.mktemp('lode'); rng = np.random.default_rng(1); col, sur, asy = [], [], []; k = 0
    for x in np.arange(0, 201, 25):
        for y in np.arange(0, 201, 40):
            k += 1; h = f'L{k}'; col.append((h, x, y, 150.0)); sur.append((h, 0.0, 90.0, 0.0))
            for f in np.arange(0, 220, 1.0):
                ore = abs((x - (150 - f - 0.5) - 50) / np.sqrt(2)) < 5
                asy.append((h, f, f + 1, float(rng.uniform(1, 2) if ore else rng.uniform(0, 0.1))))
    pd.DataFrame(col, columns=['hole', 'x', 'y', 'z']).to_csv(d / 'collar.csv', index=False)
    pd.DataFrame(sur, columns=['hole', 'depth', 'dip', 'azimuth']).to_csv(d / 'survey.csv', index=False)
    pd.DataFrame(asy, columns=['hole', 'from', 'to', 'au']).to_csv(d / 'assay.csv', index=False)
    c = dict(hole='hole', x='x', y='y', z='z', depth='depth', dip='dip', azimuth='azimuth', from_='from', to='to')
    cfg = dict(name='lode', drillholes=dict(collar='collar.csv', survey='survey.csv', intervals='assay.csv', value='au', columns=c, composite_length=2.0),
               cutoff=0.5, trend=dict(dip=45, dip_azimuth=270, pitch=0, ranges=[150, 150, 15]),
               interpolant=dict(kernel='spherical', sill=1.0, nugget=0.05, drift='none'), surface=dict(iso=0.5, spacing=4.0, padding=10.0),
               output_dir='out', geometry=dict(width_axis=[1, 0, 0]))
    return d, cfg, shell.run(cfg, str(d))


def test_true_and_axis_widths(lode):
    d, _, r = lode; w = r['geometry']['widths']
    assert w['intercepts'] == 54 and abs(w['true_width_p10_p50_p90'][1] - 10.0) < 0.6
    t = pd.read_csv(d / 'out' / 'lode_intercepts.csv')
    assert abs(t.axis_width.median() - 10 * np.sqrt(2)) < 1.0 and abs(t.cos_hole_normal.median() - np.sqrt(0.5)) < 0.03


def test_offset_volumes_symmetric(lode):
    ov = lode[2]['geometry']['offset_volumes']
    for k in ('-1 m', '+1 m'): assert 0.07 < abs(ov[k]['change']) < 0.14
    assert ov['-1 m']['change'] < 0 < ov['+1 m']['change'] and ov['+2 m']['change'] > ov['+1 m']['change']


def test_contact_support_separates_continuous_and_patchy(lode):
    d, cfg, r = lode; assert r['geometry']['contact_support']['unsupported_share'] == 0.0
    comp, _ = shell.prepare(cfg, str(d)); X = comp[['X', 'Y', 'Z']].to_numpy(); ore = comp.value.to_numpy() >= 0.5; H = comp.hole.to_numpy()
    fr = shell.IndicatorModel(cfg, X.mean(0)).frame; hs = np.unique(H)
    patchy = ore & np.isin(H, np.random.default_rng(0).choice(hs, len(hs) // 4, replace=False))
    assert gm.contact_support_for_shell(X, patchy, H, fr)['unsupported_share'] > 0.3


def test_geometry_can_be_disabled(lode):
    d, cfg, _ = lode; c = dict(cfg, name='off', geometry=dict(enabled=False)); assert 'geometry' not in shell.run(c, str(d))
