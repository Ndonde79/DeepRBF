"""4.0.5: synthetic truth benchmark."""
import numpy as np, pandas as pd, pytest
from deeprbf import truth
from deeprbf.workflow.anisotropy import Frame


@pytest.fixture(scope='module')
def setup():
    ax = [np.arange(0, 201, 5.0), np.arange(0, 101, 5.0), np.arange(0, 101, 5.0)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1); inside = np.abs(G[..., 2] - 50) <= 15     # flat 30 m slab
    fr = Frame(0, 90, 0, (80, 80, 10), (100, 50, 50))
    T = truth.build(ax, inside, fr, [(0.7, (60, 60, 8)), (0.3, (150, 150, 20))], target_mean=2.0, target_cv=0.9, seed=4)
    holes = [(f'V{i}', x, y) for i, (x, y) in enumerate((x, y) for x in range(10, 200, 30) for y in range(10, 100, 30))]
    col = pd.DataFrame([(h, x, y, 100.0) for h, x, y in holes], columns=['BHID', 'XCOLLAR', 'YCOLLAR', 'ZCOLLAR'])
    sur = pd.DataFrame([(h, 0.0, 90.0, 0.0) for h, _, _ in holes], columns=['BHID', 'AT', 'DIP', 'BRG'])
    itv = pd.DataFrame([(h, a, a + 1.0) for h, _, _ in holes for a in np.arange(0, 100, 1.0)], columns=['BHID', 'FROM', 'TO'])
    return T, fr, col, sur, itv


def test_build_hits_targets_and_round_trips(setup, tmp_path):
    T = setup[0]; i = T.info['inside']; assert abs(i['mean'] - 2.0) < 1e-6 and abs(i['cv'] - 0.9) < 1e-3
    assert T.values[~T.inside].max() <= 0.06 and 'SYNTHETIC' in T.info['note']
    T.save(tmp_path / 't.npz'); T2 = truth.Truth.load(tmp_path / 't.npz'); assert np.allclose(T2.values, T.values, rtol=1e-6)


def test_drill_is_domain_aware_and_unbiased(setup):
    T, fr, col, sur, itv = setup
    S = truth.drill(T, col, sur, itv, noise_logsd=0.0)
    ins = np.abs(S.Z - 50) < 12; out = np.abs(S.Z - 50) > 18            # the 5 m grid puts the boundary within half a cell
    assert S.value[out].max() <= 0.06 + 1e-9                     # no dilution from inside into outside samples
    ref = T.at(S[['X', 'Y', 'Z']].to_numpy()[ins])
    assert abs(S.value[ins].mean() / ref.mean() - 1) < 0.02
    N = truth.drill(T, col, sur, itv, noise_logsd=0.4, seed=7); assert abs(N.value[ins].mean() / S.value[ins].mean() - 1) < 0.08


def test_scores_and_baselines(setup):
    T, fr, col, sur, itv = setup; S = truth.drill(T, col, sur, itv, noise_logsd=0.2)
    idx, P = T.nodes(); perfect = truth.score(T, T.values.reshape(-1)[idx], samples_xyz=S[['X', 'Y', 'Z']], far_distance=10)
    assert perfect['all_blocks']['MAE'] == 0 and perfect['all_blocks']['corr'] == 1.0
    with pytest.raises(ValueError): truth.score(T, np.zeros(3))
    b = truth.baselines(T, S[np.abs(S.Z - 50) < 15], fr, far_distance=10, qrf=False)
    assert b['global_mean']['all_blocks']['corr'] == 0.0 and b['idw_frame']['all_blocks']['corr'] > 0.2
