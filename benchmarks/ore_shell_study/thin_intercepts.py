# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Tables 4 and 5: the base shell of each seam (5 x 5 x 1 m grid) and the ore holes it misses, by thickness of ore in the hole.
Runs settings/west_surface.json and settings/east_surface.json, then counts. Case folders written by choices.py are counted too.

    python thin_intercepts.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from deeprbf.workflow import shell
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; D = pd.read_csv(HERE / 'data' / 'bootu_composites_1m.csv')


def count(folder, seam):
    r = json.load(open(next(folder.glob('*_report.json')))); F = np.load(next(folder.glob('*_field.npy'))); g = r['wireframe']['grid']; h = np.broadcast_to(g['spacing'], 3)
    f = RegularGridInterpolator([g['lo'][i] + h[i] * np.arange(F.shape[i]) for i in range(3)], F, bounds_error=False, fill_value=-1e3)
    H = set(pd.read_csv(HERE / 'settings' / f'{seam.lower()}_north_collar.csv').HoleID); e = D[(D.seam == seam) & D.hole.isin(H) & (D.o == 1)].copy()
    e['inside'] = f(e[['X', 'Y', 'Z']].to_numpy()) >= r['wireframe']['iso']; return e.groupby('hole').inside.agg(['size', 'sum']), r


def table(q):
    b = pd.cut(q['size'], [0, 3, 6, 1000], labels=['1 to 3 m', '4 to 6 m', '7 m or more']); g = q.groupby(b, observed=False)
    return pd.DataFrame(dict(holes=g.size(), missed=g['sum'].apply(lambda s: int((s == 0).sum())), inside_share=(g['sum'].sum() / g['size'].sum()).round(3)))


if __name__ == '__main__':
    Q = []; RES.mkdir(exist_ok=True); out = {}
    for s in ('West', 'East'):
        c = json.load(open(HERE / 'settings' / f'{s.lower()}_surface.json')); c['output_dir'] = str(RES / f'base_{s.lower()}'); shell.run(c, str(HERE / 'settings')); q, r = count(RES / f'base_{s.lower()}', s); Q.append(q); w = r['withheld_holes']
        print(s, 'volume', r['wireframe']['volume_m3'], 'bodies', r['wireframe']['bodies_kept'], 'F1', w['f1'], 'AUC', w['auc'], 'Brier', w['brier'], 'missed', int((q['sum'] == 0).sum()), 'of', len(q), 'offsets', r.get('geometry', {}).get('offset_volumes'), flush=True)
    out['base_5m'] = table(pd.concat(Q)); print(out['base_5m'].to_string())
    for d in sorted({p.name.split('_', 1)[1] for p in (RES / 'choices_out').glob('West_*')} if (RES / 'choices_out').exists() else []):
        if (RES / 'choices_out' / f'East_{d}').exists(): out[d] = table(pd.concat([count(RES / 'choices_out' / f'{s}_{d}', s)[0] for s in ('West', 'East')])); print(d); print(out[d].to_string())
    pd.concat(out, names=['model', 'ore_in_hole']).reset_index().to_csv(RES / 'thin_intercepts.csv', index=False)
