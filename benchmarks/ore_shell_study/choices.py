# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Tables 6 and 7 and the nugget runs of Section 4.1: one choice changed at a time, on a 10 x 10 x 1 m grid.

    python choices.py West|East [tag ...]        (all cases without tags; about 25 minutes a seam)"""
import copy, json, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True)
import pandas as pd
from deeprbf.workflow import shell
S = sys.argv[1]; only = sys.argv[2:]; B = str(HERE / 'settings') + '/'; O = str(RES) + '/choices_'; out = open(O + S + ('_part' if only else '') + '.jsonl', 'w')
c0 = json.load(open(f'{B}{S.lower()}_surface.json')); d = c0['drillholes']
for k in ('collar', 'survey'): d[k] = B + d[k]
c0['surface']['topography'] = B + c0['surface']['topography']; c0['surface']['spacing'] = [10, 10, 1]; c0['geometry'] = dict(enabled=False)
q = pd.read_csv(HERE / 'data' / 'bootu_composites_1m.csv'); H = set(pd.read_csv(d['collar'])['HoleID'].astype(str)); q = q[q.hole.astype(str).isin(H)]
t = pd.DataFrame(dict(HoleID=q.hole, From=q.depth - .5, To=q.depth + .5, MN=q.mn0)); t.to_csv(O + S + '_all.csv', index=False)
t[q.assayed.to_numpy()].to_csv(O + S + '_assayed.csv', index=False)
def go(tag, f=lambda c: None):
    if only and tag not in only: return
    c = copy.deepcopy(c0); c['drillholes'].update(value='MN', intervals=O + S + '_all.csv'); c['cutoff'] = 15.; c['output_dir'] = O + 'out/' + S + '_' + tag; f(c); t1 = time.time()
    try:
        r = shell.run(c, B); w = r['withheld_holes']; e = dict(seam=S, tag=tag, n=r['drillholes']['composites'], ore=r['drillholes']['share_at_or_above_cutoff'], iso=r['wireframe']['iso'], volume=r['wireframe']['volume_m3'], bodies=r['wireframe']['bodies_kept'], f1=w['f1'], auc=w.get('auc'), brier=w.get('brier'), base=w['baseline_f1_all_ore'], in_sample=r['honouring']['f1'], seconds=round(time.time() - t1))
    except Exception: e = dict(seam=S, tag=tag, error=traceback.format_exc()[-600:])
    out.write(json.dumps(e) + '\n'); out.flush(); print(e, flush=True)
go('base')
go('cut10', lambda c: c.update(cutoff=10.)); go('cut18', lambda c: c.update(cutoff=18.))
def ext(x): return lambda c: c['surface']['distance_limit'].update(lengths=[x, x, 25])
go('ext50', ext(50)); go('ext15', ext(15))
go('assayed_only', lambda c: c['drillholes'].update(intervals=O + S + '_assayed.csv'))
go('threshold_half', lambda c: c['surface'].update(iso=.5))
def sd(n): return lambda c: (c.update(method='signed_distance'), c['surface'].update(iso=0.), c['interpolant'].update(n))
def co(n): return lambda c: (c.update(method='contacts', contacts=dict(delta=2., max_half=10., k=8)), c['surface'].update(iso=0.), c['interpolant'].update(n))
LOW = dict(sill=12., nugget=.309)                                                                        # 2.6% of the sill
go('signed_distance', sd(LOW)); go('contacts', co(LOW)); go('signed_distance_nugget75', sd({})); go('contacts_nugget75', co({}))
for x in (.5, .3, .1): go(f'nugget_{int(100 * x)}', lambda c, x=x: c['interpolant'].update(nugget=x))
