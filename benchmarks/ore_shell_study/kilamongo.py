# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Table 12. Kilamongo South: three constraint methods as published, then the nugget, all scored on withheld holes (5 folds)."""
import json, copy, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True)
from deeprbf.workflow import shell
B = str(HERE.parents[1] / 'examples' / 'kilamongo') + '/'; O = str(RES) + '/kilamongo_'; out = open(RES / 'kilamongo.jsonl', 'w')
def go(tag, cfg):
    t = time.time(); cfg = copy.deepcopy(cfg); cfg['validation'] = dict(folds=5, seed=0, reference=cfg['validation'].get('reference')); cfg['output_dir'] = O + tag; cfg['geometry'] = dict(enabled=False)
    r = shell.run(cfg, B); w = r['withheld_holes']; d = dict(tag=tag, n=r['drillholes']['composites'], ore=r['drillholes']['share_at_or_above_cutoff'], iso=r['wireframe']['iso'], volume=r['wireframe']['volume_m3'], bodies=r['wireframe']['bodies_kept'], honour_f1=r['honouring']['f1'], f1=w['f1'], auc=w['auc'], brier=w.get('brier'), brier0=w.get('brier_constant_share'), base=w['baseline_f1_all_ore'], ref={k: r['reference'][k] for k in ('volume_m3', 'shared_share_of_reference', 'shared_share_of_deeprbf')}, version=r['engine']['native_version'], seconds=round(time.time()-t))
    out.write(json.dumps(d) + '\n'); out.flush(); print(d, flush=True)
C = {m: json.load(open(B + f'kilamongo_{m}.json')) for m in ('indicator', 'signed_distance', 'contacts')}
for m, c in C.items(): c['surface']['spacing'] = 4.0; go('as_published_' + m, c)
for nug in (.026, .5, .75, .9):
    c = copy.deepcopy(C['indicator']); c['interpolant'].update(sill=1.0, nugget=nug, drift='constant'); c['surface']['iso'] = 'withheld_share'; go(f'share_nugget_{int(1000*nug)}', c)
