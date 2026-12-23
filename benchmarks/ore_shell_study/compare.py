# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Compares your own run (run/) with the stored numbers behind the paper (results/) and prints one line per file.

    python compare.py        volumes within 0.5%, scores within 0.005; anything outside is listed

Also written to run/comparison.txt."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; A, B = HERE / 'results', HERE / 'run'; KEY = ['seam', 'tag', 'test', 'setting', 'fraction', 'draw', 'method', 'frame', 'seed', 'model', 'ore_in_hole']
REL = {'volume': .005}; SCORE = ('f1', 'F1', 'auc', 'AUC', 'brier', 'Brier', 'dice', 'f1_folds', 'f1_left_out', 'honour_f1', 'iso', 'base', 'in_sample', 'precision', 'recall', 'share', 'f1_same_field', 'f1_nested', 'threshold', 'inside_share'); COUNT = ('n', 'holes', 'missed')
lines = []


def say(t): lines.append(t); print(t)


def load(p): return pd.read_csv(p) if p.suffix == '.csv' else pd.DataFrame([json.loads(l) for l in open(p) if l.startswith('{')])


def lenses(p):
    o, c = [], ''
    for l in open(p):
        if l.startswith('spacing'): c = l.split(':')[0]
        elif ' F1 ' in l: k, v = l.split(' F1 '); o.append(dict(model=c + ' | ' + k.strip(), F1=float(v.split()[0])))
    return pd.DataFrame(o)


if __name__ == '__main__':
    bad = missing = 0
    for p in sorted(A.glob('*')):
        if p.is_dir() or p.name.startswith(('base_', 'thin_intercepts_10m', 'grade_inside')): continue
        q = B / p.name
        if not q.exists(): say(f'{p.name:32s} NOT RUN'); missing += 1; continue
        a, b = (lenses(p), lenses(q)) if p.suffix == '.txt' else (load(p), load(q)); k = [c for c in KEY if c in a and c in b]; a, b = (t.assign(**{c: t[c].astype(str) for c in k}).drop_duplicates(k, keep='last') for t in (a, b)); m = a.merge(b, on=k, how='left', suffixes=('', '_run'), indicator=True)
        out = [f'   no result for {tuple(r)}' for r in m[m._merge == 'left_only'][k].itertuples(index=False)]; worst = 0.; n = 0
        for c in a.columns:
            if c in k or c + '_run' not in m or not (c in REL or c in SCORE or c in COUNT): continue
            x, y = pd.to_numeric(m[c], errors='coerce').to_numpy(float), pd.to_numeric(m[c + '_run'], errors='coerce').to_numpy(float); ok = np.isfinite(x) & np.isfinite(y); d = np.abs(x - y); n += int(ok.sum())
            lim = REL[c] * np.abs(x) if c in REL else np.full(len(x), .5 if c in COUNT else .005)
            if c in SCORE and ok.any(): worst = max(worst, float(d[ok].max()))
            for i in np.flatnonzero(ok & (d > lim)): out.append(f'   {c} {tuple(m[k].iloc[i])}: paper {x[i]:g}, run {y[i]:g}')
        if 'max_diff_DeepRBF_GSTools' in b: say(f"   GSTools: largest difference in your run {b.max_diff_DeepRBF_GSTools.max():.1e}")
        say(f"{p.name:32s} {'SAME' if not out else str(len(out)) + ' DIFFERENCES'}   {n} numbers, largest score difference {worst:.1e}"); [say(t) for t in out[:20]]; bad += len(out)
    say(f'RESULT: {bad} differences, {missing} files not run'); (B / 'comparison.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8'); sys.exit(1 if bad or missing else 0)
