# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Reruns every script of the study, draws the figures and compares the numbers with the paper.

    python run_all.py             everything; a step already finished is skipped, so an interrupted run can be restarted
    python run_all.py --list      the steps and their state

Output goes to run/, one log per step in run/logs. The two seams run side by side."""
import importlib.util as iu, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; RUN = HERE / 'run'; LOG = RUN / 'logs'; LOG.mkdir(parents=True, exist_ok=True)
has = lambda m: iu.find_spec(m) is not None
both = lambda f: [([f, s], {}, None) for s in ('West', 'East')]


def programs():
    """Table 10: the same calls as the paper. Programs that are not installed are left out and reported by compare.py."""
    J = []; w = [m for m, k in (('LoopStructural', 'LoopStructural'), ('GemPy', 'gempy')) if has(k)]; g = ',GSTools' if has('gstools') else ''
    for s in ('1', '0', '2'):
        for m in ('West', 'East'):
            J.append((['other_programs.py', m, s, 'DeepRBF' + (g if s == '1' else '') + ',DeepRBF_contacts'], {}, 'a'))
            if w: J += [(['other_programs.py', m, s, ','.join(w)], dict(FRAME='world', LOOP_N='20000'), 'a'), (['other_programs.py', m, s, ','.join(w)], dict(FRAME='curved', LOOP_N='20000', GP_ONE='1'), 'a')]
    if has('LoopStructural'): J += [(['other_programs.py', m, '1', 'LoopStructural'], dict(FRAME='world', LOOP_N='80000', LABEL='_80k'), 'a') for m in ('West', 'East')]
    return J


STEPS = [('composites', [(['make_composites.py'], {}, None)]), ('choices', both('choices.py')), ('thin_intercepts', [(['thin_intercepts.py'], {}, None)]), ('fewer_holes', both('fewer_holes.py')), ('nested_threshold', [(['nested_threshold.py'], {}, 'nested_threshold.jsonl')]),
         ('nugget_test', [(['nugget_test.py'], {}, None)]), ('other_interpolators', [(['other_interpolators.py'], {}, 'other_interpolators.jsonl')]), ('other_programs', programs()), ('synthetic_lenses', [(['synthetic_lenses.py', '33.4,50', '0.7,1.2', '5'], {}, 'synthetic_lenses.txt')]), ('kilamongo', [(['kilamongo.py'], {}, None)]), ('grade_inside_shell', [(['grade_inside_shell.py'], {}, None)])]


def start(a, env, log): return subprocess.Popen([sys.executable, '-W', 'ignore', str(HERE / a[0]), *a[1:]], cwd=HERE, env={**os.environ, 'PYTHONIOENCODING': 'utf-8', **env}, stdout=open(log, 'w', encoding='utf-8'), stderr=subprocess.STDOUT)


if __name__ == '__main__':
    import deeprbf; print('DeepRBF', deeprbf.__version__, '| Python', sys.version.split()[0], '|', ', '.join(f"{m} {'yes' if has(m) else 'NOT INSTALLED'}" for m in ('gstools', 'gempy', 'LoopStructural')), flush=True)
    if deeprbf.__version__ != '4.2.0': print('WARNING: the paper used DeepRBF 4.2.0')
    failed = []; t0 = time.time()
    for name, jobs in STEPS:
        mark = RUN / f'.{name}.done'
        if '--list' in sys.argv: print(f"{name:22s} {'done' if mark.exists() else 'to run'}"); continue
        if mark.exists(): print(f'{name:22s} already done', flush=True); continue
        t = time.time(); ok = True
        if len(jobs) == 2 and jobs[0][2] is None:
            P = [start(a, e, LOG / f'{name}_{i}.log') for i, (a, e, _) in enumerate(jobs)]; ok = all([p.wait() == 0 for p in P])
        else:
            text = []
            for i, (a, e, _) in enumerate(jobs): log = LOG / f'{name}_{i}.log'; ok &= start(a, e, log).wait() == 0; text.append(log.read_text(encoding='utf-8', errors='replace'))
            out = jobs[0][2] and ('other_programs.jsonl' if name == 'other_programs' else jobs[0][2])
            if out: (RUN / out).write_text('\n'.join(l for l in '\n'.join(text).splitlines() if out.endswith('.txt') or l.startswith('{')) + '\n', encoding='utf-8')
        print(f"{name:22s} {'finished' if ok else 'FAILED, see run/logs'}   {(time.time() - t) / 60:.1f} min", flush=True); mark.write_text('') if ok else failed.append(name)
    if '--list' in sys.argv: sys.exit(0)
    for f in ('figures.py', 'compare.py'): subprocess.run([sys.executable, str(HERE / f)], cwd=HERE)
    print(f"Total {(time.time() - t0) / 60:.0f} min.", 'Failed: ' + ', '.join(failed) if failed else 'All steps finished.', 'Look at run/figures and run/comparison.txt.')
