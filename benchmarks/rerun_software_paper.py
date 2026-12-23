# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Reruns the checks of the software paper on this computer, draws its figures and compares the numbers with the paper.

    python rerun_software_paper.py          a finished step is skipped, so an interrupted run can be restarted

Output goes to rerun/; the stored results of the paper (results/) are not changed. The timings of Section 6 are not part of this
run (bench_repeats.py makes them). The kt3d estimates were made with the Fortran program and are stored; DeepRBF is run against them."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; RUN = HERE / 'rerun'; LOG = RUN / 'logs'; RES = HERE / 'results'; V = '4.2.0'; STUDY = HERE / 'ore_shell_study'
STEPS = [('Section 4.1, solvers', 'check_solvers.py', [], f'check_solvers_{V}.jsonl'), ('Section 4.3, kt3d', 'kt3d_check/run_kt3d_check.py', ['--stored'], 'kt3d_check.csv'), ('Section 4.4, drift', 'bench_deeprbf.py', ['B3'], f'bench_results_{V}.jsonl'),
         ('Section 4.5, simulation', 'bench_geostats.py', ['--shape', '100', '100', '20', '--nreal', '4'], f'bench_geostats_{V}.jsonl'), ('Section 5, known deposits', 'known_deposit.py', [], f'known_deposit_{V}.jsonl'), ('Section 5, Bootu Creek grades', 'ore_shell_study/grade_inside_shell.py', [], '../ore_shell_study/run/grade_inside_shell.json')]
NUMBERS = 84; rows = []; read = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.startswith('{')]


def check(what, paper, run, tol, limit=False):
    """limit: the run has to stay below tol; otherwise it has to be within tol of the paper."""
    ok = run <= tol if limit else abs(run - paper) <= tol; rows.append(dict(item=what, paper=paper, run=run, allowed=('at most ' if limit else 'within ') + f'{tol:g}', result='same' if ok else 'DIFFERENT'))


def problem(i):
    """What is missing or wrong in the output of step i ('' if it can be compared). A case that failed in a child process is found here."""
    try:
        f, stored = RUN / STEPS[i][3], [RES / STEPS[0][3], HERE / 'kt3d_check' / 'kt3d_check.csv', None, None, RES / STEPS[4][3], STUDY / 'results' / 'grade_inside_shell.json'][i]
        size = lambda p: len(pd.read_csv(p)) if p.suffix == '.csv' else len(json.load(open(p, encoding='utf-8'))) if p.suffix == '.json' else len(read(p))
        if stored: return '' if size(f) == size(stored) else f'{size(f)} results instead of {size(stored)}'
        R = [r for r in read(f) if (r.get('bench') == 'B3' if i == 2 else r.get('bench') in ('G2', 'G3'))]; bad = [r for r in R if r.get('status')]
        return f"case stopped: {bad[0]['status']} {bad[0].get('stderr', '')[-300:]}" if bad else '' if len(R) == (11 if i == 2 else 5) else f'only {len(R)} results'
    except (OSError, ValueError, KeyError) as e: return f'{type(e).__name__}: {e}'


def compare():
    for a, b in zip(read(RES / f'check_solvers_{V}.jsonl'), read(RUN / f'check_solvers_{V}.jsonl')):
        assert (a['n'], a['kernel'], a['solver']) == (b['n'], b['kernel'], b['solver'])
        if a['solver'] != 'dense': check(f"4.1 {a['kernel']} {a['n']} {a['solver']}, difference from dense", a['max_rel_diff'], b['max_rel_diff'], 1e-13 if a['solver'] == 'sparse' else 5e-6, True)
    a, b = pd.read_csv(HERE / 'kt3d_check' / 'kt3d_check.csv'), pd.read_csv(RUN / 'kt3d_check.csv'); check('4.3 kt3d, cases', len(a), len(b), 0); check('4.3 kt3d, estimates', int(a.compared.sum()), int(b.compared.sum()), 0); check('4.3 kt3d, largest difference', a.max_diff_estimate_in_sd.max(), b.max_diff_estimate_in_sd.max(skipna=False), 5e-9, True)
    A, B = ({(r['kernel'], r['drift']): r for r in read(d / f'bench_results_{V}.jsonl') if r.get('bench') == 'B3'} for d in (RES, RUN))
    for k in A:
        for c in ('far_mean', 'inside_accuracy', 'sd_far_frac_inside'): check(f"4.4 {k[0]}, {k[1]} drift, {c}", A[k][c], B[k][c], .002)
    pick = lambda d, g: next(r for r in reversed(read(d / f'bench_geostats_{V}.jsonl')) if r.get('bench') == g and r['shape'] == [100, 100, 20] and not r['white_noise'] and r.get('multigrid_levels', 3) == 3)
    for g, c in (('G2', 'normal_score_variogram_by_axis'), ('G3', 'indicator_variogram_by_axis')):
        a, b = pick(RES, g), pick(RUN, g)
        for l, x, y in zip(a['lags_nodes'], a[c]['x'], b[c]['x']): check(f"4.5 {'Gaussian' if g == 'G2' else 'Indicator'} variogram at {l} nodes", x, y, .03)
        if g == 'G2': [check(f'4.5 Gaussian percentile {q}', x, y, .05 * max(x, 1)) for q, x, y in zip((10, 50, 90), a['sim_quantiles'], b['sim_quantiles'])]
        else: check('4.5 Indicator proportion', a['sim_proportion'], b['sim_proportion'], .02)
    a, b = (pd.DataFrame(read(d / f'known_deposit_{V}.jsonl')) for d in (RES, RUN))
    for s in (40, 60):
        for c, t in (('volume_ratio', .01), ('dice', .01), ('block_mean', .03), ('true_mean', .02), ('correlation', .02), ('rmse', .02), ('rmse_of_mean', .02), ('metal_ratio', .02)): check(f'5.2 holes {s} m apart, {c}', a[a.spacing == s][c].mean(), b[b.spacing == s][c].mean(skipna=False), t)
    a, b = (json.load(open(p)) for p in (STUDY / 'results' / 'grade_inside_shell.json', STUDY / 'run' / 'grade_inside_shell.json'))
    for x, y in zip(a, b): check(f"5.2 Bootu Creek {x['seam']}, left-out correlation", x['left_out']['correlation'], y['left_out']['correlation'], .01)
    T = pd.DataFrame(rows); bad = T[T.result != 'same']
    for s, g in T.groupby(T['item'].str[:3], sort=False): print(f'Section {s}: {(g.result == "same").sum()} of {len(g)} numbers agree')
    if len(bad): print(bad.to_string(index=False))
    msg = f'RESULT: {len(T)} numbers compared, {len(bad)} differences' + ('' if len(T) == NUMBERS else f' - NOT COMPLETE, {NUMBERS} expected'); print(msg)
    try: T.to_csv(RUN / 'comparison.csv', index=False); (RUN / 'comparison.txt').write_text(T.to_string(index=False, float_format=lambda x: f'{x:.4g}') + '\n' + msg + '\n', encoding='utf-8')
    except OSError as e: print('The comparison files could not be written. Are they open in another program?', e)


if __name__ == '__main__':
    import deeprbf; LOG.mkdir(parents=True, exist_ok=True)
    lock = open(RUN / '.lock', 'a')          # held until this process ends
    try:
        if os.name == 'nt': import msvcrt; msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else: import fcntl; fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print('RESULT: not run. The checks are already running in another window.'); sys.exit(1)
    if deeprbf.__version__ != V: print(f'RESULT: not run. DeepRBF {deeprbf.__version__} was found, but the paper used {V}.'); sys.exit(1)
    print('DeepRBF', deeprbf.__version__, '| Python', sys.version.split()[0], '| NumPy', np.__version__, flush=True)
    env = {**os.environ, 'DEEPRBF_BENCH_OUT': str(RUN), 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'}; failed = []; t0 = time.time()
    for i, (name, script, args, out) in enumerate(STEPS):
        mark = RUN / f'.step{i}.done'
        if mark.exists() and not problem(i): print(f'{name:32s} already done', flush=True); continue
        mark.unlink(missing_ok=True); (RUN / out).unlink(missing_ok=True)
        t = time.time(); print(f'{name:32s} running ...', flush=True)
        with open(LOG / f'step{i}.log', 'w', encoding='utf-8') as f: ok = subprocess.run([sys.executable, '-W', 'ignore', str(HERE / script), *args], cwd=(HERE / script).parent, env=env, stdout=f, stderr=subprocess.STDOUT).returncode == 0
        why = problem(i); ok = ok and not why
        if why: print(f"{'':32s} {why}", flush=True)
        print(f"{'':32s} {'finished' if ok else 'FAILED, see rerun/logs'}   {(time.time() - t) / 60:.1f} min", flush=True); mark.write_text('') if ok else failed.append(name)
    if failed: print('RESULT: not complete. Failed:', '; '.join(failed) + '. Start again to repeat only these steps.'); sys.exit(1)
    shutil.copy(RES / f'repeats_{V}.jsonl', RUN); subprocess.run([sys.executable, '-W', 'ignore', str(HERE / 'figures_software_paper.py')], cwd=HERE, env=env)
    if len(list((RUN / 'figures').glob('sw_fig*.png'))) < 3: print('Not all three figures were drawn. The numbers are compared all the same.')
    compare(); print(f'Total {(time.time() - t0) / 60:.0f} min. Look at rerun/figures and rerun/comparison.txt.')
