# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""One-command local release package (4.1). Publishes nothing: it writes a folder you can inspect and upload yourself.

    python scripts/make_release.py --out <build>\\release --acceptance <build>\\reports\\ACCEPTANCE_RECORD.json
           --guard <build>\\client_guard.txt [--skip-wheel] [--skip-docs] [--allow-dirty]

Steps (any failure stops the run): versions agree (pyproject, package, CMake, CITATION); the working tree is clean; the
acceptance record is for this version and this commit with no failures; the client-name guard finds nothing in the
tracked files; then source zip (git archive), wheel (pip wheel, native engine built by CMake), PDF manuals (pandoc,
if available; otherwise the committed PDFs are copied and flagged), the acceptance record, SHA256SUMS and a manifest.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def versions():
    v = dict(pyproject=re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.M).group(1),
             package=re.search(r"^__version__\s*=\s*'([^']+)'", (ROOT / 'deeprbf' / '__init__.py').read_text(), re.M).group(1),
             citation=re.search(r'^version:\s*"?([0-9.]+)', (ROOT / 'CITATION.cff').read_text(), re.M).group(1))
    cm = (ROOT / 'CMakeLists.txt').read_text()
    parts = [re.search(rf'set\(DEEPRBF_VERSION_{k}\s+(\d+)\)', cm) for k in ('MAJOR', 'MINOR', 'PATCH')]
    if all(parts): v['cmake'] = '.'.join(m.group(1) for m in parts)
    return v


def guard(pattern_file):
    pat = Path(pattern_file).read_text(encoding='utf-8').strip()
    if not pat: return []
    rx = re.compile(pat); hits = []
    for f in git('ls-files').splitlines():
        p = ROOT / f
        if p.suffix.lower() in ('.pdf', '.png', '.jpg', '.zip', '.npz', '.npy', '.dm', '.xlsx'): continue
        try: txt = p.read_text(encoding='utf-8', errors='ignore')
        except (IsADirectoryError, FileNotFoundError): continue
        for i, line in enumerate(txt.splitlines(), 1):
            if rx.search(line): hits.append(f'{f}:{i}')
    return hits


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True); ap.add_argument('--acceptance'); ap.add_argument('--guard')
    ap.add_argument('--skip-wheel', action='store_true'); ap.add_argument('--skip-docs', action='store_true')
    ap.add_argument('--allow-dirty', action='store_true', help='for dry runs only; the manifest records it')
    ap.add_argument('--no-acceptance', action='store_true', help='for dry runs only; the manifest records it')
    a = ap.parse_args(argv); t0 = time.time(); notes = []
    v = versions(); ver = v['pyproject']
    if len(set(v.values())) != 1: sys.exit(f'versions disagree: {v}')
    commit = git('rev-parse', 'HEAD'); dirty = bool(git('status', '--porcelain'))
    if dirty and not a.allow_dirty: sys.exit('working tree has uncommitted changes; commit first (or --allow-dirty for a dry run)')
    if dirty: notes.append('DRY RUN: working tree was dirty')
    acc = None
    if not a.no_acceptance:
        if not a.acceptance: sys.exit('--acceptance record required (or --no-acceptance for a dry run)')
        acc = json.loads(Path(a.acceptance).read_text(encoding='utf-8-sig'))
        if acc.get('package') != ver: sys.exit(f"acceptance record is for {acc.get('package')}, not {ver}")
        if not str(acc.get('commit', '')).startswith(commit): sys.exit(f"acceptance record is for commit {acc.get('commit')}, not {commit}")
        for k in ('native_tests', 'python_tests'):
            t = acc[k]
            if t['failures'] or t['errors']: sys.exit(f'acceptance record shows failures in {k}')
    else:
        notes.append('DRY RUN: no acceptance record checked')
    if a.guard:
        hits = guard(a.guard)
        if hits: sys.exit('client-name guard hits:\n  ' + '\n  '.join(hits[:50]))
    else:
        notes.append('client-name guard not run (no --guard file)')
    out = Path(a.out) / f'deeprbf-{ver}'
    if out.exists(): sys.exit(f'{out} exists; remove it or choose another --out')
    out.mkdir(parents=True); files = []
    src = out / f'deeprbf-{ver}-src.zip'
    subprocess.run(['git', 'archive', '--format=zip', f'--prefix=deeprbf-{ver}/', '-o', str(src), 'HEAD'], cwd=ROOT, check=True); files.append(src)
    if not a.skip_wheel:
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', str(ROOT), '--no-deps', '-w', str(out)], check=True)
        files += sorted(out.glob('*.whl'))
    else:
        notes.append('wheel skipped')
    if not a.skip_docs:
        if shutil.which('pandoc') and (shutil.which('xelatex') or shutil.which('xelatex.exe')):
            for md, pdf in (('user_guide', 'DeepRBF_User_Guide'), ('technical_reference', 'DeepRBF_Technical_Reference')):
                subprocess.run(['pandoc', f'{md}.md', '-o', str(out / f'{pdf}.pdf'), '--pdf-engine=xelatex', '--toc', '-H', 'pdf_header.tex',
                                '-V', 'geometry:margin=2.2cm', '-V', 'fontsize=11pt', '-V', 'colorlinks=true'], cwd=ROOT / 'docs', check=True)
                files.append(out / f'{pdf}.pdf')
        else:
            for pdf in ('DeepRBF_User_Guide', 'DeepRBF_Technical_Reference'):
                s = ROOT / 'docs' / f'{pdf}.pdf'; shutil.copy2(s, out / s.name); files.append(out / s.name)
                md = ROOT / 'docs' / ('user_guide.md' if 'User' in pdf else 'technical_reference.md')
                if md.stat().st_mtime > s.stat().st_mtime: notes.append(f'{s.name} is older than {md.name}: rebuild the PDF (pandoc + XeLaTeX not found)')
    else:
        notes.append('docs skipped')
    if a.acceptance and not a.no_acceptance: shutil.copy2(a.acceptance, out / 'ACCEPTANCE_RECORD.json'); files.append(out / 'ACCEPTANCE_RECORD.json')
    for extra in ('CHANGELOG.md', 'LICENSE', 'CITATION.cff', 'README.md'): shutil.copy2(ROOT / extra, out / extra); files.append(out / extra)
    sums = {f.name: sha256(f) for f in files}
    (out / 'SHA256SUMS').write_text(''.join(f'{h}  {n}\n' for n, h in sums.items()))
    man = dict(version=ver, commit=commit, created=time.strftime('%Y-%m-%d %H:%M:%S'), files={n: dict(sha256=h, bytes=(out / n).stat().st_size) for n, h in sums.items()},
               acceptance=None if acc is None else dict(native=acc['native_tests']['tests'], python=acc['python_tests']['tests'], backends=acc.get('backends')),
               notes=notes, published=False)
    (out / 'RELEASE_MANIFEST.json').write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(folder=str(out), files=list(sums), notes=notes, seconds=round(time.time() - t0, 1)), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
