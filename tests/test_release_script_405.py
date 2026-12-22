import importlib.util, os, pathlib, shutil, pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('make_release', ROOT / 'scripts' / 'make_release.py'); mr = importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)


def test_versions_agree():
    v = mr.versions(); assert set(v) >= {'pyproject', 'package', 'citation', 'cmake'} and len(set(v.values())) == 1


@pytest.mark.skipif(not (ROOT / '.git').exists() or shutil.which('git') is None, reason='needs a git checkout and git on PATH')
def test_guard_finds_and_ignores(tmp_path):
    (tmp_path / 'g1').write_text('BSD 3-Clause'); (tmp_path / 'g2').write_text('ZZQ' + '_NOT_A_NAME_42')   # built here so this file does not contain it
    assert mr.guard(tmp_path / 'g1') and mr.guard(tmp_path / 'g2') == []
