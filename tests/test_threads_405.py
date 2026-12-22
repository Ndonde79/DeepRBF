import os, warnings
import deeprbf
from deeprbf import threads


def test_default_threads_respects_override(monkeypatch):
    monkeypatch.setenv('DEEPRBF_THREADS', '3'); assert threads.default_threads() == 3
    monkeypatch.setenv('DEEPRBF_THREADS', 'x')
    with warnings.catch_warnings(record=True): assert threads.default_threads() == threads.physical_cores()


def test_set_threads_and_runtime_info():
    old = threads.get_threads()
    try:
        assert threads.set_threads(1) == 1
        info = threads.runtime_info(warn=False)
        assert info['threads'] == 1 and info['under_threaded'] == (info['openmp'] and info['physical_cores'] > 1)
        if info['under_threaded']:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); threads.runtime_info()
            assert any('physical cores' in str(x.message) for x in w)
    finally:
        threads.set_threads(old)


def test_benchmark_identical_across_threads():
    a = threads.benchmark(n_points=400, n_eval=5000, threads=1, repeats=1)
    b = threads.benchmark(n_points=400, n_eval=5000, threads=max(2, threads.physical_cores()), repeats=1)
    assert a['checksum'] == b['checksum'] and a['fit_s'] > 0 and b['eval_points_per_s'] > 0
