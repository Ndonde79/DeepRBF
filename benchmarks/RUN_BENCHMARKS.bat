@echo off
rem DeepRBF benchmark suites: RBF engine and geostatistics. Results go to one file per release in results\.
cd /d "%~dp0"
title DeepRBF benchmarks - do not close
python -c "import deeprbf_recovered, scipy, numpy; print('DeepRBF native', getattr(deeprbf_recovered,'__version__','?'))" || (echo Python environment with DeepRBF not found on PATH & pause & exit /b 1)
for /f %%v in ('python -c "import deeprbf_recovered as n; print(n.__version__)"') do set VER=%%v
python bench_deeprbf.py > results\console_%VER%.txt 2>&1
python bench_geostats.py >> results\console_%VER%.txt 2>&1
type results\console_%VER%.txt
echo.
echo Finished. Results: %~dp0results
pause
