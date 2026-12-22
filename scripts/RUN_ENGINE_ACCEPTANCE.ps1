# RUN_ENGINE_ACCEPTANCE.ps1 - DeepRBF 4.0 product acceptance: build, full test suite (engine, uncertainty, modelling tools).
# Product root = the folder above this script. Builds go out of tree to the build folder (DEEPRBF_BUILD_ROOT, default ..\DeepRBF_Build), so the
# product tree holds source only. Client studies are run from the client workspace, not from here.
#   powershell -ExecutionPolicy Bypass -File C:\DeepRBF\scripts\RUN_ENGINE_ACCEPTANCE.ps1 [-Rebuild]
param([switch]$Rebuild,[switch]$IncludeLarge,[string]$BuildRoot = $(if ($env:DEEPRBF_BUILD_ROOT) { $env:DEEPRBF_BUILD_ROOT } else { Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'DeepRBF_Build' }))
$ErrorActionPreference = 'Stop'
# Settings: DEEPRBF_PYTHON (python.exe of the build environment), DEEPRBF_BUILD_ROOT, DEEPRBF_SCALFMM_ROOT, MKLROOT.
$python  = $(if ($env:DEEPRBF_PYTHON) { $env:DEEPRBF_PYTHON } else { (Get-Command python).Source })
$envroot = Split-Path -Parent $python
$cmake   = $(if (Test-Path (Join-Path $envroot 'Lib\site-packages\cmake\data\bin\cmake.exe')) { Join-Path $envroot 'Lib\site-packages\cmake\data\bin\cmake.exe' } else { (Get-Command cmake).Source })
$source  = Split-Path -Parent $PSScriptRoot
$scripts = $PSScriptRoot
$buildRoot = $BuildRoot
$build   = Join-Path $buildRoot 'build-product'
# A build folder configured for another source tree cannot be reused by CMake: build this tree in a fresh folder.
$cache = Join-Path $build 'CMakeCache.txt'
if (Test-Path $cache) {
  $home_ = (Select-String -Path $cache -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$').Matches.Groups[1].Value
  if ($home_ -and ((Resolve-Path $home_ -ErrorAction SilentlyContinue).Path -ne (Resolve-Path $source).Path)) {
    $build = Join-Path $buildRoot ('build-product-' + (Get-Date -Format yyyyMMdd)); $Rebuild = $true
    Write-Host "$(Split-Path -Leaf $build) belongs to $home_ ; building this tree in $build" -ForegroundColor Yellow } }
$reports = Join-Path $buildRoot 'reports'
$temporary = Join-Path $reports 'test-temp'
New-Item -ItemType Directory -Force -Path $temporary | Out-Null
$env:TEMP = $temporary; $env:TMP = $temporary
# 4.1: tests run on all cores (was a fixed 2); DEEPRBF_THREADS overrides. The record holds a 1-thread vs all-cores check.
$env:OMP_NUM_THREADS = $(if ($env:DEEPRBF_THREADS) { $env:DEEPRBF_THREADS } else { [string][Environment]::ProcessorCount }); $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
# Same MKL threading layer as deeprbf._runtime: sequential, so native tests do not need libiomp5md.dll (4.0.1).
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$mklbin = 'C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin'
$env:PATH = "$mklbin;$env:PATH"

if ($Rebuild -or -not (Test-Path (Join-Path $build 'module'))) {
  $opts = @('-G','Visual Studio 18 2026','-A','x64','-DDEEPRBF_BUILD_PYTHON=ON','-DDEEPRBF_BUILD_TESTS=ON','-DDEEPRBF_ENABLE_OPENMP=ON',
            '-DDEEPRBF_ENABLE_MKL=ON','-DDEEPRBF_REQUIRE_MKL=ON','-DDEEPRBF_MKL_ROOT=C:/Program Files (x86)/Intel/oneAPI/mkl/latest',
            "-DDEEPRBF_EIGEN_ROOT=$(Join-Path $envroot 'Library\include\eigen3')",
            "-Dpybind11_DIR=$(Join-Path $envroot 'Lib\site-packages\pybind11\share\cmake\pybind11')",
            "-DPython3_EXECUTABLE=$python")
  $sf = $null
  foreach ($r in @($env:DEEPRBF_SCALFMM_ROOT) | Where-Object { $_ }) {
    if (Test-Path "$r/lib/cmake/scalfmm/scalfmmConfig.cmake") { $sf = $r; break } }
  if ($sf) { $opts += @('-DDEEPRBF_ENABLE_SCALFMM=ON','-DDEEPRBF_REQUIRE_SCALFMM=ON','-DDEEPRBF_SCALFMM_FORCE_SEQUENTIAL=ON',
                        "-DDEEPRBF_SCALFMM_ROOT=$sf","-Dscalfmm_DIR=$sf/lib/cmake/scalfmm"); Write-Host "ScalFMM: $sf" }
  else { $opts += @('-DDEEPRBF_ENABLE_SCALFMM=OFF'); Write-Host 'ScalFMM not found: building without it (Gaussian FMM only)' -ForegroundColor Yellow }
  & $cmake -S $source -B $build @opts; if ($LASTEXITCODE) { throw 'CMake configure failed' }
  & $cmake --build $build --config Release --parallel 2; if ($LASTEXITCODE) { throw 'Native build failed' }
  @{ portable = (Split-Path -Leaf $build); built = (Get-Date -Format s) } | ConvertTo-Json | Set-Content (Join-Path $buildRoot 'ACTIVE_BUILD.json')
}
$module = Join-Path $build 'module'

# 4.0.1+: one acceptance record. Native CTest (including the engine bridge; the large case with -IncludeLarge) runs
# here too, not only in CI, and the record lists backends, counts and skipped tests (system audit, section 08).
Write-Host "`n=== Native CTest suite ($build) ===" -ForegroundColor Cyan
$ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
$ctestArgs = @('--test-dir', $build, '-C', 'Release', '--output-on-failure', '--output-junit', (Join-Path $reports 'native_tests.xml'))
if (-not $IncludeLarge) { $ctestArgs += @('-LE', 'large') }
& $ctest @ctestArgs
if ($LASTEXITCODE) { throw 'Native CTest suite failed' }

Write-Host "`n=== Engine test suite (tests) against $module ===" -ForegroundColor Cyan
$env:PYTHONPATH = "$module;$source;$scripts"
# Tests insert DEEPRBF_MODULE_DIR at sys.path[0]; unset, that is '' = the current folder, which could load
# whatever deeprbf_recovered*.pyd sits there instead of the module just built. Pin it to the new build.
$env:DEEPRBF_MODULE_DIR = $module
$env:PYTHONFAULTHANDLER = '1'
Push-Location $buildRoot
& $python -m pytest (Join-Path $source 'tests') -q -rs -p no:cacheprovider "--junitxml=$(Join-Path $reports 'engine_tests.xml')"
$rc = $LASTEXITCODE; Pop-Location
if ($rc) { throw 'Engine test suite failed' }

$boot = "import os, sys; sys.path[:0] = [r'$module', r'$source', r'$scripts']; import deeprbf._runtime; " +
        "os.path.isdir(r'$mklbin') and os.add_dll_directory(r'$mklbin'); import deeprbf, deeprbf_recovered as n; "
$ver = & $python -I -c ($boot + "print(deeprbf.__version__, n.__version__, n.v4.version, hasattr(n.v4, 'interpolate'))")
Write-Host "Versions (package, native, v4, interpolate): $ver"
# Expected version comes from pyproject.toml, so a version bump cannot leave this check behind (4.0.2).
$want = (Select-String -Path (Join-Path $source 'pyproject.toml') -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
if (-not $want) { throw 'Version not found in pyproject.toml' }
if ((@($ver)[-1]).Trim() -ne "$want $want $want True") { throw "Version check failed: $ver (expected $want for package, native and v4)" }

# Acceptance record: versions, backends, commit, counts and every skipped test with its reason.
$rec = & $python -I -c ($boot + @"
import json, os, xml.etree.ElementTree as ET
def head(src):
    # commit from .git without needing git on PATH
    g = os.path.join(src, '.git'); h = open(os.path.join(g, 'HEAD')).read().strip()
    if not h.startswith('ref: '): return h
    ref = h[5:]; f = os.path.join(g, *ref.split('/'))
    if os.path.exists(f): return open(f).read().strip() + ' (' + ref + ')'
    for line in open(os.path.join(g, 'packed-refs')):
        if line.strip().endswith(ref): return line.split()[0] + ' (' + ref + ')'
    return 'unknown'
def junit(p):
    r = ET.parse(p).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    skipped = [dict(test=c.get('classname', '') + '::' + c.get('name', ''), reason=(c.find('skipped').get('message') or '')) for c in r.iter('testcase') if c.find('skipped') is not None]
    return dict(tests=int(s.get('tests', 0)), failures=int(s.get('failures', 0)), errors=int(s.get('errors', 0)), skipped=skipped)
info = dict(package=deeprbf.__version__, native=n.__version__, v4=n.v4.version,
            commit=head(r'$source'),
            backends=dict(mkl=bool(n.__has_mkl__), scalfmm=bool(n.__has_scalfmm__), openmp=bool(n.__has_openmp__), openmp_threads=int(n.__openmp_max_threads__)),
            runtime=__import__('deeprbf.threads').threads.runtime_info(warn=False),
            benchmark=[__import__('deeprbf.threads').threads.benchmark(threads=k) for k in (1, __import__('deeprbf.threads').threads.physical_cores())],
            native_tests=junit(r'$(Join-Path $reports 'native_tests.xml')'), python_tests=junit(r'$(Join-Path $reports 'engine_tests.xml')'))
b = info['benchmark']; info['benchmark_identical_across_threads'] = b[0]['checksum'] == b[-1]['checksum']
print(json.dumps(info, indent=1))
"@)
if ($LASTEXITCODE) { throw 'Acceptance record could not be written' }
$rec | Set-Content (Join-Path $reports 'ACCEPTANCE_RECORD.json')
Write-Host "Acceptance record: $(Join-Path $reports 'ACCEPTANCE_RECORD.json')"


# Guard: the product tree must hold no client names (same list as the 3.5.1 release check).
# The name list lives outside the product (client_guard.txt in the build folder) so the public tree never names clients.
$guardFile = Join-Path $buildRoot 'client_guard.txt'
if (-not (Test-Path $guardFile)) { Write-Host "Client-name guard skipped: $guardFile not found" -ForegroundColor Yellow; $hits = $null } else {
$bad = (Get-Content $guardFile -Raw).Trim()
$hits = Get-ChildItem $source -Recurse -File -Include *.py,*.cpp,*.hpp,*.h,*.md,*.txt,*.json,*.toml,*.cfg,*.cff,*.ps1,*.csv |
  Where-Object { $_.FullName -notmatch '\\(\.git|__pycache__)\\' } | Select-String -Pattern $bad -List
if ($hits) { $hits | ForEach-Object { Write-Host "CLIENT NAME: $($_.Path):$($_.LineNumber)" -ForegroundColor Red }; throw 'Client names found in the product tree' }
Write-Host 'Client-name guard: 0 hits in the product tree.' -ForegroundColor Green }
Write-Host "`nEngine checks completed. Reports: $reports" -ForegroundColor Green
