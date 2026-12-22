@echo off
rem DeepRBF local release package (4.1). Publishes nothing. Needs the acceptance record of this commit.
set ROOT=%~dp0..
if "%DEEPRBF_BUILD_ROOT%"=="" set DEEPRBF_BUILD_ROOT=%ROOT%\..\DeepRBF_Build
python "%ROOT%\scripts\make_release.py" --out "%DEEPRBF_BUILD_ROOT%\release" --acceptance "%DEEPRBF_BUILD_ROOT%\reports\ACCEPTANCE_RECORD.json" --guard "%DEEPRBF_BUILD_ROOT%\client_guard.txt" %*
