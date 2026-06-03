@echo off
setlocal
set REPO_ROOT=%~dp0
set PYTHON_BIN=%PYTHON_EXE%
if "%PYTHON_BIN%"=="" set PYTHON_BIN=python

"%PYTHON_BIN%" "%REPO_ROOT%strawberry\run_leaf_triage_bundle.py" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" (
  echo Leaf triage launcher failed with exit code %EXIT_CODE%.
)
exit /b %EXIT_CODE%
