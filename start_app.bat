@echo off
setlocal

rem Ensure we run from the project directory
cd /d "%~dp0"

set "LOG_FILE=%~dp0start_app.log"

set "VENV_PYTHON=%~dp0venv\Scripts\python.exe"
if exist "%VENV_PYTHON%" (
  "%VENV_PYTHON%" "%~dp0main.py" >> "%LOG_FILE%" 2>&1
) else (
  python "%~dp0main.py" >> "%LOG_FILE%" 2>&1
)

echo App exited. See "%LOG_FILE%" for details.
pause

endlocal
