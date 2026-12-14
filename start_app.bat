@echo off
setlocal EnableExtensions

rem Ensure we run from the project directory
cd /d "%~dp0"

set "LOG_FILE=%~dp0start_app.log"
set "VENV_PYTHON=%~dp0venv\Scripts\python.exe"
if exist "%VENV_PYTHON%" (
  set "PYTHON_EXE=%VENV_PYTHON%"
) else (
  set "PYTHON_EXE=python"
)

rem Optional direct CLI shortcuts: start_app.bat gui | non-streaming | streaming
if /i "%~1"=="gui" goto launch_gui
if /i "%~1"=="server" goto launch_server_non_streaming
if /i "%~1"=="non-streaming" goto launch_server_non_streaming
if /i "%~1"=="streaming" goto launch_server_streaming
if /i "%~1"=="stream" goto launch_server_streaming

:main_menu
cls
echo ============================================================
echo   Local Transcription Launcher
echo ============================================================
echo.
echo   [1] Desktop GUI App
echo   [2] Headless Server (Local API on http://127.0.0.1:8765)
echo   [3] Exit
echo.
echo ============================================================
choice /c 123 /n /m "Choose launch mode [1-3]: "
if errorlevel 3 goto done
if errorlevel 2 goto server_menu
if errorlevel 1 goto launch_gui
goto main_menu

:server_menu
echo.
echo ------------------------------------------------------------
echo   Headless Server Mode
echo ------------------------------------------------------------
echo.
echo   [1] Non-Streaming  (HTTP file upload + Start/Stop mic API)
echo   [2] Streaming      (HTTP + Live SSE ^& WebSocket dictation)
echo   [3] Back
echo.
echo ------------------------------------------------------------
choice /c 123 /n /m "Choose server mode [1-3]: "
if errorlevel 3 goto main_menu
if errorlevel 2 goto launch_server_streaming
if errorlevel 1 goto launch_server_non_streaming
goto server_menu

:launch_gui
echo.
echo Starting Desktop GUI App...
"%PYTHON_EXE%" "%~dp0main.py" >> "%LOG_FILE%" 2>&1
echo App exited. See "%LOG_FILE%" for details.
pause
goto done

:launch_server_non_streaming
echo.
echo Starting Headless Server (NON-STREAMING mode)...
"%PYTHON_EXE%" "%~dp0api_server.py" --mode non-streaming
echo.
echo Headless server stopped.
pause
goto done

:launch_server_streaming
echo.
echo Starting Headless Server (STREAMING mode)...
"%PYTHON_EXE%" "%~dp0api_server.py" --mode streaming
echo.
echo Headless server stopped.
pause
goto done

:done
endlocal
