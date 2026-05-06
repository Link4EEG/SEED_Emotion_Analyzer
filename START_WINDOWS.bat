@echo off
REM ===================================================================
REM   SEED Emotion Analyzer - Windows Launcher (ASCII-only)
REM   Korean messages are emitted by app\_launcher_msg.ps1 in UTF-8
REM   to avoid cmd.exe codepage issues on Korean Windows.
REM
REM   Virtual environment is created OUTSIDE OneDrive
REM   (under %LOCALAPPDATA%) to avoid OneDrive sync locks on
REM   site-packages during pip install.
REM ===================================================================
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul 2>&1

set "MSG=powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0app\_launcher_msg.ps1""

cls
%MSG% -Key banner

REM ---------- Find Python (prefer py launcher, then python) ----------
set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=py -3"
)

if not defined PY_CMD (
    where python >nul 2>nul
    if not errorlevel 1 (
        python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    %MSG% -Key no_python
    echo.
    pause
    exit /b 1
)

for /f "delims=" %%V in ('%PY_CMD% -c "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"') do set "PY_VER=%%V"
%MSG% -Key py_ok -Arg1 "%PY_VER%"
echo.

REM ---------- Virtual environment (placed outside OneDrive) ----------
REM   OneDrive sync locks files inside .venv during pip install,
REM   causing [WinError 32]. Create venv under %LOCALAPPDATA% instead.
set "VENV_ROOT=%LOCALAPPDATA%\SEED_Emotion_Analyzer"
set "VENV_DIR=%VENV_ROOT%\.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_ROOT%" mkdir "%VENV_ROOT%" >nul 2>&1

if not exist "%VENV_PY%" (
    %MSG% -Key first_run
    %MSG% -Key venv_location -Arg1 "%VENV_DIR%"

    %PY_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        %MSG% -Key venv_fail
        echo.
        pause
        exit /b 1
    )

    if not exist "%VENV_PY%" (
        %MSG% -Key venv_python_missing -Arg1 "%VENV_PY%"
        echo.
        pause
        exit /b 1
    )

    %MSG% -Key venv_ok
    "%VENV_PY%" -m pip install --upgrade pip
    if errorlevel 1 %MSG% -Key pip_warn

    %MSG% -Key installing
    "%VENV_PY%" -m pip install -r "%~dp0app\requirements.txt"
    if errorlevel 1 (
        %MSG% -Key install_fail
        echo.
        pause
        exit /b 1
    )

    %MSG% -Key install_ok
    echo.
) else (
    %MSG% -Key venv_reuse
)

REM ---------- Verify critical packages ----------
"%VENV_PY%" -c "import flet, torch, numpy, pandas, scipy, matplotlib" >nul 2>&1
if errorlevel 1 (
    %MSG% -Key missing_pkgs
    "%VENV_PY%" -m pip install -r "%~dp0app\requirements.txt"
    if errorlevel 1 (
        %MSG% -Key reinstall_fail
        echo.
        echo Tip: delete the venv folder below and run this launcher again.
        echo      %VENV_DIR%
        echo.
        pause
        exit /b 1
    )
    "%VENV_PY%" -c "import flet, torch, numpy, pandas, scipy, matplotlib" >nul 2>&1
    if errorlevel 1 (
        %MSG% -Key reinstall_fail
        echo.
        pause
        exit /b 1
    )
)

REM ---------- Results folder ----------
if not exist "%~dp0results" mkdir "%~dp0results"

REM ---------- Launch GUI ----------
%MSG% -Key launching

cd /d "%~dp0app"
"%VENV_PY%" seed_emotion_gui.py
set "GUI_EXIT=%ERRORLEVEL%"

echo.
if not "%GUI_EXIT%"=="0" (
    %MSG% -Key gui_crash -Arg1 "%GUI_EXIT%"
) else (
    %MSG% -Key gui_ok
)
echo.
%MSG% -Key bye
pause
endlocal
