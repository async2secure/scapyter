@echo off
rem Start the scapyter GUI (Windows).
rem
rem   run_gui.bat                       open the GUI in the browser
rem   run_gui.bat traces.h5             ... with a trace file
rem   run_gui.bat --port 5010 --no-browser
rem
rem Double-clicking also works. The first run creates a virtual environment
rem in .venv next to this file and installs scapyter with its GUI
rem dependencies; later runs start at once (and reinstall only when
rem pyproject.toml has changed).
setlocal
set "PYTHONPATH="
cd /d "%~dp0"
set "VENV=.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\installed-pyproject.toml"

if exist "%VPY%" goto install

set "PYTHON="
for %%P in ("py -3.13" "py -3.12" "python") do (
    if not defined PYTHON (
        %%~P -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1 && set "PYTHON=%%~P"
    )
)
if not defined PYTHON (
    echo scapyter needs Python 3.12 or newer.
    echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    goto fail
)
echo Creating a virtual environment in %VENV% with %PYTHON% ...
%PYTHON% -m venv "%VENV%" || goto fail

:install
fc /b pyproject.toml "%STAMP%" >nul 2>&1 && goto run
echo Installing scapyter and its GUI dependencies (this takes a few minutes the first time) ...
"%VPY%" -m pip install --upgrade pip || goto fail
"%VPY%" -m pip install -e ".[gui]" || goto fail
copy /y pyproject.toml "%STAMP%" >nul

:run
"%VENV%\Scripts\scapyter-gui.exe" %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo The scapyter GUI stopped with an error; see the messages above.
pause
exit /b 1
