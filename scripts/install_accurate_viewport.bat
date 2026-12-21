@echo off
rem Installs moderngl for the Mod Workshop viewport, then rebuilds the exes.
rem Run once. No parenthesised blocks: the game path may contain "(x86)".
setlocal
set "PY=C:\Python312\python.exe"
cd /d "%~dp0.."
if not exist "%PY%" goto nopy
"%PY%" -m pip install "moderngl>=5.12" "glcontext>=3.0" || goto err
call "%~dp0rebuild_vision.bat"
exit /b 0
:nopy
echo C:\Python312\python.exe not found. Edit the PY line at the top of this file.
pause
exit /b 1
:err
echo pip failed - see the messages above.
pause
exit /b 1
