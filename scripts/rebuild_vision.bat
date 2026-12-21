@echo off
rem Rebuild "VISION Tools.exe" and "VISION Mod Manager.exe" into dist\
rem Uses C:\Python312\python.exe (with PyInstaller + PySide6).
rem No parenthesised blocks: the game path may contain "(x86)".
setlocal
set "PY=C:\Python312\python.exe"
cd /d "%~dp0.."
if not exist "%PY%" goto nopy
if not exist "dist\old" mkdir "dist\old"
if exist "dist\VISION Tools.exe" copy /y "dist\VISION Tools.exe" "dist\old\VISION Tools.exe" >nul
if exist "dist\VISION Mod Manager.exe" copy /y "dist\VISION Mod Manager.exe" "dist\old\VISION Mod Manager.exe" >nul
"%PY%" -m PyInstaller --noconfirm --distpath dist --workpath build packaging\vision_onefile.spec || goto err
echo.
echo Done. New exes are in dist\ (previous ones saved in dist\old).
pause
exit /b 0
:nopy
echo C:\Python312\python.exe not found. Edit the PY line at the top of this file to your Python with PyInstaller.
pause
exit /b 1
:err
echo PyInstaller failed - see the messages above. Is VISION still running? Close it and try again.
pause
exit /b 1
