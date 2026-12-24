@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
echo ENIGMA / Qwen3-8B LoRA / Pixel 8
echo.
echo Unzip the entire kit. Connect only your unlocked Pixel 8 with a USB data cable.
echo On the phone: Settings - About phone - tap Build number 7 times.
echo Open Settings - System - Developer options - enable USB debugging.
echo Choose 2 and allow debugging on this phone. Repeat 2 after authorization.
echo Choose 1 to train. Keep the cable connected and the PC awake.
echo Results are saved in "%USERPROFILE%\ENIGMA-results".
echo.
echo [1] Run two ENIGMA updates and export the adapter
echo [2] Check USB and run four native self-tests
echo [3] Run the baseline and ENIGMA, then compare both updates
echo [4] Remove the installed files from this Pixel
echo [5] Exit
echo.
choice /C 12345 /N /M "Select 1-5: "
if errorlevel 5 goto end
if errorlevel 4 (set "MODE=clean") else if errorlevel 3 (set "MODE=compare") else if errorlevel 2 (set "MODE=check") else (set "MODE=run")
if exist "tools\python\python.exe" goto embedded
where py.exe >nul 2>nul
if errorlevel 1 goto fallback
py -3 -B -X utf8 -u run.py %MODE%
goto finish
:fallback
python -B -X utf8 -u run.py %MODE%
goto finish
:embedded
"tools\python\python.exe" -I -B -X utf8 -u -c "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('run.py',run_name='__main__')" %MODE%
:finish
set "RC=%errorlevel%"
if not "%RC%"=="0" echo Test incomplete. Read the message above and see README.md.
pause
popd
exit /b %RC%
:end
popd
exit /b 0
