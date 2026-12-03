@echo off
rem Edit work access list (JSON) in Notepad, then check it. ASCII only: cmd reads this file in code page 949.
setlocal
set "PY=python"
for /d %%d in ("%~dp0..\KLID_*_20261026") do if exist "%%~fd\.venv\Scripts\python.exe" set "PY=%%~fd\.venv\Scripts\python.exe"
"%PY%" "%~dp0app\access_admin.py" edit
echo.
pause
