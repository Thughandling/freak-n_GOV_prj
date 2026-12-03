@echo off
chcp 65001 >nul
setlocal
title 이 PC 화면 8660 - 이 창을 닫으면 화면이 꺼집니다
set "PORT=8660"
set "URL=http://127.0.0.1:8660"
netstat -ano | findstr /r /c:"127.0.0.1:%PORT% .*LISTENING" >nul && (echo 이미 켜져 있습니다: %URL% & echo 이 창은 닫아도 됩니다. & pause & exit /b)
cd /d "%~dp0app"
set "PY=%~dp0..\KLID_지속가능발전_데이터분류진단_POC_대시보드_오프라인설치_20261026\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo 이 PC 전용 화면: %URL%  (8초 뒤 브라우저가 열립니다)
start "" /b cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:8660"
"%PY%" -m streamlit run streamlit_app_v3.py --server.port %PORT% --server.address 127.0.0.1 --server.headless true
endlocal
