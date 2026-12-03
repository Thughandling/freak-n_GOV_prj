@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0app"
set "PY=%~dp0..\KLID_지속가능발전_데이터분류진단_POC_대시보드_오프라인설치_20261026\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo 분류진단 재설계(v4 근거 확인 방식): http://127.0.0.1:8660
"%PY%" -m streamlit run streamlit_app_v3.py --server.port 8660 --server.address 127.0.0.1 --server.headless true
endlocal
