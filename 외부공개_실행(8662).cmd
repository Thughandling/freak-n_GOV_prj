@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0app"
set "PY=%~dp0..\KLID_지속가능발전_데이터분류진단_POC_대시보드_오프라인설치_20261026\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "KLID_EXTERNAL=1"
echo 외부 공개용 화면(허용 IP만 열림): http://127.0.0.1:8662
echo 허용 IP 목록: %~dp0work\접속허용_IP.txt
echo 외부 주소 열기: tailscale funnel --bg 8662   /  닫기: tailscale funnel --https=443 off
"%PY%" -m streamlit run streamlit_app_v3.py --server.port 8662 --server.address 127.0.0.1 --server.headless true
endlocal
