@echo off
chcp 65001 >nul
setlocal
title 이 PC 화면 8660 - 이 창을 닫으면 화면이 꺼집니다
rem ── 새 도우미(쌍 검색 + 재순위 확인, 12-07). 예전 도우미로 돌리려면 아래 두 줄을 지우고 이 창을 닫았다가 다시 실행 ──
rem ── 도우미 sLLM(12-07): 모델 시험 화면 8663 과 같은 모델. 기본 모델로 돌리려면 아래 세 줄을 지운다 ──
set "KLID_LLM_MODEL=kanana1.5-2.1b-local:latest"
set "KLID_LLM_LABEL=Kanana 1.5 2.1B"
set "KLID_LLM_TIMEOUT=60"
set "KLID_PAIR_SEARCH=1"
set "KLID_RAG=1"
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
