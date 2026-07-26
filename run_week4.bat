@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "WEEK4_PYTHON=%LOCALAPPDATA%\s_food_vision\week4-venv\Scripts\python.exe"
if not exist "%WEEK4_PYTHON%" set "WEEK4_PYTHON=.venv-week4\Scripts\python.exe"
if not exist "%WEEK4_PYTHON%" set "WEEK4_PYTHON=.venv\Scripts\python.exe"

if not exist "%WEEK4_PYTHON%" (
  echo [ERROR] 실행 가능한 가상환경이 없습니다.
  echo 먼저 setup_week4.bat을 실행하세요.
  exit /b 1
)

"%WEEK4_PYTHON%" -c "import sys" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] 가상환경의 Python 경로가 유효하지 않습니다.
  echo 프로젝트를 다른 PC에서 복사했다면 setup_week4.bat으로 새 환경을 만드세요.
  exit /b 1
)

"%WEEK4_PYTHON%" -c "import cv2, pandas, streamlit" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] 실행 의존성이 설치되지 않았습니다.
  echo setup_week4.bat을 실행하거나 requirements.txt를 설치하세요.
  exit /b 1
)

"%WEEK4_PYTHON%" -m streamlit run week4_paifu_app.py --browser.gatherUsageStats=false %*
endlocal
