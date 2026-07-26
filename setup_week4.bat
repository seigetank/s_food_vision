@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "WEEK4_ENV=%LOCALAPPDATA%\s_food_vision\week4-venv"

if defined PYTHON_EXE (
  "%PYTHON_EXE%" -c "import sys" >nul 2>&1
  if errorlevel 1 goto python_error
  "%PYTHON_EXE%" -m venv "%WEEK4_ENV%"
  goto install
)

py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (
  py -3 -m venv "%WEEK4_ENV%"
  goto install
)

python -c "import sys" >nul 2>&1
if not errorlevel 1 (
  python -m venv "%WEEK4_ENV%"
  goto install
)

set "CODEX_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%CODEX_PYTHON%" (
  "%CODEX_PYTHON%" -m venv "%WEEK4_ENV%"
  goto install
)

:python_error
echo [ERROR] Python 3를 찾을 수 없습니다.
echo Python 3.10 이상을 설치하거나 PYTHON_EXE 환경변수에 python.exe 경로를 지정하세요.
exit /b 1

:install
if errorlevel 1 (
  echo [ERROR] 가상환경 생성에 실패했습니다.
  exit /b 1
)

"%WEEK4_ENV%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%WEEK4_ENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

echo [OK] 설치가 완료되었습니다. run_week4.bat을 실행하세요.
endlocal
