@echo off
echo ========================================================
echo Installing MAGNeural Supervisor Auto-Start Service
echo ========================================================
echo.

set "SCRIPT_PATH=%~dp0src\services\supervisor.pyw"
set "PYTHON_EXE=%~dp0venv\Scripts\pythonw.exe"
set "TASK_NAME=MAGNeural_Supervisor"

echo [*] Checking permissions...
net session >nul 2>&1
if %errorLevel% == 0 (
    echo [*] Administrator privileges confirmed.
) else (
    echo [!] ERROR: Please right-click and 'Run as Administrator'.
    pause
    exit /b 1
)

echo [*] Registering Task Scheduler (ON LOGON)...
schtasks /create /tn "%TASK_NAME%" /tr "\"%PYTHON_EXE%\" \"%SCRIPT_PATH%\"" /sc onlogon /rl highest /f

echo.
echo ========================================================
echo SUCCESS! MAGNeural Supervisor is now installed.
echo It will automatically boot cleanly in the background
echo every time you log into this computer.
echo ========================================================
pause
