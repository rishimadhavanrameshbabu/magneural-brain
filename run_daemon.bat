@echo off
cd /d "%~dp0"
echo Starting MAGNeural Supervisor Watchdog...
start "" venv\Scripts\pythonw.exe src\services\supervisor.pyw
