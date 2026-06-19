@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=1
set KMP_DUPLICATE_LIB_OK=TRUE
echo Starting MAGNeural Supervisor Watchdog...
start "" venv\Scripts\pythonw.exe src\services\supervisor.pyw
