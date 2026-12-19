@echo off
rem Usage: MONITOR.cmd              (watch http://127.0.0.1:9080)
rem        MONITOR.cmd --port 9081  (extra flags are passed to monitor.py)
setlocal
cd /d "%~dp0"
python monitor.py %*
if errorlevel 1 pause
