@echo off
rem START.cmd = 菜单；START.cmd muse-dual [-q ...] = 直接启动预设
python "%~dp0run.py" run %*
if errorlevel 1 pause
