@echo off
cd /d "%~dp0"
python -m rcx2beamng %*
if errorlevel 1 pause
