@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist config.yaml (
  ".venv\Scripts\python.exe" -m agw watch -c config.yaml
) else (
  ".venv\Scripts\python.exe" -m agw watch -c config.example.yaml
)
pause
