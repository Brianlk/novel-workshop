@echo off
title 小说工坊
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m desktop.main
) else (
    echo [ERROR] .venv not found. Please create a virtual environment first.
    pause
)