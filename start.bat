@echo off
rem ============================================================
rem  雨生编辑器 启动脚本
rem  双击运行：自动定位项目根目录、激活 .venv 并启动桌面端
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv
    echo 请先在项目根目录执行以下命令完成安装：
    echo     python -m venv .venv
    echo     .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo 正在启动雨生编辑器，请稍候……
".venv\Scripts\python.exe" -m desktop.main

if errorlevel 1 (
    echo.
    echo [错误] 程序异常退出，退出码 %errorlevel%
    pause
)
