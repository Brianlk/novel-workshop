@echo off
rem ============================================================
rem  雨生编辑器 手动打包脚本（PyInstaller 单文件 EXE）
rem  产物：dist\雨生编辑器.exe
rem ============================================================
chcp 65001 >nul
setlocal

rem 若虚拟环境不存在则创建并安装依赖
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 创建虚拟环境...
    python -m venv .venv || goto :error
)

echo [2/4] 安装依赖（含 pyinstaller）...
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller || goto :error

echo [3/4] 执行 PyInstaller 打包...
".venv\Scripts\python.exe" -m PyInstaller flora-editor.spec --noconfirm || goto :error

echo [4/4] 打包完成：dist\雨生编辑器.exe
exit /b 0

:error
echo.
echo [错误] 打包失败，请检查上方日志。
exit /b 1
