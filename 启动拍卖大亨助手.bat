@echo off
chcp 65001 >nul
title 绝区零·拍卖大亨 外部决策HUD与模拟试玩台
cd /d "%~dp0"
where pythonw.exe >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw.exe "%~dp0hud_app\main_hud.py"
) else (
    python.exe "%~dp0hud_app\main_hud.py"
)
