@echo off
chcp 936 >nul
cd /d "%~dp0"
"C:\Users\Always\miniconda3\envs\vision0-opencv\python.exe" "灯效识别.py" "参考图\1_灯效三态.png"
echo.
pause
