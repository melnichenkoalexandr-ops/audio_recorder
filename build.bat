@echo off
chcp 65001 >nul
rem Сборка одного exe-файла: dist\SystemAudioRecorder.exe
python -m PyInstaller --noconfirm --onefile --windowed --name SystemAudioRecorder --collect-all pyaudiowpatch main.py
if errorlevel 1 (
    echo Build failed
    exit /b 1
)
echo OK: dist\SystemAudioRecorder.exe
