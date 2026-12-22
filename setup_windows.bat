@echo off
REM One-time setup for PromptGuard on Windows. Double-click this file.
cd /d "%~dp0"
echo === PromptGuard setup ===

python --version >nul 2>&1
if errorlevel 1 (
    echo Python not found. Install Python 3.11 from https://www.python.org/downloads/
    echo IMPORTANT: tick "Add python.exe to PATH" during install, then run this file again.
    pause
    exit /b 1
)

if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat

python -m pip install --upgrade pip
echo Installing PyTorch (CPU version)...
pip install torch --index-url https://download.pytorch.org/whl/cpu
echo Installing project packages...
pip install -r requirements.txt
pip install datasets

python manage.py migrate

echo.
echo Setup complete.
echo Next: install Ollama from https://ollama.com and run:
echo     ollama pull phi3:mini
echo     ollama pull qwen2.5:1.5b
echo Then double-click run_windows.bat
pause
