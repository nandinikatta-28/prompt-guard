@echo off
REM Starts the PromptGuard website. Double-click this file, keep the window open during the demo.
cd /d "%~dp0"
if not exist .venv (
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)
call .venv\Scripts\activate.bat

if not exist models\lightgbm.joblib (
    echo WARNING: models\lightgbm.joblib not found - train the models first (see README).
)

REM Open the browser a few seconds after the server starts
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:8000"
python manage.py runserver 127.0.0.1:8000
pause
