@echo off
REM Traffic Counter Web Application Launcher
echo.
echo ========================================
echo  Traffic Counter - Web Application
echo ========================================
echo.
echo Starting Flask server...
echo.
echo Open your browser and go to: http://localhost:5000
echo.
echo To stop the server, press Ctrl+C in this window
echo.
echo ========================================
echo.

cd /d "%~dp0"
python app.py

pause
