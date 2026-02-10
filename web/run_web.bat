@echo off
echo ============================================
echo Algorithm Recommender System - Web Application
echo ============================================
echo.

cd /d "%~dp0"
cd ..

echo Starting Flask server...
echo Open http://localhost:5000 in your browser
echo Press Ctrl+C to stop the server
echo.

python web\app.py

pause
