@echo off
echo ========================================
echo  Algorithm Recommendation System
echo  Starting Streamlit Web Application...
echo ========================================
echo.
echo The app will open in your browser at:
echo   http://localhost:8501
echo.
echo Press Ctrl+C to stop the server.
echo ========================================

cd /d "%~dp0"
streamlit run app.py
