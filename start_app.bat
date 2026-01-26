@echo off
echo ===================================================
echo   Starting ERP ChatBot Application
echo ===================================================

echo.
echo [1/3] Checking MySQL Configuration...
REM (Optional: You could check if mysql is running here)

echo.
echo [2/3] Starting Django Backend (Port 8000)...
start "Django Backend" cmd /k "cd rag_app && python manage.py runserver"

echo.
echo [3/3] Starting Angular Frontend (Port 4200)...
start "Angular Frontend" cmd /k "cd rag_front && npm start"

echo.
echo ===================================================
echo   Application Starting...
echo   Backend will be at: http://127.0.0.1:8000/
echo   Frontend will be at: http://localhost:4200/
echo.
echo   Please wait a few moments for servers to initialize.
echo ===================================================
pause
