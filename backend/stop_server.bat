@echo off
echo Stopping server on port 8001...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8001 ^| findstr LISTENING') do (
    taskkill /F /PID %%a
    echo Server stopped.
)
pause
