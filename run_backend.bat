@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo Starting Helmet and Triple-Riding Detection Backend at http://127.0.0.1:8000 ...
"C:\Users\rahul\AppData\Local\Programs\Python\Python310\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
