@echo off
cd /d "D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform"
set PYTHONPATH=D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform\src
set PYTHONIOENCODING=utf-8
:loop
python -m streamlit run "src\module4_ui\app.py" --server.port 8501 --server.headless true --server.address 127.0.0.1
timeout /t 5
goto loop
