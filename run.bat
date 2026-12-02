@echo off
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
)
if not exist data\raw\part-00000.csv .venv\Scripts\python generate_data.py
if not exist results\pipeline_stats.json .venv\Scripts\python process.py --benchmark
.venv\Scripts\python -m streamlit run app.py --server.headless false
