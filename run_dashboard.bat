@echo off
cd /d "%~dp0"
if exist "..\.venv-1\Scripts\python.exe" (
    "..\.venv-1\Scripts\python.exe" -m streamlit run app.py --server.headless false
) else (
    python -m streamlit run app.py --server.headless false
)
