@echo off
setlocal
pushd "%~dp0" || exit /b 1

where python >nul 2>&1 || (
    echo Python nao encontrado. Abra este arquivo em um computador com Python instalado.
    pause
    exit /b 1
)

if exist "%~dp0..\work\libs\sklearn\__init__.py" (
    set "PYTHONPATH=%~dp0..\work\libs;%PYTHONPATH%"
)

python -c "import joblib, sklearn, streamlit; raise SystemExit(sklearn.__version__ != '1.8.0')" >nul 2>&1
if errorlevel 1 (
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Houve um erro ao instalar as dependencias.
        pause
        exit /b 1
    )
)

python -m streamlit run app.py --server.address=127.0.0.1 --server.headless=false --browser.gatherUsageStats=false
if errorlevel 1 pause
popd
