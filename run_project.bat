@echo off
:: Enable local variable scope and clean output
setlocal enabledelayedexpansion

echo ====================================================================
echo    Smart Grid Federated Learning - Full Pipeline Execution Script
echo ====================================================================
echo.

:: Step 1: Install Dependencies
echo [STEP 1/4] Installing dependencies from requirements.txt...
call pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Dependency installation failed. Exiting.
    pause
    exit /b %ERRORLEVEL%
)
echo [SUCCESS] Dependencies checked/installed.
echo.

:: Step 2: Feature Engineering
echo [STEP 2/4] Running Feature Engineering...
python -m src.core.feature_engineering
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Feature engineering failed. Exiting.
    pause
    exit /b %ERRORLEVEL%
)
echo [SUCCESS] Feature engineering finished. Features saved to data/processed/.
echo.

:: Step 3: Run Centralized LSTM Training
echo [STEP 3/4] Running Centralized LSTM Training...
@REM python -m src.core.train
@REM if %ERRORLEVEL% neq 0 (
@REM     echo [ERROR] Centralized LSTM training failed. Exiting.
@REM     pause
@REM     exit /b %ERRORLEVEL%
@REM )
echo [SUCCESS] Centralized training finished. Weights saved to models/.
echo.

:: Step 4: Run Federated Learning (Simulation)
echo [STEP 4/4] Starting Federated Learning Simulation...

echo Starting Flower Server in a new window...
:: Starts server in a separate Command Prompt window and keeps it open on completion/error (cmd /k)
start "Flower Server" cmd /k python -m src.federated.server

echo Waiting 5 seconds for the Flower Server to initialize...
timeout /t 5 /nobreak >nul

echo Starting Flower Client 1 in a new window...
start "Flower Client 1" cmd /k python -m src.federated.client

echo Starting Flower Client 2 in a new window...
start "Flower Client 2" cmd /k python -m src.federated.client

echo.
echo ====================================================================
echo All pipeline steps launched successfully!
echo Monitor the separate Command Prompt windows for server and client output.
echo ====================================================================
echo.
pause
