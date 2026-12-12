@echo off
REM ============================================================================
REM JAX-RISCV Setup and Run Script
REM Run this as Administrator if needed
REM ============================================================================

echo ============================================================================
echo JAX-RISCV: Differentiable RISC-V Vector Simulator + Gradient Microarchitecture Search
echo ============================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python not found!
    echo Please install Python 3.10+ from https://python.org
    echo Or use: winget install Python.Python.3.11
    pause
    exit /b 1
)

echo Python found:
python --version
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv .venv
if %errorlevel% neq 0 (
    echo Failed to create virtual environment
    pause
    exit /b 1
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
pip install -r requirements.txt

echo.
echo ============================================================================
echo Installation complete!
echo ============================================================================
echo.
echo To run tests:
echo   .venv\Scripts\activate.bat
echo   python -m jax_riscv.test_differentiability
echo.
echo To run gradient search:
echo   .venv\Scripts\activate.bat
echo   python -m jax_riscv.search --workload bert --steps 200
echo.
echo To run Pareto sweep:
echo   .venv\Scripts\activate.bat
echo   python -m jax_riscv.search --workload pareto --pareto-points 20
echo.
echo To compare all workloads:
echo   .venv\Scripts\activate.bat
echo   python -m jax_riscv.search --workload compare --steps 150
echo.
echo Results will be in the 'results/' directory
echo ============================================================================

pause