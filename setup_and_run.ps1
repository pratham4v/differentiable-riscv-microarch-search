#!/usr/bin/env pwsh
# ============================================================================
# JAX-RISCV Setup and Run Script (PowerShell)
# Run this in PowerShell (right-click -> Run with PowerShell)
# ============================================================================

Write-Host "=" * 72 -ForegroundColor Cyan
Write-Host "JAX-RISCV: Differentiable RISC-V Vector Simulator + Gradient Microarchitecture Search" -ForegroundColor Cyan
Write-Host "=" * 72 -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Python found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "Python not found!" -ForegroundColor Red
    Write-Host "Please install Python 3.10+ from https://python.org" -ForegroundColor Yellow
    Write-Host "Or run: winget install Python.Python.3.11" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
python -m venv .venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to create virtual environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "Failed to install dependencies" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "=" * 72 -ForegroundColor Green
Write-Host "INSTALLATION COMPLETE!" -ForegroundColor Green
Write-Host "=" * 72 -ForegroundColor Green
Write-Host ""
Write-Host "To run tests:" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "  python -m jax_riscv.test_differentiability"
Write-Host ""
Write-Host "To run gradient search:" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "  python -m jax_riscv.search --workload bert --steps 200"
Write-Host ""
Write-Host "To run Pareto sweep:" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "  python -m jax_riscv.search --workload pareto --pareto-points 20"
Write-Host ""
Write-Host "To compare all workloads:" -ForegroundColor Cyan
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "  python -m jax_riscv.search --workload compare --steps 150"
Write-Host ""
Write-Host "Results will be in the 'results/' directory" -ForegroundColor Cyan
Write-Host "=" * 72 -ForegroundColor Green

Read-Host "Press Enter to exit"