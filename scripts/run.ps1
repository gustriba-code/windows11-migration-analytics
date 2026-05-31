# scripts/run.ps1
param(
    [string] = "setup"
)

switch () {
    "setup" {
        Write-Host "Configurando entorno..." -ForegroundColor Cyan
        python -m venv venv
        .\venv\Scripts\Activate.ps1
        pip install -r requirements.txt
        Copy-Item .env.example .env
        Write-Host "✅ Entorno listo" -ForegroundColor Green
    }
    "run" {
        Write-Host "Ejecutando pipeline..." -ForegroundColor Cyan
        .\venv\Scripts\Activate.ps1
        python scripts/python/main.py
    }
    "test" {
        Write-Host "Ejecutando tests..." -ForegroundColor Cyan
        .\venv\Scripts\Activate.ps1
        pytest tests/ -v --cov=scripts/python
    }
    default {
        Write-Host "Comandos disponibles: setup, run, test" -ForegroundColor Yellow
    }
}
