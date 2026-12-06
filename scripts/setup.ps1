param([switch]$WithFrontend)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path '.venv\Scripts\python.exe')) { py -3.12 -m venv .venv }
& '.venv\Scripts\python.exe' -m pip install --upgrade pip
& '.venv\Scripts\python.exe' -m pip install -r requirements-dev.txt
& '.venv\Scripts\python.exe' scripts/verify_models.py
if ($WithFrontend) { Set-Location app/frontend; npm install; npm run build }
Write-Host 'Setup complete. Start the API with: .venv\Scripts\python.exe -m backend.main'
