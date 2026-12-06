$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    & '.\.venv\Scripts\python.exe' -m PyInstaller --noconfirm scripts/backend-sidecar.spec
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
    $models = Get-ChildItem -LiteralPath dist/alpr-sidecar -Recurse -File |
        Where-Object { $_.Extension -in '.pt', '.pth', '.onnx', '.ckpt', '.safetensors' }
    if ($models) { throw "Unexpected model files in distribution: $($models.Name)" }
    Write-Host 'Weight-free sidecar runtime ready in dist/alpr-sidecar.'
} finally {
    Pop-Location
}
