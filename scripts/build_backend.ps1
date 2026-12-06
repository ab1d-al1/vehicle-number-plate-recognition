$ErrorActionPreference = 'Stop'
& '.\.venv\Scripts\python.exe' -m pip install pyinstaller
& '.\.venv\Scripts\python.exe' -m PyInstaller --clean --noconfirm scripts/backend-sidecar.spec
Write-Host 'Sidecar output is in dist/. Copy the executable to app/desktop/src-tauri/binaries/alpr-backend-x86_64-pc-windows-msvc.exe before tauri build.'
