# Tauri desktop integration

The desktop shell is intentionally kept separate from the research and backend code. The target is Tauri v2 with a Python sidecar created by PyInstaller. Build the sidecar with `scripts/build_backend.ps1`, copy the resulting executable to `src-tauri/binaries/alpr-backend-x86_64-pc-windows-msvc.exe`, then run `npm.cmd run tauri -- build`. Rust/Cargo are required to build the installer; the current repository records whether that command was verified in `IMPLEMENTATION_PLAN.md`.
