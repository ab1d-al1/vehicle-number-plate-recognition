# Windows desktop build (experimental)

The Windows x64 shell compiled and a local NSIS installer was generated. The sidecar readiness check did not pass. Installation, automatic backend shutdown and offline inference on a clean machine remain unverified. Use the [source application](../README.md#run-locally-on-windows) for verified inference.

For local testing, install Rust/MSVC and WebView2, set up the backend, and build the frontend with `npm.cmd ci` and `npm.cmd run build` in `app/frontend`. From the repository root run `.\scripts\build_backend.ps1`, create `app/desktop/src-tauri/binaries` if absent, and copy `dist/alpr-backend.exe` there as `alpr-backend-x86_64-pc-windows-msvc.exe`. In `app/desktop` run `npm.cmd ci` and `npm.cmd run tauri -- build`. To try the shell, launch `src-tauri/target/release/alpr-desktop.exe` with the sidecar alongside and port 8000 free.

The local installer is written under `src-tauri/target/release/bundle/nsis`. The current PyInstaller recipe embeds the local weights. **Do not redistribute these binaries.** No installer is included in the source release.
