# Windows desktop installation

The Windows x64 build contains the React UI, the Tauri executable and a PyInstaller runtime. The model files are separate. Installing the app does not install Python, Node.js, Rust or Docker. Windows needs WebView2; if it is missing, set it up before going offline.

## Import local checkpoints

Launch the app once to create the model folders, then close it. In Explorer, open `%LOCALAPPDATA%\com.vehicleplate.alprstudio\weights` and copy your authorized checkpoints into this layout:

```text
weights/
  detectors/yolov8_best.pt
  detectors/fasterrcnn_plate_best.pth
  detectors/ssd300_plate_best.pth
  ocr/parseq-bb5792a6.pt
```

Alternatively set `ALPR_WEIGHTS_DIR` to an absolute path to an existing **weights** directory before launching. The registry checks the expected SHA-256 on first use. A file with the right name but the wrong contents is not a valid import. See the [model registry](../configs/models.yaml) for the expected hashes.

Restart ALPR Studio, open Recognition, choose SSD300 and CPU, and upload [vehicle 02](../examples/demo/vehicle_02.png). See the [example results](../examples/README.md). No dataset or network model download is needed.

## Build locally

From a recursive checkout, set up the [source dependencies](../README.md#run-locally-on-windows), Windows Rust/MSVC, WebView2 and Node.js. In PowerShell from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install PyInstaller==6.22.3
.\scripts\build_backend.ps1
npm.cmd --prefix app/frontend ci
npm.cmd --prefix app/frontend run build
npm.cmd --prefix app/desktop ci
Push-Location app/desktop
npm.cmd run tauri -- build
Pop-Location
```

Tauri bundles the complete directory produced by PyInstaller. Do not copy an old single-file sidecar into the installer. NSIS writes the installer to `app/desktop/src-tauri/target/release/bundle/nsis`. Builds are local; no installer or weights are published.

## Startup diagnostics

The shell starts its own backend on a free loopback port and waits for the service's health response. Check the newest `backend-*.log` under `%LOCALAPPDATA%\com.vehicleplate.alprstudio` for the Python traceback, port and request status. Closing the desktop app terminates its managed backend.
