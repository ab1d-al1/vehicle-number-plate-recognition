# Demo Examples

This directory contains demonstration materials for the Vehicle Number Plate Detection and Recognition project.

## Image Source

All demonstration images added here are independently obtained or captured images that we have permission to publish.

No UFPR-ALPR dataset images or annotations are included.

## Purpose

After [starting the local app](../README.md#run-locally-on-windows), upload each image on the Recognition page. Or, from the repository root in PowerShell:

```powershell
foreach ($name in 'vehicle_01.png','vehicle_02.png','vehicle_03.png') {
    $json = curl.exe -fsS http://127.0.0.1:8000/predict -F "file=@examples/demo/$name;type=image/png" -F "detector=ssd300" -F "device=cpu" -F "confidence_threshold=0.50"
    if ($LASTEXITCODE -ne 0) { throw "Prediction failed: $name" }
    $r = $json | ConvertFrom-Json
    [pscustomobject]@{ Image=$name; Plates=$r.plate_count; Text=($r.detections.text -join ', ') }
}
```

| Image | Observed SSD300 + PARSeq result |
|---|---|
| [Vehicle 01](demo/vehicle_01.png) | No detections |
| [Vehicle 02](demo/vehicle_02.png) | One crop; predicted text **X5**, detection confidence **0.8424** |
| [Vehicle 03](demo/vehicle_03.png) | No detections |

These are measured CPU predictions, not ground truth. Change the detector field to `yolov8` or `fasterrcnn` to compare models.

The examples demonstrate:

- Vehicle image input
- License plate detection
- Bounding-box localization
- Number plate text recognition
- Model output visualization

## Privacy

Use only images that are legally permitted for public demonstration.
Avoid publishing identifiable vehicle information without appropriate authorization.
