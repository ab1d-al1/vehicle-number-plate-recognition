# Architecture

The application is local-first: a React/Vite UI calls a localhost FastAPI service, which lazily loads one detector and the official PARSeq OCR model. TorchVision detectors share a standardized result schema with Ultralytics YOLO. Images are decoded in memory and are not persisted.
