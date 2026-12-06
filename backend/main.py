from __future__ import annotations
import logging
import platform
import sys
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from .api.schemas import PredictionResponse
from .inference.pipeline import InferenceEngine
from .inference.utils import decode_image

logging.basicConfig(level=logging.INFO)
logger=logging.getLogger("alpr")
ROOT=Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
engine=InferenceEngine(ROOT)
app=FastAPI(title="Vehicle Number Plate Recognition API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=[
    "http://localhost:1420", "http://127.0.0.1:1420",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://tauri.localhost", "https://tauri.localhost",
], allow_methods=["GET","POST"], allow_headers=["*"])

@app.get("/health")
def health(): return {"status":"ok","service":"alpr-backend"}

@app.get("/models")
def models(): return {"models":engine.registry.info()}

@app.get("/system/device")
def device():
    try:
        import torch
        cuda=bool(torch.cuda.is_available())
        return {"requested_default":"cpu","actual_available_device":"cuda" if cuda else "cpu","cuda_available":cuda}
    except ImportError: return {"requested_default":"cpu","actual_available_device":"cpu","cuda_available":False}

@app.get("/system/info")
def system_info(): return {"python":sys.version,"platform":platform.platform(),"models":engine.registry.info()}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile=File(...), detector: str=Form("yolov8"), device: str=Form("cpu"), confidence_threshold: float|None=Form(None)):
    if detector not in ("yolov8","fasterrcnn","ssd300"): raise HTTPException(400,"Unsupported detector")
    if device not in ("cpu","cuda","auto"): raise HTTPException(400,"device must be cpu, cuda, or auto")
    data=await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB local upload limit")
    try: image=decode_image(data)
    except ValueError as exc: raise HTTPException(400,str(exc)) from exc
    if device == "auto": device="cuda" if device_info().get("cuda_available") else "cpu"
    try:
        result=engine.predict(image,detector,device,confidence_threshold)
        return {"detector":result.detector,"device":result.device,"image_width":result.image_width,"image_height":result.image_height,
                "plate_count":result.plate_count,"detections":[d.__dict__ for d in result.detections],"detection_ms":result.detection_ms,
                "ocr_ms":result.ocr_ms,"total_ms":result.total_ms,"warnings":result.warnings}
    except (FileNotFoundError,RuntimeError,ValueError) as exc:
        logger.exception("prediction failed")
        raise HTTPException(503,str(exc)) from exc

def device_info():
    try:
        import torch
        return {"cuda_available":bool(torch.cuda.is_available())}
    except ImportError: return {"cuda_available":False}

def main():
    import argparse
    import uvicorn
    parser = argparse.ArgumentParser(description="Local ALPR FastAPI backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    # Pass the app object directly so a PyInstaller-frozen executable does not
    # need to re-import the source module from the normal package layout.
    uvicorn.run(app, host=args.host, port=args.port, reload=False)

if __name__ == "__main__":
    main()
