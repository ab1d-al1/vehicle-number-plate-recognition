from __future__ import annotations
from pathlib import Path
import hashlib
import os
import yaml

from .detectors import YOLODetector, TorchVisionDetector
from .ocr import ParseqOCR

class ModelRegistry:
    def __init__(self, root: Path):
        self.root = root
        self.weight_dir = Path(os.environ.get("ALPR_WEIGHTS_DIR", root / "weights"))
        data = yaml.safe_load((root / "configs/models.yaml").read_text(encoding="utf-8"))
        self.models = data["models"]
        self.instances = {}

    def info(self) -> list[dict]:
        output=[]
        for key, cfg in self.models.items():
            path=self.weight_dir / Path(cfg["checkpoint"]).relative_to("weights")
            output.append({"id":key, "display_name":cfg["display_name"], "architecture":cfg["architecture"],
                           "checkpoint":str(path), "available":path.is_file(),
                           "size_bytes":path.stat().st_size if path.is_file() else None,
                           "sha256":cfg.get("sha256")})
        return output

    def get(self, name: str, device: str):
        if name not in self.models: raise ValueError(f"Unknown model: {name}")
        key=(name,device)
        if key in self.instances: return self.instances[key]
        config = self.models[name]
        path = self.weight_dir / Path(config["checkpoint"]).relative_to("weights")
        if os.environ.get("ALPR_WEIGHTS_DIR") and path.is_file():
            with path.open("rb") as checkpoint:
                digest = hashlib.file_digest(checkpoint, "sha256").hexdigest().upper()
            if digest != config["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
        if name == "yolov8": instance=YOLODetector(path,device)
        elif name in ("fasterrcnn", "ssd300"): instance=TorchVisionDetector(path,device,name)
        else: instance=ParseqOCR(path,device)
        self.instances[key]=instance
        return instance

    def verify(self) -> list[dict]:
        results=[]
        for key,cfg in self.models.items():
            path=self.weight_dir / Path(cfg["checkpoint"]).relative_to("weights")
            digest=hashlib.sha256(path.read_bytes()).hexdigest().upper() if path.is_file() else None
            results.append({"id":key,"path":str(path),"exists":path.is_file(),"expected_sha256":cfg.get("sha256"),"actual_sha256":digest,"valid":bool(digest and digest == cfg.get("sha256"))})
        return results
