from pathlib import Path
from backend.inference.registry import ModelRegistry

def test_registry_and_checkpoints():
    root=Path(__file__).resolve().parents[2]; registry=ModelRegistry(root); results=registry.verify()
    assert {r["id"] for r in results}=={"yolov8","fasterrcnn","ssd300","parseq"}
    assert all(r["exists"] and r["valid"] for r in results)
