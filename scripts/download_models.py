"""Verify/download model resources.

Only URLs explicitly added to configs/models.yaml are eligible for download.
The current custom detector checkpoints are local-only by design.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.inference.registry import ModelRegistry

if __name__ == "__main__":
    root=Path(__file__).resolve().parents[1]
    for result in ModelRegistry(root).verify(): print(result)
    print("No download URLs are configured. Add a verified upstream URL and checksum before downloading.")
