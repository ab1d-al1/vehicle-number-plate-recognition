from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.inference.registry import ModelRegistry

if __name__ == "__main__":
    root=Path(__file__).resolve().parents[1]
    results=ModelRegistry(root).verify()
    print(json.dumps(results,indent=2))
    raise SystemExit(0 if all(r["valid"] for r in results) else 1)
