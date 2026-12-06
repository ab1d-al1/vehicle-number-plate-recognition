# Development

Use the project interpreter explicitly for every Python command: `.venv\\Scripts\\python.exe`. Start the backend with `.venv\\Scripts\\python.exe -m backend.main --host 127.0.0.1 --port 8000`, then run the frontend from `app/frontend` with `npm.cmd install` and `npm.cmd run dev -- --host 127.0.0.1`. Run tests with `.venv\\Scripts\\python.exe -m pytest -q tests`. Real OCR uses the vendored official PARSeq source checkout in `third_party/parseq` and the local checkpoint without runtime network access.

For genuine UFPR evaluation, supply a local dataset and run `.venv\\Scripts\\python.exe scripts/evaluate_ufpr.py --dataset-dir D:\\path\\to\\UFPR-ALPR --output-dir results\\ufpr_evaluation`. The evaluator refuses to report detection accuracy without matched YOLO ground-truth boxes and reports OCR exact matches separately on ground-truth crops.
