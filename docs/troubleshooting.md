# Troubleshooting

- A 503 from `/predict` means a checkpoint, architecture dependency, or compatible runtime is unavailable; inspect the server log.
- `CUDA` requests fall back to CPU when CUDA is unavailable.
- OCR requires an offline checkout/install of official PARSeq (`strhub`); the API does not use `torch.hub` network access at prediction time.
- If a checkpoint hash fails, restore the original file rather than bypassing verification.
