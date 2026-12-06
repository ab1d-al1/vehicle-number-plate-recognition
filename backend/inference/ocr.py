from __future__ import annotations

from pathlib import Path
from typing import Any

class ParseqOCR:
    def __init__(self, checkpoint: Path, device: str):
        self.checkpoint, self.device, self.model, self.transform = checkpoint, device, None, None

    def load(self) -> None:
        if not self.checkpoint.is_file(): raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint}")
        try:
            import sys
            import torch
            source_root = Path(__file__).resolve().parents[2] / "third_party" / "parseq"
            if source_root.is_dir() and str(source_root) not in sys.path:
                sys.path.insert(0, str(source_root))
            from strhub.data.module import SceneTextDataModule
            from strhub.models.parseq.system import PARSeq
        except ImportError as exc:
            raise RuntimeError("PARSeq runtime is unavailable. Install the official baudm/parseq package.") from exc
        # These values are the official PARSeq 94-character configuration.
        # The checkpoint is a bare Model state dict, so it is attached to the
        # Lightning system under the `model.` prefix expected by the source.
        system = PARSeq(
            charset_train='0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~',
            charset_test="0123456789abcdefghijklmnopqrstuvwxyz",
            max_label_length=25, batch_size=1, lr=7e-4, warmup_pct=0.075,
            weight_decay=0.0, img_size=(32, 128), patch_size=(4, 8),
            embed_dim=384, enc_num_heads=6, enc_mlp_ratio=4, enc_depth=12,
            dec_num_heads=12, dec_mlp_ratio=4, dec_depth=1, perm_num=6,
            perm_forward=True, perm_mirrored=True, decode_ar=True,
            refine_iters=1, dropout=0.1,
        )
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint.get("model_state", checkpoint))) if isinstance(checkpoint, dict) else checkpoint
        clean = {"model." + k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
        result = system.load_state_dict(clean, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"PARSeq checkpoint architecture mismatch: missing={result.missing_keys[:3]}, unexpected={result.unexpected_keys[:3]}")
        self.model = system.to(self.device).eval()
        self.transform = SceneTextDataModule.get_transform(self.model.hparams.img_size)

    def recognize(self, crop: Any) -> tuple[str, float | None]:
        if self.model is None: self.load()
        import torch
        tensor = self.transform(crop).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = logits.float().softmax(-1)
            decoded = self.model.tokenizer.decode(probabilities)
        labels = decoded[0] if isinstance(decoded, tuple) else decoded
        text = labels[0] if isinstance(labels, (list, tuple)) else labels
        # PARSeq's public decode API does not expose calibrated sequence confidence.
        return str(text).strip().upper(), None
