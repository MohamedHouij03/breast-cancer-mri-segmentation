"""Load a trained checkpoint and segment one grayscale MRI slice.

The preprocessing is the one used in training (training/BreastCancer_Training_Clean.ipynb, sections 3 and 12):
grayscale image -> area resize to the checkpoint's input size -> / 255 -> per-image z-score
-> U-Net -> sigmoid -> linear resize of the probability map back to the original size -> threshold.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from unet import UNet

ARCH_NAMES = {"unet": "U-Net", "attention_unet": "Attention U-Net"}


@dataclass(frozen=True)
class ModelSettings:
    arch: str
    base_channels: int
    dropout: float
    height: int
    width: int
    normalization: str
    threshold: float
    name: str
    title: str
    loss: str | None
    epoch: int | None


def _settings_from_checkpoint(ckpt: dict) -> tuple[dict, ModelSettings]:
    """Reads a best.pt exported by the training notebook (weights plus the settings needed to use them)."""
    if "optimizer" in ckpt:
        raise ValueError("this is a training checkpoint (last.pt), used only to resume training: use best.pt")
    if "state_dict" not in ckpt:
        raise ValueError("unrecognized checkpoint: expected a best.pt exported by the training notebook")
    arch = ckpt.get("arch")
    if arch not in ARCH_NAMES:
        raise ValueError(f"unsupported architecture: {arch!r}")
    title = str(ckpt.get("title") or ARCH_NAMES[arch])
    epoch = ckpt.get("epoch")
    return ckpt["state_dict"], ModelSettings(
        arch=arch,
        base_channels=int(ckpt.get("base_channels", 32)),
        dropout=float(ckpt.get("dropout", 0.0)),
        height=int(ckpt["img_h"]),
        width=int(ckpt["img_w"]),
        normalization=str(ckpt.get("normalization", "zscore")),
        threshold=float(ckpt.get("threshold", 0.5)),
        name=title.split(" - ", 1)[-1],          # "Experiment 1 - U-Net" -> "U-Net"
        title=title,
        loss=ckpt.get("loss"),
        epoch=int(epoch) if epoch is not None else None,
    )


class Segmenter:
    def __init__(self, checkpoint_path: Path, device: str | None = None):
        # weights_only=True: never execute code stored in a checkpoint file
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state, self.settings = _settings_from_checkpoint(ckpt)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = self.settings
        self.model = UNet(base=s.base_channels, dropout=s.dropout, attention=s.arch == "attention_unet")
        self.model.load_state_dict(state, strict=True)   # strict: every layer must match, or loading fails
        self.model.to(self.device).eval()                # evaluation mode: dropout off, batch-norm statistics fixed
        self.name = s.name
        self._lock = threading.Lock()                    # one image at a time, even with several browser tabs
        self.predict(np.zeros((s.height, s.width), np.uint8))   # warm-up, so the first real request is fast

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.settings.normalization == "zscore":
            return (x - x.mean()) / (x.std() + 1e-6)
        return (x - x.min()) / (x.max() - x.min() + 1e-6)

    def predict(self, gray: np.ndarray) -> np.ndarray:
        """gray: uint8 array (H, W). Returns a boolean mask of the same size."""
        h, w = gray.shape
        s = self.settings
        x = cv2.resize(gray, (s.width, s.height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = self._normalize(x).astype(np.float32)
        with self._lock, torch.inference_mode():
            logits = self.model(torch.from_numpy(x)[None, None].to(self.device))
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return prob >= s.threshold


def load_segmenter(checkpoint_path: Path) -> Segmenter:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"no model file at {checkpoint_path}")
    return Segmenter(checkpoint_path)
