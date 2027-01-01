"""MedSAM (ViT-B) box-prompted segmentation, in-process.

The preprocessing and decoding are those of external/MedSAM/MedSAM_Inference.py, which the
original experiment called once per image:
- the image is resized to 1024 x 1024 (cubic, anti-aliased) and scaled to [0, 1];
- the box is scaled to 1024;
- a single mask is decoded, upsampled to the image size and thresholded at 0.5.

Two speed-ups keep the method unchanged:
1. The model is loaded once. The image embedding is computed once per image and reused for every box.
2. When the three colour channels are identical (all our grayscale images), the cubic resize is done
   on one 2D channel instead of on the 3D (H, W, 3) array. That is about 30x faster. The values are
   the same up to floating-point rounding: on 1 of 8 test images, 88 of 3.1 million resized values
   differ by one grey level.

scripts/check_reproduction.py checks the masks against the original run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage import transform

ROOT = Path(__file__).resolve().parents[1]


def preprocess(img_3c: np.ndarray) -> np.ndarray:
    """H x W x 3 uint8 -> 1024 x 1024 x 3 uint8, as in MedSAM_Inference.py (CPU only)."""
    if np.array_equal(img_3c[..., 0], img_3c[..., 1]) and np.array_equal(img_3c[..., 0], img_3c[..., 2]):
        one = transform.resize(img_3c[..., 0], (1024, 1024), order=3, preserve_range=True,
                               anti_aliasing=True).astype(np.uint8)
        return np.repeat(one[:, :, None], 3, axis=-1)
    return transform.resize(img_3c, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)


class MedSAM:
    def __init__(self, checkpoint: str | Path = ROOT / "checkpoints" / "medsam_vit_b.pth",
                 medsam_dir: str | Path = ROOT / "external" / "MedSAM", device: str | None = None):
        if str(medsam_dir) not in sys.path:
            sys.path.insert(0, str(medsam_dir))
        from segment_anything import sam_model_registry
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed_preprocessed(self, img_1024: np.ndarray) -> torch.Tensor:
        x = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
        tensor = torch.tensor(x).float().permute(2, 0, 1).unsqueeze(0).to(self.device)
        return self.model.image_encoder(tensor)

    def embed(self, img_3c: np.ndarray) -> torch.Tensor:
        """img_3c: H x W x 3 uint8. Returns the (1, 256, 64, 64) image embedding."""
        return self.embed_preprocessed(preprocess(img_3c))

    @torch.no_grad()
    def segment(self, embedding: torch.Tensor, box, height: int, width: int) -> np.ndarray:
        """box: [x1, y1, x2, y2] in pixels. Returns a boolean H x W mask."""
        box_1024 = np.array([[int(v) for v in box]]) / np.array([width, height, width, height]) * 1024
        box_torch = torch.as_tensor(box_1024, dtype=torch.float, device=embedding.device)[:, None, :]
        sparse, dense = self.model.prompt_encoder(points=None, boxes=box_torch, masks=None)
        logits, _ = self.model.mask_decoder(image_embeddings=embedding,
                                            image_pe=self.model.prompt_encoder.get_dense_pe(),
                                            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                            multimask_output=False)
        prob = F.interpolate(torch.sigmoid(logits), size=(height, width), mode="bilinear", align_corners=False)
        return prob.squeeze().cpu().numpy() > 0.5
