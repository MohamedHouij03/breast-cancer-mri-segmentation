"""MAMA-MIA cases rendered like the ACR5 screenshots (for validation against expert masks).

- **Orientation.** Volumes are reoriented to RAS and sliced along the acquisition axis (the
  thickest spacing): axial or sagittal. Rows follow the anterior axis, with the chest at the top and
  the breast pointing down, as in the screenshots. Coronal acquisitions are not supported.
- **Display window.** Each phase gets its own window [0, WW], with WW = 99.9th percentile of the
  tissue x 255 / 200, then 8-bit clipping. In the ACR5 JPGs the 99.9th percentile of tissue sits
  at about 200 / 255.
- **Pixel size.** Slices are resampled in-plane to 0.8 mm pixels. Metrics are computed back at
  the native resolution.

The expert mask is read only for scoring; it is never an input of the pipeline.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np


class MamaMiaCase:
    def __init__(self, case_id: str, root: str | Path, px_mm: float = 0.8):
        root = Path(root)
        self.case_id = case_id
        paths = sorted((root / "images").glob(f"{case_id}_[0-9][0-9][0-9][0-9].nii*"))
        if len(paths) < 2:
            raise FileNotFoundError(f"{case_id}: fewer than 2 DCE phases")
        ref = nib.as_closest_canonical(nib.load(paths[0]))
        zooms = [float(z) for z in ref.header.get_zooms()[:3]]
        ax = int(np.argmax(zooms))
        if ax == 1:
            raise NotImplementedError(f"{case_id}: coronal acquisition")
        self.order = (2, 1, 0) if ax == 2 else (0, 1, 2)       # -> (slice, row = A, col)
        self.slice_axis = "axial" if ax == 2 else "sagittal"
        other = 0 if ax == 2 else 2
        self.native_spacing = (zooms[ax], zooms[1], zooms[other])
        shape = tuple(ref.shape[:3])
        H, W = shape[self.order[1]], shape[self.order[2]]
        self.native_hw = (H, W)
        h = max(int(round(H * zooms[1] / px_mm)), 8)
        w = max(int(round(W * zooms[other] / px_mm)), 8)
        self.hw = (h, w)
        frames = []
        for p in paths:
            im = nib.as_closest_canonical(nib.load(p))
            if im.shape[:3] != shape or not np.allclose(im.affine, ref.affine, atol=1e-3):
                raise ValueError(f"{p.name}: geometry differs from the first phase")
            v = np.transpose(im.get_fdata(dtype=np.float32), self.order)
            ww = float(np.percentile(v[v > 0], 99.9)) * 255.0 / 200.0
            v = np.round(np.clip(v / ww * 255.0, 0, 255))
            interp = cv2.INTER_AREA if h < H else cv2.INTER_LINEAR
            frames.append(np.stack([cv2.resize(s, (w, h), interpolation=interp) for s in v]).round().astype(np.uint8))
            del v
        self.images = np.stack(frames)                          # (P, Z, h, w) uint8
        mp = root / "masks" / f"{case_id}.nii.gz"
        m = nib.as_closest_canonical(nib.load(mp))
        if m.shape[:3] != shape or not np.allclose(m.affine, ref.affine, atol=1e-3):
            raise ValueError(f"{case_id}: mask geometry differs from the images")
        self.gt_native = np.transpose(np.asarray(m.dataobj) > 0, self.order)   # (Z, H, W) bool

    @property
    def n_phases(self):
        return self.images.shape[0]

    @property
    def n_slices(self):
        return self.images.shape[1]

    def to_native(self, zhw: np.ndarray) -> np.ndarray:
        H, W = self.native_hw
        if zhw.shape[1:] == (H, W):
            return zhw.astype(bool)
        return np.stack([cv2.resize(s.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5 for s in zhw])


def list_cases(root: str | Path) -> list[str]:
    return sorted({re.sub(r"_\d{4}\.nii(\.gz)?$", "", p.name) for p in (Path(root) / "images").glob("*_0000.nii*")})
