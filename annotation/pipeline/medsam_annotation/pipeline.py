"""The annotation of one slice position: proposals -> CV consensus -> MedSAM box prompt.

This is the original experiment applied to any slice:
1. Each phase image gets up to 3 candidate proposals (candidates.propose).
2. The CV consensus is built over the phases (consensus.cv_consensus).
3. Its bounding box plus 5 px is the MedSAM prompt on every phase image.

Two reference phases are computed:
- "first" (pre-contrast) is the original choice;
- "last" (late post-contrast, W7 in ACR5) is the one alternative evaluated.

The derived masks are the original ones:
- the MedSAM mask of each phase;
- the MedSAM consensus (pixel vote over phases);
- the CV consensus;
- the hybrid (MedSAM consensus AND CV consensus).

`agreement` is the Dice between the MedSAM consensus and the CV consensus, the quantity the
original experiment reported (0.67 on ACR5_19 slice 13).

The work is split into a CPU part (prepare_slice: proposals, consensus, image resizing), which
can run in worker processes, and a GPU part (finish_slice: MedSAM).
"""
from __future__ import annotations

import numpy as np

from .candidates import propose
from .consensus import box_from_mask, cv_consensus, required_votes
from .medsam import preprocess

REF_MODES = ("first", "last")


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def prepare_slice(gray: list[np.ndarray], rgb: list[np.ndarray], ref_modes=REF_MODES,
                  top_k: int = 3, padding: int = 5) -> dict:
    """CPU part. gray: uint8 H x W per phase (proposals); rgb: H x W x 3 uint8 per phase (MedSAM input)."""
    proposals = [propose(g, top_k)[1] for g in gray]
    P = len(gray)
    modes = {}
    for mode in ref_modes:
        cv, info = cv_consensus(proposals, ref_index=0 if mode == "first" else P - 1)
        modes[mode] = {"info": info} if cv is None else {"info": info, "cv": cv, "box": box_from_mask(cv, padding)}
    need_images = any("box" in m for m in modes.values())
    return {"shape": gray[0].shape, "P": P, "modes": modes,
            "img_1024": [preprocess(x) for x in rgb] if need_images else None}


def finish_slice(prep: dict, medsam) -> dict:
    """GPU part. Returns {mode: {"info"} or {"info", "cv", "box", "medsam" (P, H, W),
    "medsam_consensus", "hybrid", "agreement"}}."""
    H, W = prep["shape"]
    P = prep["P"]
    need = required_votes(P)
    embeddings = [None] * P
    out = {}
    for mode, r in prep["modes"].items():
        if "box" not in r:
            out[mode] = r
            continue
        masks = []
        for p in range(P):
            if embeddings[p] is None:
                embeddings[p] = medsam.embed_preprocessed(prep["img_1024"][p])
            masks.append(medsam.segment(embeddings[p], r["box"], H, W))
        masks = np.stack(masks)
        mc = masks.sum(0) >= need
        out[mode] = {**r, "medsam": masks, "medsam_consensus": mc, "hybrid": mc & r["cv"],
                     "agreement": dice(mc, r["cv"])}
    return out


def annotate_slice(gray, rgb, medsam, ref_modes=REF_MODES, top_k: int = 3, padding: int = 5) -> dict:
    return finish_slice(prepare_slice(gray, rgb, ref_modes, top_k, padding), medsam)
