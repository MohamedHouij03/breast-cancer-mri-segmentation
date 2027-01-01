"""CV consensus across the acquisition phases (original build_consensus.py logic).

Every proposal of a reference phase is tracked through all phases: in each phase, the
proposal with the highest bounding-box IoU is matched if the IoU is >= 0.3. The most
persistent track is kept (ties: higher mean IoU). It must be matched in at least
`required_votes(P)` phases, and its matched masks are combined by a pixel vote with the same
threshold.

The original experiment had 8 phases and used 6 / 8. Here the threshold is ceil(0.75 * P), which
is 6 for 8 phases and 3 for 4 phases.
"""
from __future__ import annotations

import math

import numpy as np


def box_iou(a, b):
    """Bounding-box IoU, identical to build_consensus.iou (boxes are x1, y1, x2, y2)."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-8)


def required_votes(n_phases: int, fraction: float = 0.75) -> int:
    return max(1, math.ceil(fraction * n_phases - 1e-9))


def cv_consensus(proposals, ref_index: int = 0, min_overlap: float = 0.3, fraction: float = 0.75):
    """proposals: one list per phase of (data, mask) pairs, as returned by candidates.propose.

    Returns (mask or None, info). The mask is None when no proposal is persistent enough or
    when the pixel vote leaves nothing.
    """
    need = required_votes(len(proposals), fraction)
    tracks = []
    for ref, _ in proposals[ref_index]:
        matches = []
        for props in proposals:
            if not props:
                continue
            best = max(props, key=lambda p: box_iou(ref["bbox_xyxy"], p[0]["bbox_xyxy"]))
            overlap = box_iou(ref["bbox_xyxy"], best[0]["bbox_xyxy"])
            if overlap >= min_overlap:
                matches.append((best, overlap))
        tracks.append((ref, matches))
    if not tracks:
        return None, {"reason": "no_reference_proposal", "persistence": 0, "required": need}
    reference, matches = max(tracks, key=lambda t: (len(t[1]), np.mean([m[1] for m in t[1]])))
    info = {"proposal_id_rank": [r for r, _ in proposals[ref_index]].index(reference) + 1,
            "persistence": len(matches), "required": need}
    if len(matches) < need:
        info["reason"] = "not_persistent"
        return None, info
    votes = np.sum(np.stack([m[0][1] for m in matches]), axis=0)
    mask = votes >= need
    if not mask.any():
        info["reason"] = "empty_vote"
        return None, info
    info["reason"] = "ok"
    return mask, info


def box_from_mask(mask: np.ndarray, padding: int = 5):
    """Bounding box of the mask plus padding, exactly as refine_medsam.py builds the prompt."""
    ys, xs = np.nonzero(mask > 0)
    h, w = mask.shape
    return [max(0, int(xs.min()) - padding), max(0, int(ys.min()) - padding),
            min(w, int(xs.max()) + padding + 1), min(h, int(ys.max()) + padding + 1)]
