"""Lesion tracking across phases and neighbouring slices (2026-12-29 audit round).

The original pipeline decides every slice on its own:
- it keeps the reference-phase proposal that persists in the most phases (`consensus.cv_consensus`);
- it never uses the proposals' lesion-likeness score;
- it never looks at the neighbouring slices.

This module keeps the same proposals, phase tracking and pixel vote. It adds one volume-level step:
1. `slice_candidates`: every reference-phase proposal tracked through the phases (bbox IoU >= 0.3)
   that is persistent (>= ceil(0.75 P) phases) becomes a candidate. Its mask is the same pixel vote
   as before; its score is the mean rank score of its matched proposals.
2. `best_chains`: candidates of neighbouring slices are linked when their masks overlap
   (intersection / smaller area >= `link`). A gap of one slice is allowed.
   - Each candidate weighs (node value - `offset`). The node value is the rank score, or the rank
     score x the enhancement ratio (`node="score_enh"`).
   - The chain with the largest total weight is the lesion track (dynamic programming over the
     slices).
   - Further chains are kept only if their weight is at least `secondary` x the best one.
3. A slice that no chain covers gets no mask. That means "not found", never "confirmed lesion-free".

`baseline_choice` reproduces `consensus.cv_consensus` exactly, so the before/after comparison uses the
same proposals.
"""
from __future__ import annotations

import numpy as np

from .consensus import box_iou, required_votes

MAX_GAP = 5   # largest number of slices a chain may skip (the configs use 1)


def slice_candidates(proposals, ref_index, min_overlap=0.3, fraction=0.75, top_k=3):
    """proposals: one list per phase of (data, mask) pairs (rank order, as from candidates.propose).

    Returns (candidates, baseline) where baseline is the index of the original choice in candidates, or None.
    """
    P = len(proposals)
    need = required_votes(P, fraction)
    props = [pp[:top_k] for pp in proposals]
    tracks = []
    for ref, ref_mask in props[ref_index]:
        matches = []
        for pp in props:
            if not pp:
                continue
            best = max(pp, key=lambda q: box_iou(ref["bbox_xyxy"], q[0]["bbox_xyxy"]))
            ov = box_iou(ref["bbox_xyxy"], best[0]["bbox_xyxy"])
            if ov >= min_overlap:
                matches.append((best, ov))
        tracks.append((ref, matches))
    cands, base = [], None
    if tracks:
        b_ref = max(tracks, key=lambda t: (len(t[1]), np.mean([m[1] for m in t[1]])))[0]
    for ref, matches in tracks:
        if len(matches) < need:
            continue
        mask = np.sum(np.stack([m[0][1] for m in matches]), axis=0) >= need
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        cands.append({"crop": mask[y1:y2, x1:x2], "bbox": [x1, y1, x2, y2], "area": int(mask.sum()),
                      "persistence": len(matches), "mean_iou": float(np.mean([m[1] for m in matches])),
                      "score": float(np.mean([m[0][0]["proposal_rank_score"] for m in matches])),
                      "ref_rank": [r for r, _ in props[ref_index]].index(ref) + 1,
                      "enh": enhancement(ref)})
        if ref is b_ref:
            base = len(cands) - 1
    return cands, base


def pool_candidates(proposals, mode="first", fraction=0.75, top_k=3):
    """Candidates of a slice for a reference mode (2026-12-29 audit round).

    mode: "first" (phase W0), "last" (latest phase) or "both" (the candidates of both reference phases;
    a last-phase candidate that overlaps a first-phase one by >= 50 % of the smaller mask is a duplicate).
    fraction: share of the phases a candidate must persist in (0.75 originally).
    Returns (candidates, baseline index); the baseline index is None for "both".
    """
    P = len(proposals)
    if mode != "both":
        return slice_candidates(proposals, 0 if mode == "first" else P - 1, fraction=fraction, top_k=top_k)
    out = list(slice_candidates(proposals, 0, fraction=fraction, top_k=top_k)[0])
    for c in slice_candidates(proposals, P - 1, fraction=fraction, top_k=top_k)[0]:
        if all(_overlap(c, x) < 0.5 for x in out):
            out.append(c)
    return out, None


def full_mask(c, hw):
    """Candidate mask at full slice size."""
    m = np.zeros(hw, bool)
    x1, y1, x2, y2 = c["bbox"]
    m[y1:y2, x1:x2] = c["crop"]
    return m


def _window(c, x1, y1, x2, y2):
    return c["crop"][y1 - c["bbox"][1]:y2 - c["bbox"][1], x1 - c["bbox"][0]:x2 - c["bbox"][0]]


def enhancement(data):
    """Mean post-contrast / pre-contrast lesion-to-tissue ratio of a proposal (phase 0 = pre-contrast).

    data["inten"][q] is the mean signal inside the proposal in phase q. data["tissue"][q] is the median
    signal of the breast ROI in phase q. Returns nan when unavailable.
    """
    if "inten" not in data or len(data["inten"]) < 2:
        return float("nan")
    r = np.asarray(data["inten"], float) / np.maximum(np.asarray(data["tissue"], float), 1.0)
    return float(np.mean(r[1:]) / max(r[0], 1e-3))


def add_intensities(stack, proposals, roi):
    """Attach per-phase mean signal (inside each proposal) and ROI tissue median to each proposal's data."""
    tissue = [float(np.median(im[roi])) if roi.any() else 0.0 for im in stack]
    for pp in proposals:
        for data, mask in pp:
            data["inten"] = [float(im[mask].mean()) for im in stack]
            data["tissue"] = tissue
    return proposals


def _overlap(a, b):
    """Intersection over the smaller mask."""
    x1, y1 = max(a["bbox"][0], b["bbox"][0]), max(a["bbox"][1], b["bbox"][1])
    x2, y2 = min(a["bbox"][2], b["bbox"][2]), min(a["bbox"][3], b["bbox"][3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = np.count_nonzero(_window(a, x1, y1, x2, y2) & _window(b, x1, y1, x2, y2))
    return inter / max(1, min(a["area"], b["area"]))


def node_value(c, node="score"):
    """Weight of a candidate in a chain: its rank score, or rank score x enhancement ratio (clipped to 0.5-3)."""
    if node == "score":
        return c["score"]
    e = c.get("enh", float("nan"))
    return c["score"] * (1.0 if np.isnan(e) else min(max(e, 0.5), 3.0))


def track_chains(cands_per_slice, offset=0.4, link=0.3, max_gap=1, secondary=0.0, min_len=1, node="score"):
    """Lesion tracks through the volume.

    Returns a list of chains, best first. Each chain is {"nodes": [(slice, candidate index), ...] in slice
    order, "weight": total weight}. max_gap comes from the config: a whole number from 0 to MAX_GAP.
    """
    if not 0 <= max_gap <= MAX_GAP or max_gap != int(max_gap):
        raise ValueError(f"max_gap must be a whole number of slices from 0 to {MAX_GAP}, got {max_gap!r}")
    Z = len(cands_per_slice)
    used = set()
    chains = []
    best_w = None
    while True:
        score, back = {}, {}
        for z in range(Z):
            for j, c in enumerate(cands_per_slice[z]):
                if (z, j) in used:
                    continue
                w = node_value(c, node) - offset
                s, b = w, None
                for dz in range(1, int(max_gap) + 2):
                    zp = z - dz
                    if zp < 0:
                        break
                    for jp, cp in enumerate(cands_per_slice[zp]):
                        if (zp, jp) in score and score[(zp, jp)] + w > s and _overlap(c, cp) >= link:
                            s, b = score[(zp, jp)] + w, (zp, jp)
                score[(z, j)], back[(z, j)] = s, b
        if not score:
            break
        end = max(score, key=score.get)
        w = score[end]
        if w <= 0:                                   # no chain is worth more than its offsets
            break
        if best_w is None:
            best_w = w
        elif w < secondary * best_w:
            break
        path, at = [], end
        while at is not None:
            path.append(at)
            at = back[at]
        path.reverse()
        if not chains or len(path) >= min_len:
            chains.append({"nodes": path, "weight": float(w)})
        # a chain blocks its own nodes and every candidate overlapping them in the same slice
        for z, j in path:
            for jj, cc in enumerate(cands_per_slice[z]):
                if jj == j or _overlap(cc, cands_per_slice[z][j]) > 0:
                    used.add((z, jj))
        if secondary <= 0:
            break
    return chains


def best_chains(cands_per_slice, offset=0.4, link=0.3, max_gap=1, secondary=0.0, min_len=1, node="score"):
    """{slice index: candidate index} for the slices covered by the chosen chains."""
    chosen = {}
    for ch in track_chains(cands_per_slice, offset, link, max_gap, secondary, min_len, node):
        for z, j in ch["nodes"]:
            chosen.setdefault(z, j)
    return chosen


def chain_gaps(chains):
    """Slices skipped inside a chain (a linked pair two slices apart): likely missed lesion slices."""
    return sorted({z + 1 for ch in chains for (z, _), (z2, _) in zip(ch["nodes"], ch["nodes"][1:]) if z2 - z == 2})
