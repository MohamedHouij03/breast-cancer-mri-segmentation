"""Visual QC sheets for the ACR5 dataset (local only: the sheets contain patient images).

    python scripts/make_sheets.py ../annotated_dataset --before results/audit/before/masks_before.npz \
        --changes results/audit/after/before_after_slices.csv

Writes:
- overlays/_summary/<patient>_p<k>.png: every slice position (rows, 10 per page) x every phase W0-W7
  (columns). The mask contour is green. Under the label, the first tile of a row gives the slice's
  review priority and status (empty slices: the empty reason).
- qc/before_after/<patient>_p<k>.png (with --before): the latest phase of each slice, in 5 columns. The
  previous mask is red, the new one green. Each tile names the change:
  - kept: Dice(old, new) >= 0.5;
  - reshaped: the masks overlap with Dice < 0.5;
  - moved: both masks are non-empty but do not overlap;
  - added, removed, empty.
- --changes: the same change per slice as CSV (no images).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_annotation.paths import inside_annotation  # noqa: E402

TILE = 180
ROWS_PER_PAGE = 10


def tile(gray, masks_colors, label="", flag=""):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for m, col in masks_colors:
        if m is not None and m.any():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(bgr, cs, -1, col, 1)
    s = TILE / max(bgr.shape[:2])
    bgr = cv2.resize(bgr, (int(bgr.shape[1] * s), int(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((TILE, TILE, 3), np.uint8)
    canvas[:bgr.shape[0], :bgr.shape[1]] = bgr
    if label:
        cv2.putText(canvas, label, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    if flag:
        cv2.putText(canvas, flag, (3, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 160, 255), 1)
    return canvas


def grid(tiles, cols):
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    out = np.zeros((len(rows) * TILE, cols * TILE, 3), np.uint8)
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            out[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
    return out


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 0


PRIORITY = {"high": 2, "medium": 1, "low": 0}


def change(old, new):
    """Change of a slice's mask between the previous and the current dataset."""
    o, n = old is not None and old.any(), new is not None and new.any()
    if not o and not n:
        return "empty"
    if not o:
        return "added"
    if not n:
        return "removed"
    inter = (old & new).sum()
    if inter == 0:
        return "moved"
    return "kept" if 2 * inter / (old.sum() + new.sum()) >= 0.5 else "reshaped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--before", type=Path, help="masks_before.npz of scripts/audit_acr5.py's first run")
    ap.add_argument("--changes", type=Path, help="CSV of the per-slice changes")
    args = ap.parse_args()
    ds = inside_annotation(args.dataset)
    args.before = inside_annotation(args.before) if args.before else None
    args.changes = inside_annotation(args.changes) if args.changes else None
    ann = pd.read_csv(ds / "annotations.csv")
    has_flags = "review_priority" in ann and ann.review_priority.notna().any()
    if has_flags:
        rank = ann.review_priority.map(PRIORITY)
        worst = rank.groupby([ann.patient, ann.slice]).transform("max")
        ann["slice_priority"] = worst.map({v: k for k, v in PRIORITY.items()})
    (ds / "overlays" / "_summary").mkdir(parents=True, exist_ok=True)
    for old in (ds / "overlays" / "_summary").glob("*.png"):
        old.unlink()
    phases = sorted(ann.phase.unique())
    for patient, g in ann.groupby("patient"):
        slices = sorted(g.slice.unique())
        for page, k in enumerate(range(0, len(slices), ROWS_PER_PAGE), 1):
            tiles = []
            for z in slices[k:k + ROWS_PER_PAGE]:
                gz = g[g.slice == z].set_index("phase")
                first = gz.iloc[0]
                note = ""
                if has_flags:
                    note = first.slice_priority.upper() + " "
                note += first.status if first.status == "lesion_mask" else str(first.empty_reason) if "status" in gz else ""
                for ph in phases:
                    if ph not in gz.index:
                        tiles.append(tile(np.zeros((TILE, TILE), np.uint8), [], f"s{z} {ph} missing"))
                        continue
                    r = gz.loc[ph]
                    gray = cv2.imread(str(ds / r.image_file), cv2.IMREAD_GRAYSCALE)
                    tiles.append(tile(gray, [(read_mask(ds / r.mask_file), (0, 255, 0))], f"s{z} {ph}",
                                      note if ph == phases[0] else ""))
            cv2.imwrite(str(ds / "overlays" / "_summary" / f"{patient}_p{page}.png"), grid(tiles, len(phases)))
    if args.before:
        old = np.load(args.before)
        shapes = json.loads(str(old["shapes"]))
        out = ds / "qc" / "before_after"
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.png"):
            f.unlink()
        rows = []
        for patient, g in ann.groupby("patient"):
            tiles = []
            for z in sorted(g.slice.unique()):
                gz = g[g.slice == z]
                r = gz.sort_values("phase").iloc[-1]
                stems = [Path(f).stem for f in gz.image_file]
                m_old = np.any([np.unpackbits(old[st])[: int(np.prod(shapes[st]))].reshape(shapes[st]).astype(bool)
                                for st in stems if st in old], axis=0) if any(st in old for st in stems) else None
                m_new = np.any([read_mask(ds / f) for f in gz.mask_file], axis=0)
                ch = change(m_old, m_new)
                rows.append({"patient": patient, "slice": z, "change": ch,
                             "old_area": int(m_old.sum()) if m_old is not None else 0, "new_area": int(m_new.sum()),
                             "status": r.get("status", ""), "empty_reason": r.get("empty_reason", ""),
                             "slice_priority": r.get("slice_priority", "")})
                gray = cv2.imread(str(ds / r.image_file), cv2.IMREAD_GRAYSCALE)
                tiles.append(tile(gray, [(m_old, (0, 0, 255)), (m_new, (0, 255, 0))], f"s{z} {r.phase}", ch))
            for page, k in enumerate(range(0, len(tiles), 50), 1):
                cv2.imwrite(str(out / f"{patient}_p{page}.png"), grid(tiles[k:k + 50], 5))
        if args.changes:
            args.changes.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(args.changes, index=False)
            print(pd.DataFrame(rows).change.value_counts().to_string())
    print("sheets written to", ds / "overlays" / "_summary", "and", ds / "qc" / "before_after" if args.before else "")


if __name__ == "__main__":
    main()
