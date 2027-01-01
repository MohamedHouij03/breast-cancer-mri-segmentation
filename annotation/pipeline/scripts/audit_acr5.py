"""Automatic quality audit of every ACR5 annotation (no expert reference exists for ACR5).

    python scripts/audit_acr5.py ../annotated_dataset --out results/audit/before

Checks, per image, slice and patient:
- **mask shape:** area, number of connected components (`fragmented`), and the share of the mask in
  the outer 4 px of the breast (`skin_edge`). The breast is found from the image with the same tissue
  threshold as the candidates.
- **contrast:** mean signal inside the mask minus the mean signal of a 6 px ring around it
  (`low_contrast` if <= 0).
- **phase consistency:** mean pairwise Dice between the masks of one slice position
  (`phase_inconsistent` if < 0.8).
- **sequence**, using the per-slice union of the phase masks:
  - `isolated`: a positive slice with both neighbours empty;
  - `jump`: the centroid moves more than 0.15 x the image width, or the masks do not overlap, between
    two consecutive positive slices;
  - `area_jump`: the area ratio between consecutive positive slices exceeds 4;
  - `gap`: an empty slice between two positive slices whose masks overlap, so a likely missed lesion
    slice;
  - `runs`: the number of separate positive runs of the patient.
- **suspicious empty:** an empty slice next to a positive slice, or where a consensus was found but
  filtered out.

Outputs: image_audit.csv, slice_audit.csv, patient_audit.csv and summary.json in --out.

With --write-flags, the flags are also written into the dataset's annotations.csv:
- `review_flags`: the audit flags, plus the method's own:
  - `track_gap`, `low_agreement`, `empty_output`: from `empty_reason`;
  - `track_edge`: the first or last slice of a track;
  - `secondary_track`: chain rank >= 2;
  - `phases_missing`: fewer than 8 phases.
- `review_priority`:
  - high: a mask with jump / isolated / area_jump / fragmented / skin_edge / low_contrast, or an empty
    slice that is a likely missed lesion slice (gap, track_gap, low_agreement, empty_output);
  - medium: a mask at a track edge, on a secondary track or with missing phases, or an empty slice
    next to a positive one;
  - low: everything else.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_annotation.paths import inside_annotation  # noqa: E402


def breast_mask(gray):
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2)
    m = ndi.binary_fill_holes(cv2.morphologyEx((smooth > 12).astype(np.uint8), cv2.MORPH_CLOSE,
                                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0)
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return m


def image_metrics(gray, mask):
    area = int(mask.sum())
    if area == 0:
        return {"area": 0}
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    breast = breast_mask(gray)
    rim = breast & ~cv2.erode(breast.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    ring = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool) & ~mask
    ys, xs = np.nonzero(mask)
    return {"area": area, "components": int(n), "largest_component_share": float(sizes.max() / area),
            "skin_edge_share": float((mask & rim).sum() / area), "outside_breast_share": float((mask & ~breast).sum() / area),
            "contrast": float(gray[mask].mean() - gray[ring].mean()) if ring.any() else 0.0,
            "cx": float(xs.mean()), "cy": float(ys.mean())}


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


MASK_HIGH = {"jump", "isolated", "area_jump", "fragmented", "skin_edge", "low_contrast"}
EMPTY_HIGH = {"gap", "track_gap", "low_agreement", "empty_output"}
MASK_MEDIUM = {"track_edge", "secondary_track", "phases_missing"}


def write_flags(ds, ann, I, S):
    sflags = S.set_index(["patient", "slice"])
    iflags = I.set_index("image_file")
    flags, prio = [], []
    for r in ann.itertuples():
        f = []
        srow = sflags.loc[(r.patient, r.slice)]
        f += [c for c in ("isolated", "jump", "area_jump", "gap", "suspicious_empty", "phase_inconsistent") if bool(srow[c])]
        irow = iflags.loc[r.image_file]
        f += [c for c in ("fragmented", "skin_edge", "low_contrast") if bool(irow[c])]
        if getattr(r, "empty_reason", "") in ("track_gap", "low_agreement", "empty_output"):
            f.append(r.empty_reason)
        if getattr(r, "track_position", "") in ("start", "end", "single"):
            f.append("track_edge")
        if pd.notna(getattr(r, "chain_rank", np.nan)) and r.chain_rank >= 2:
            f.append("secondary_track")
        if r.phases_in_slice < 8:
            f.append("phases_missing")
        fs = set(f)
        if r.mask_positive:
            p = "high" if fs & MASK_HIGH else "medium" if fs & MASK_MEDIUM else "low"
        else:
            p = "high" if fs & EMPTY_HIGH else "medium" if "suspicious_empty" in fs else "low"
        flags.append(";".join(f))
        prio.append(p)
    ann["review_flags"] = flags
    ann["review_priority"] = prio
    ann.to_csv(ds / "annotations.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-flags", action="store_true")
    args = ap.parse_args()
    ds, out = inside_annotation(args.dataset), inside_annotation(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(ds / "annotations.csv")
    img_rows, slice_rows = [], []
    for (patient, z), g in ann.groupby(["patient", "slice"]):
        masks, grays = [], []
        for r in g.itertuples():
            gray = cv2.imread(str(ds / r.image_file), cv2.IMREAD_GRAYSCALE)
            m = cv2.imread(str(ds / r.mask_file), cv2.IMREAD_GRAYSCALE) > 0
            met = image_metrics(gray, m)
            met.update(image_file=r.image_file, patient=patient, slice=z, phase=r.phase,
                       fragmented=met.get("components", 0) > 1 and met.get("largest_component_share", 1) < 0.9,
                       skin_edge=met.get("skin_edge_share", 0) > 0.3, low_contrast=met["area"] > 0 and met.get("contrast", 1) <= 0)
            img_rows.append(met)
            masks.append(m)
            grays.append(gray)
        pos = [m for m in masks if m.any()]
        pairs = [dice(a, b) for i, a in enumerate(masks) for b in masks[i + 1:] if a.any() or b.any()]
        union = np.any(masks, axis=0)
        slice_rows.append({"patient": patient, "slice": z, "phases": len(masks), "positive_phases": len(pos),
                           "phase_dice_mean": float(np.mean(pairs)) if pairs else np.nan,
                           "union": union, "W": masks[0].shape[1],
                           "consensus_found": bool(g.box_x1.notna().iloc[0]) if "box_x1" in g else np.nan,
                           "agreement": float(g.agreement.iloc[0]) if "agreement" in g else np.nan})
    S = pd.DataFrame(slice_rows).sort_values(["patient", "slice"]).reset_index(drop=True)
    S["phase_inconsistent"] = S.phase_dice_mean < 0.8
    for col in ("isolated", "jump", "area_jump", "gap", "suspicious_empty"):
        S[col] = False
    patient_rows = []
    for patient, g in S.groupby("patient"):
        idx = list(g.index)
        posv = [S.at[i, "union"].any() for i in idx]
        runs = sum(1 for k in range(len(idx)) if posv[k] and (k == 0 or not posv[k - 1]))
        last = None
        for k, i in enumerate(idx):
            u = S.at[i, "union"]
            prev_pos = k > 0 and posv[k - 1]
            next_pos = k + 1 < len(idx) and posv[k + 1]
            if posv[k]:
                S.at[i, "isolated"] = not prev_pos and not next_pos
                if last is not None and prev_pos:
                    a = S.at[last, "union"]
                    ca, cb = np.argwhere(a).mean(0), np.argwhere(u).mean(0)
                    S.at[i, "jump"] = bool(np.hypot(*(ca - cb)) > 0.15 * S.at[i, "W"] or not (a & u).any())
                    ra = max(a.sum(), u.sum()) / max(1, min(a.sum(), u.sum()))
                    S.at[i, "area_jump"] = bool(ra > 4)
                last = i
            else:
                if prev_pos and next_pos and (S.at[idx[k - 1], "union"] & S.at[idx[k + 1], "union"]).any():
                    S.at[i, "gap"] = True
                S.at[i, "suspicious_empty"] = bool(prev_pos or next_pos or S.at[i, "consensus_found"] == True)  # noqa: E712
        gp = g.index
        patient_rows.append({"patient": patient, "slices": len(idx), "positive_slices": int(sum(posv)), "runs": runs,
                             **{c: int(S.loc[gp, c].sum()) for c in ("isolated", "jump", "area_jump", "gap",
                                                                      "suspicious_empty", "phase_inconsistent")}})
    I = pd.DataFrame(img_rows)
    S = S.drop(columns=["union"])
    flag_img = ["fragmented", "skin_edge", "low_contrast"]
    flag_slice = ["isolated", "jump", "area_jump", "gap", "suspicious_empty", "phase_inconsistent"]
    I.to_csv(out / "image_audit.csv", index=False)
    S.to_csv(out / "slice_audit.csv", index=False)
    P = pd.DataFrame(patient_rows)
    P.to_csv(out / "patient_audit.csv", index=False)
    pos_img = I[I.area > 0]
    summary = {"images": len(I), "positive_images": int(len(pos_img)), "slice_positions": len(S),
               "positive_slices": int((S.positive_phases > 0).sum()),
               "image_flags_on_positive_images": {f: int(pos_img[f].sum()) for f in flag_img},
               "slice_flags": {f: int(S[f].sum()) for f in flag_slice},
               "patients_with_more_than_one_run": int((P.runs > 1).sum()),
               "positive_mask_area_median": float(pos_img.area.median()) if len(pos_img) else 0.0}
    if args.write_flags:
        write_flags(ds, ann, I, S)
        ann = pd.read_csv(ds / "annotations.csv")
        summary["review_priority_images"] = ann.review_priority.value_counts().to_dict()
        rank = ann.review_priority.map({"high": 2, "medium": 1, "low": 0})
        worst = rank.groupby([ann.patient, ann.slice]).max().map({2: "high", 1: "medium", 0: "low"})
        summary["review_priority_slices"] = worst.value_counts().to_dict()
        if "status" in ann:
            sl = ann.drop_duplicates(["patient", "slice"])
            summary["slice_status"] = sl.status.value_counts().to_dict()
            summary["empty_reasons"] = sl[sl.status != "lesion_mask"].empty_reason.value_counts().to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(P.to_string(index=False))


if __name__ == "__main__":
    main()
