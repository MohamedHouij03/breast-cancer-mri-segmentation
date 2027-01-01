"""Score the stored MAMA-MIA runs against the expert masks.

Variants (all from the original experiment, fixed in advance):

| part | choices |
|---|---|
| reference phase of the consensus | `first` (pre-contrast, original) or `last` (late post-contrast) |
| output mask | `medsam_phase` (each phase image gets its own MedSAM mask, as in refine_medsam.py), `medsam_consensus`, `cv` (the CV consensus that prompts MedSAM), `hybrid` (MedSAM consensus AND CV) |
| slice filter | keep a slice's mask only if agreement (Dice of the MedSAM consensus vs the CV consensus, the original experiment's metric) >= t, with t = 0 (no filter), 0.3, 0.5, 0.7 |

All metrics are at native resolution. On the sampled slices they are weighted back to the whole
volume (see run_mamamia.py):
- `dice` (main): whole-volume Dice. False positives on lesion-free slices count.
- `precision`, `recall`.
- `detected`: some lesion voxel is hit.
- `lesion_slice_dice`: mean Dice over the slices that contain expert lesion (an empty prediction
  scores 0).
- `central_slice_dice`: Dice on the slice where the expert lesion is largest. This is the setting of
  the original single-slice experiment, but scored against the expert.
- `fp_slice_rate`: share of the lesion-free slices that receive a mask.
- `box_hits_lesion`: share of lesion slices whose MedSAM box overlaps the expert lesion.

For `medsam_phase`, each phase is scored separately and the case value is the mean over phases,
so that every image counts once, as in the dataset.

Slice table (`{role}_slices.csv`): for every scored lesion slice where a consensus exists, it gives
the agreement (the original experiment's metric, MedSAM vs its own prompt source) next to the Dice of
the MedSAM consensus and of the CV consensus against the expert mask.

The test role scores only the variants that configs/pipeline.json declared before the test run
(`test_report_variants`: the frozen variant and the original method as a reference), so no choice can
be made on the test cases.

    python scripts/evaluate_mamamia.py --role dev
    python scripts/evaluate_mamamia.py --role test
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.paths import inside_annotation  # noqa: E402

MODES = ("first", "last")
OUTPUTS = ("medsam_phase", "medsam_consensus", "cv", "hybrid")
FILTERS = (0.0, 0.3, 0.5, 0.7)


def unpack(a, shape):
    return np.unpackbits(a)[: int(np.prod(shape))].reshape(shape).astype(bool)


def to_native(m, hw):
    H, W = hw
    if m.shape == (H, W):
        return m
    return cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5


def slice_stats(pred, gt):
    tp = int((pred & gt).sum())
    return tp, int(pred.sum()) - tp, int(gt.sum()) - tp


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def case_rows(path: Path, variants=None):
    d = np.load(path)
    P, n, h, w = (int(v) for v in d["shape"])
    hw = tuple(int(v) for v in d["native_hw"])
    gt = unpack(d["gt_native"], tuple(d["gt_shape"]))
    is_les, wt = d["is_lesion"], d["weight"]
    gt_area = gt.sum((1, 2))
    central = int(np.argmax(np.where(is_les, gt_area, -1)))
    rows, slice_rows = [], []
    for mode in MODES:
        cv = unpack(d[f"{mode}_cv"], (n, h, w))
        ms = unpack(d[f"{mode}_medsam"], (P, n, h, w))
        agr = np.nan_to_num(d[f"{mode}_agreement"], nan=-1.0)
        box = d[f"{mode}_box"]
        need = max(1, int(np.ceil(0.75 * P - 1e-9)))
        mc = ms.sum(0) >= need
        masks = {"medsam_consensus": [mc], "cv": [cv], "hybrid": [mc & cv], "medsam_phase": [ms[p] for p in range(P)]}
        # the MedSAM box overlaps the expert lesion (processing grid -> native scale)
        sy, sx = hw[0] / h, hw[1] / w
        hits = []
        for i in np.flatnonzero(is_les):
            if box[i, 0] < 0:
                hits.append(False)
                continue
            x1, y1, x2, y2 = box[i]
            hits.append(bool(gt[i, int(y1 * sy):int(np.ceil(y2 * sy)), int(x1 * sx):int(np.ceil(x2 * sx))].any()))
            slice_rows.append({"case": path.stem, "collection": path.stem.split("_")[0], "mode": mode, "z": int(d["z"][i]),
                               "central": i == central, "gt_area_px": int(gt_area[i]), "agreement": float(agr[i]),
                               "box_hits_lesion": hits[-1],
                               "dice_medsam_consensus_vs_expert": dice(to_native(mc[i], hw), gt[i]),
                               "dice_cv_vs_expert": dice(to_native(cv[i], hw), gt[i])})
        for out in OUTPUTS:
            stats = []          # per output mask (phase): array (n, 3) of tp, fp, fn
            for mm in masks[out]:
                stats.append(np.array([slice_stats(to_native(mm[i], hw), gt[i]) for i in range(n)]))
            for t in FILTERS:
                if variants is not None and f"{mode}|{out}|t{t}" not in variants:
                    continue
                keep = agr >= t
                per = []
                for st in stats:
                    s = st.copy()
                    s[~keep, 0] = 0
                    s[~keep, 2] = st[~keep, 0] + st[~keep, 2]     # removed prediction: its TP becomes FN
                    s[~keep, 1] = 0
                    TP, FP, FN = (s * wt[:, None]).sum(0)
                    sd = np.where(is_les, 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1), np.nan)
                    pred_any = (s[:, 0] + s[:, 1]) > 0
                    emp = ~is_les
                    per.append({
                        "dice": 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0,
                        "precision": TP / (TP + FP) if TP + FP else 0.0,
                        "recall": TP / (TP + FN) if TP + FN else 0.0,
                        "detected": float(TP > 0),
                        "lesion_slice_dice": float(np.nanmean(sd)) if is_les.any() else np.nan,
                        "central_slice_dice": float(sd[central]) if is_les.any() else np.nan,
                        "fp_slice_rate": float((pred_any[emp] * wt[emp]).sum() / wt[emp].sum()) if emp.any() else np.nan,
                        "pred_to_gt_volume": float((TP + FP) / max(TP + FN, 1)),
                    })
                row = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
                if out == "medsam_phase":
                    for k, p in enumerate(per):
                        row[f"dice_phase{k}"] = p["dice"]
                        row[f"central_slice_dice_phase{k}"] = p["central_slice_dice"]
                row.update(case=path.stem, collection=path.stem.split("_")[0], phases=P, mode=mode, output=out,
                           filter=t, variant=f"{mode}|{out}|t{t}", box_hits_lesion=float(np.mean(hits)) if hits else np.nan,
                           consensus_on_lesion_slices=float(np.mean(box[is_les, 0] >= 0)),
                           consensus_on_empty_slices=float(np.mean(box[~is_les, 0] >= 0)) if (~is_les).any() else np.nan)
                rows.append(row)
    return rows, slice_rows


def summarize(df):
    g = df.groupby("variant")
    s = g[["dice", "precision", "recall", "detected", "lesion_slice_dice", "central_slice_dice", "fp_slice_rate",
           "box_hits_lesion"]].mean()
    s["dice_median"] = g["dice"].median()
    s["cases"] = g.size()
    return s.sort_values("dice", ascending=False).round(4)


def by_collection(df):
    g = df.groupby(["variant", "collection"])
    s = g[["dice", "detected", "lesion_slice_dice", "central_slice_dice", "fp_slice_rate", "box_hits_lesion"]].mean()
    s["dice_median"] = g["dice"].median()
    s["cases"] = g.size()
    return s.round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("dev", "test"), required=True)
    ap.add_argument("--runs", type=Path, default=ROOT / "outputs" / "mamamia_runs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "medsam_validation")
    args = ap.parse_args()
    args.runs = inside_annotation(args.runs)
    args.out = inside_annotation(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    variants = None
    if args.role == "test":
        cfg = json.loads((ROOT / "configs" / "pipeline.json").read_text())
        if not cfg.get("frozen_at"):
            sys.exit("the test role needs a frozen configs/pipeline.json")
        variants = set(cfg["test_report_variants"])
    files = sorted((args.runs / args.role).glob("*.npz"))
    rows, slices = [], []
    for f in files:
        r, s = case_rows(f, variants)
        rows += r
        slices += s
    df = pd.DataFrame(rows)
    df.to_csv(args.out / f"{args.role}_per_case.csv", index=False)
    pd.DataFrame(slices).to_csv(args.out / f"{args.role}_slices.csv", index=False)
    summ = summarize(df)
    summ.to_csv(args.out / f"{args.role}_variants.csv")
    coll = by_collection(df)
    coll.to_csv(args.out / f"{args.role}_by_collection.csv")
    print(f"{args.role}: {len(files)} cases")
    print(summ.head(40).to_string())
    if variants is not None:
        print(coll.to_string())


if __name__ == "__main__":
    main()
