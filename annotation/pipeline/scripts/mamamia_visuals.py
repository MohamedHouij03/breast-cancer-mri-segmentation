"""Visual comparison of two pipeline variants on MAMA-MIA cases, against the expert masks.

    python scripts/mamamia_visuals.py --role test_untouched --a "last|baseline|hybrid|t0.7" --b "<frozen key>" [--cases ...]

Without --cases, the cases are picked from volume_<role>_cases.csv by fixed criteria:
- the 2 largest Dice gains (b − a) and the 2 largest losses;
- up to 2 cases whose lesion a touches and b misses (lost detections), and 1 the other way;
- 1 case that both miss (the largest expert lesion);
- 1 ambiguous case: Dice within ±0.02, with the largest change in lesion-free slices marked;
- 1 case with several expert lesions (the most lesions).

One PNG per case, in outputs/visual_comparisons/<role>/:
- **A z-profile of the whole volume.** It comes from volume_<role>_slices.csv. The expert area per
  slice is in yellow. The predicted area of a and of b is in green where it lies on the lesion and in
  red where it lies elsewhere.
- **Up to 4 slices:**
  - the expert central slice;
  - the lesion slice where a and b differ most;
  - the largest false positive of a, and of b.

  Each slice is drawn twice (a | b) on the first post-contrast phase. The expert contour is yellow;
  the mask is red for a and cyan for b. MedSAM runs again on these slices only, with the boxes of
  the evaluation.

These images show MAMA-MIA data: keep them local (outputs/ is not in git).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_tracking import load  # noqa: E402
from mamamia_medsam_eval import choices, parse  # noqa: E402
from medsam_annotation.consensus import box_from_mask, required_votes  # noqa: E402
from medsam_annotation.mamamia import MamaMiaCase  # noqa: E402
from medsam_annotation.medsam import preprocess  # noqa: E402
from medsam_annotation.tracking import full_mask  # noqa: E402

T = 260
YELLOW, RED, CYAN, GREEN = (0, 220, 255), (60, 60, 255), (255, 220, 0), (80, 200, 80)


def split(key):
    rule, out, t = key.rsplit("|", 2)
    return rule, out, float(t[1:])


def pick_cases(cases, a, b):
    A = cases[cases.variant == a].set_index("case")
    B = cases[cases.variant == b].set_index("case").loc[A.index]
    d = (B.vol_dice - A.vol_dice).sort_values()
    picked = {}

    def add(c, why):
        if c not in picked:
            picked[c] = why
    for c in d.index[::-1][:2]:
        add(c, "largest Dice gain")
    for c in d.index[:2]:
        add(c, "largest Dice loss")
    lost = A.index[(A.vol_detected > 0) & (B.vol_detected == 0)]
    for c in A.loc[lost].sort_values("expert_largest_mm3", ascending=False).index[:2]:
        add(c, "lesion touched by a, missed by b")
    won = A.index[(A.vol_detected == 0) & (B.vol_detected > 0)]
    for c in A.loc[won].sort_values("expert_largest_mm3", ascending=False).index[:1]:
        add(c, "lesion missed by a, touched by b")
    both = A.index[(A.vol_detected == 0) & (B.vol_detected == 0)]
    for c in A.loc[both].sort_values("expert_largest_mm3", ascending=False).index[:1]:
        add(c, "both miss the lesion")
    amb = d.index[d.abs() <= 0.02]
    if len(amb):
        add((B.vol_fp_slice_rate - A.vol_fp_slice_rate).loc[amb].abs().idxmax(), "ambiguous: same Dice, different false positives")
    multi = A[A.expert_lesions >= 2]
    if len(multi):
        add(multi.expert_lesions.idxmax(), "several expert lesions")
    return picked, A, B


def predicted(rows, out, t):
    col = "medsam_consensus" if out == "medsam_phase" else out
    p = rows[(rows.agreement >= t) & (rows[f"area_{col}"] > 0)]
    return p.set_index("z")[[f"area_{col}", f"tp_{col}", f"dice_{col}"]].set_axis(["area", "tp", "dice"], axis=1)


def profile(Z, gt_area, pa, pb, width=2 * T):
    bw = max(1, width // Z)
    W, band = bw * Z, 50
    img = np.full((3 * band + 30, W, 3), 25, np.uint8)
    top = max(gt_area.max(), pa.area.max() if len(pa) else 0, pb.area.max() if len(pb) else 0, 1)
    for i, (name, series) in enumerate((("expert", None), ("a", pa), ("b", pb))):
        y0 = 30 + (i + 1) * band
        cv2.putText(img, name, (2, y0 - band + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        for z in range(Z):
            x = z * bw
            if series is None:
                h = int(gt_area[z] / top * (band - 4))
                cv2.rectangle(img, (x, y0 - h), (x + bw - 1, y0), YELLOW, -1) if h else None
            elif z in series.index:
                hp = int(series.area[z] / top * (band - 4))
                ht = int(series.tp[z] / top * (band - 4))
                if hp:
                    cv2.rectangle(img, (x, y0 - hp), (x + bw - 1, y0), RED, -1)
                if ht:
                    cv2.rectangle(img, (x, y0 - ht), (x + bw - 1, y0), GREEN, -1)
    cv2.putText(img, "slice ->  yellow expert, green on lesion, red elsewhere (pixel area)", (2, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    return img


def tile(gray, gt, m, col, label):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for mask, c in ((m, col), (gt, YELLOW)):
        if mask is not None and mask.any():
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(bgr, cs, -1, c, 1)
    s = T / max(bgr.shape[:2])
    bgr = cv2.resize(bgr, (int(bgr.shape[1] * s), int(bgr.shape[0] * s)), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((T, T, 3), np.uint8)
    canvas[:bgr.shape[0], :bgr.shape[1]] = bgr
    cv2.putText(canvas, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas


def render(case, why, role, a, b, A, B, slices_df, medsam, out_dir):
    ra, oa, ta = split(a)
    rb, ob, tb = split(b)
    meta, _, _, proposals = load(ROOT / "outputs" / "mamamia_bank" / role / f"{case}.npz")
    P, Z, hw = meta["P"], meta["Z"], tuple(meta["hw"])
    ch = choices({r: parse(r) for r in {ra, rb}}, P, Z, proposals)
    c = MamaMiaCase(case, ROOT / "data" / "mamamia")
    gt_area = c.gt_native.sum((1, 2))
    rows = slices_df[slices_df.case == case]
    pa, pb = predicted(rows[rows.rule == ra], oa, ta), predicted(rows[rows.rule == rb], ob, tb)
    zs = [int(np.argmax(gt_area))]
    les = np.flatnonzero(gt_area > 0)
    da = pa.dice.reindex(les).fillna(0)
    db = pb.dice.reindex(les).fillna(0)
    if len(les):
        zs.append(int((da - db).abs().idxmax()))
    for p in (pa, pb):
        fp = p[(p.tp == 0)]
        fp = fp[gt_area[fp.index] == 0] if len(fp) else fp
        if len(fp):
            zs.append(int(fp.area.idxmax()))
    zs = list(dict.fromkeys(zs))[:4]
    need = required_votes(P)
    panels = []
    for z in zs:
        gt_p = cv2.resize(c.gt_native[z].astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST) > 0
        emb = None
        pair = []
        for (rule, out, t, col, name, prof) in ((ra, oa, ta, RED, "a", pa), (rb, ob, tb, CYAN, "b", pb)):
            cz, chosen = ch[rule]
            m = None
            if z in chosen:
                if emb is None:
                    emb = [medsam.embed_preprocessed(preprocess(np.repeat(c.images[p, z][:, :, None], 3, -1))) for p in range(P)]
                cv = full_mask(cz[z][chosen[z]], hw)
                box = box_from_mask(cv, 5)
                ms = np.stack([medsam.segment(e, box, hw[0], hw[1]) for e in emb])
                mc = ms.sum(0) >= need
                s = mc.sum() + cv.sum()
                agr = 2 * (mc & cv).sum() / s if s else 1.0
                m = {"cv": cv, "medsam_consensus": mc, "hybrid": mc & cv, "medsam_phase": ms[min(1, P - 1)]}[out]
                if agr < t:
                    m = None
            d = float(prof.dice[z]) if z in prof.index else 0.0
            role_z = "lesion" if gt_area[z] else "no lesion"
            pair.append(tile(c.images[min(1, P - 1), z], gt_p, m, col, f"{name} z={z} ({role_z}) Dice {d:.2f}"))
        panels.append(np.hstack(pair))
    head = np.full((44, 2 * T, 3), 25, np.uint8)
    cv2.putText(head, f"{case}: {why}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(head, f"volume Dice a {A.vol_dice[case]:.3f}  b {B.vol_dice[case]:.3f} | lesions found a "
                f"{A.vol_lesion_detect_rate[case]:.0%} b {B.vol_lesion_detect_rate[case]:.0%}", (4, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    prof_img = profile(Z, gt_area, pa, pb)
    prof_img = cv2.resize(prof_img, (2 * T, prof_img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img = np.vstack([head, prof_img] + panels)
    cv2.imwrite(str(out_dir / f"{case}.png"), img)
    return zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--cases", nargs="*")
    args = ap.parse_args()
    res = ROOT / "results" / "audit"
    cases = pd.read_csv(res / f"volume_{args.role}_cases.csv")
    slices_df = pd.read_csv(res / f"volume_{args.role}_slices.csv")
    picked, A, B = pick_cases(cases, args.a, args.b)
    if args.cases:
        picked = {c: picked.get(c, "requested") for c in args.cases}
    out_dir = ROOT / "outputs" / "visual_comparisons" / args.role
    out_dir.mkdir(parents=True, exist_ok=True)
    from medsam_annotation.medsam import MedSAM
    medsam = MedSAM()
    for case, why in picked.items():
        zs = render(case, why, args.role, args.a, args.b, A, B, slices_df, medsam, out_dir)
        print(f"{case}: {why}; slices {zs}", flush=True)


if __name__ == "__main__":
    main()
