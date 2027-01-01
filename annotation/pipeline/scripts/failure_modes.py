"""Where do the remaining errors come from? Root causes of missed lesion slices and false positives.

    python scripts/failure_modes.py --role dev --variants "last|baseline|hybrid|t0.7" "<other key>" ...

This uses the whole-volume results (volume_<role>_slices.csv) and the candidate bank of the role.

Each expert lesion slice that a variant does not hit is assigned to the first stage that loses it:
1. `no_candidate`: no persistent candidate of the rule's pool touches the lesion. This is a limit of
   CV proposals and phase persistence.
2. `left_empty`: such a candidate exists, but the rule chose nothing on the slice (the slice is off
   the track).
3. `other_structure`: the rule chose a candidate that does not touch the lesion (wrong place). Runs
   of >= 3 such neighbouring slices count as tracking the wrong structure.
4. `output_lost`: the chosen candidate touches the lesion, but the output misses it. Either the
   MedSAM/hybrid mask is off the lesion or empty, or the agreement filter removed the slice.

For wrong places and false positives it also gives:
- the share with high phase consistency (agreement >= 0.7);
- the distance of the box centre to the breast boundary (ROI of the bank, 0.8 mm per pixel; within
  8 mm counts as the boundary);
- whether the box lies in the chest-wall half of the ROI or the skin half.

Writes results/audit/failure_modes_<role>.csv (one row per variant) and prints a markdown table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_tracking import load  # noqa: E402
from mamamia_medsam_eval import parse  # noqa: E402
from medsam_annotation.tracking import pool_candidates  # noqa: E402

BOUNDARY_PX = 10            # 8 mm at 0.8 mm per pixel


def touches(c, g):
    x1, y1, x2, y2 = c["bbox"]
    return bool((c["crop"] & g[y1:y2, x1:x2]).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--variants", nargs="+", required=True)
    args = ap.parse_args()
    res = ROOT / "results" / "audit"
    sl = pd.read_csv(res / f"volume_{args.role}_slices.csv")
    keys = [(v, *v.rsplit("|", 2)) for v in args.variants]
    acc = {v: {"lesion_slices": 0, "hit": 0, "no_candidate": 0, "left_empty": 0, "other_structure": 0, "output_lost": 0,
               "wrong_structure_runs": 0, "wrong_place": 0, "wrong_place_consistent": 0, "fp_slices": 0,
               "fp_consistent": 0, "fp_boundary": 0, "fp_chest_half": 0} for v, *_ in keys}
    scored = set(sl.case)
    for f in sorted((ROOT / "outputs" / "mamamia_bank" / args.role).glob("*.npz")):
        case = f.stem
        if case not in scored:
            continue
        meta, gt, roi, proposals = load(f)
        Z = meta["Z"]
        rows = sl[sl.case == case]
        les = np.flatnonzero(gt.sum((1, 2)) > 0)
        pools = {}
        dist = [ndimage.distance_transform_edt(roi[z]) if roi[z].any() else None for z in range(Z)]
        for v, rule, out, t in keys:
            s = parse(rule)
            col = "medsam_consensus" if out == "medsam_phase" else out
            t = float(t[1:])
            r = rows[rows.rule == rule].set_index("z")
            if (s["mode"], s["k"]) not in pools:
                ref, _, fr = s["mode"].partition("-f")
                pools[(s["mode"], s["k"])] = {int(z): pool_candidates(proposals(int(z)), ref, fraction=float(fr) if fr else 0.75,
                                                                       top_k=s["k"])[0] for z in les}
            pool = pools[(s["mode"], s["k"])]
            a = acc[v]
            other = []
            for z in les:
                a["lesion_slices"] += 1
                pred = z in r.index and r.agreement[z] >= t and r[f"area_{col}"][z] > 0
                if pred and r[f"tp_{col}"][z] > 0:
                    a["hit"] += 1
                    continue
                if not any(touches(c, gt[z]) for c in pool[z]):
                    a["no_candidate"] += 1
                elif z not in r.index:
                    a["left_empty"] += 1
                elif not r.box_hits_lesion[z]:
                    a["other_structure"] += 1
                    other.append(z)
                else:
                    a["output_lost"] += 1
                if pred and r[f"tp_{col}"][z] == 0:
                    a["wrong_place"] += 1
                    a["wrong_place_consistent"] += int(r.agreement[z] >= 0.7)
            if other:
                runs = np.split(np.array(other), np.flatnonzero(np.diff(other) > 1) + 1)
                a["wrong_structure_runs"] += sum(len(x) >= 3 for x in runs)
            fp = r[(r.gt_area == 0) & (r.agreement >= t) & (r[f"area_{col}"] > 0)]
            h, w = gt.shape[1:]
            for z, q in fp.iterrows():
                a["fp_slices"] += 1
                a["fp_consistent"] += int(q.agreement >= 0.7)
                d = dist[int(z)]
                if d is None:
                    continue
                y, x = min(int(q.box_cy * h), h - 1), min(int(q.box_cx * w), w - 1)
                a["fp_boundary"] += int(d[y, x] <= BOUNDARY_PX)
                ys = np.flatnonzero(roi[int(z)].any(1))
                a["fp_chest_half"] += int(y < (ys[0] + ys[-1]) / 2)
    out = pd.DataFrame(acc).T
    L = out.lesion_slices.replace(0, np.nan)
    rep = pd.DataFrame({
        "lesion slices": out.lesion_slices, "hit": out.hit / L,
        "lost: no candidate on the lesion": out.no_candidate / L, "lost: slice left empty": out.left_empty / L,
        "lost: other structure chosen": out.other_structure / L, "lost: output/filter": out.output_lost / L,
        "wrong-structure runs (>= 3 slices)": out.wrong_structure_runs,
        "wrong-place slices with agreement >= 0.7": out.wrong_place_consistent / out.wrong_place.replace(0, np.nan),
        "false-positive slices": out.fp_slices,
        "FP with agreement >= 0.7": out.fp_consistent / out.fp_slices.replace(0, np.nan),
        "FP within 8 mm of the breast boundary": out.fp_boundary / out.fp_slices.replace(0, np.nan),
        "FP in the chest-wall half": out.fp_chest_half / out.fp_slices.replace(0, np.nan)})
    rep.to_csv(res / f"failure_modes_{args.role}.csv")
    t = rep.T
    print("| | " + " | ".join(f"`{c}`" for c in t.columns) + " |\n|---" + "|---" * len(t.columns) + "|")
    for name, row in t.iterrows():
        print(f"| {name} | " + " | ".join(f"{x:.0f}" if (name in ("lesion slices", "false-positive slices", "wrong-structure runs (>= 3 slices)"))
                                         else f"{x:.0%}" for x in row) + " |")


if __name__ == "__main__":
    main()
