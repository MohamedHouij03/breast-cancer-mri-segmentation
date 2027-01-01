"""Which candidate features single out the lesion? Dev cases only (CPU, bank-based).

    python scripts/candidate_features.py --role dev

Every phase-persistent candidate (top-5 proposals per phase, both reference modes) of every slice is
labelled by whether it touches the expert lesion. For each feature, the script reports:
- the AUC of "touches the lesion" over all candidates;
- top-1 accuracy: on lesion slices that have at least one touching candidate, how often the
  feature's best candidate is a touching one.

Output: results/audit/candidates_<role>.csv.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_tracking import load  # noqa: E402
from medsam_annotation.tracking import slice_candidates  # noqa: E402


def case_rows(path):
    meta, gt, roi, proposals = load(path)
    P, Z = meta["P"], meta["Z"]
    h, w = meta["hw"]
    rows = []
    for z in range(Z):
        props = proposals(z)
        g = gt[z]
        ga = int(g.sum())
        for mode in ("first", "last"):
            cands, base = slice_candidates(props, 0 if mode == "first" else P - 1, top_k=5)
            for j, c in enumerate(cands):
                x1, y1, x2, y2 = c["bbox"]
                inter = int(np.count_nonzero(c["crop"] & g[y1:y2, x1:x2]))
                ys, xs = np.nonzero(c["crop"])
                rows.append({"case": meta["case"], "collection": meta["case"].split("_")[0], "z": z, "zrel": z / max(1, Z - 1),
                             "mode": mode, "j": j, "baseline": j == base, "lesion_slice": ga > 0, "touches": inter > 0,
                             "dice": 2 * inter / (c["area"] + ga), "score": c["score"], "enh": c["enh"],
                             "persistence": c["persistence"] / P, "mean_iou": c["mean_iou"], "ref_rank": c["ref_rank"],
                             "area": c["area"], "cy": (y1 + ys.mean()) / h, "cx": (x1 + xs.mean()) / w})
    return rows


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(x).rank().to_numpy()
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="dev", choices=("dev", "test", "test_untouched"))
    args = ap.parse_args()
    files = sorted((ROOT / "outputs" / "mamamia_bank" / args.role).glob("*.npz"))
    with Pool(12) as pool:
        df = pd.DataFrame([r for rows in pool.map(case_rows, files) for r in rows])
    df.to_csv(ROOT / "results" / "audit" / f"candidates_{args.role}.csv", index=False)
    feats = ["score", "enh", "persistence", "mean_iou", "area", "cy", "cx", "zrel"]
    for mode in ("first", "last"):
        d = df[df["mode"] == mode]
        print(f"\nmode {mode}: {len(d)} candidates, {int(d.touches.sum())} touch the lesion")
        les = d[d.lesion_slice]
        solvable = les.groupby(["case", "z"]).touches.transform("any")
        L = les[solvable]
        out = []
        for f in feats + ["-ref_rank"]:
            col = -L["ref_rank"] if f == "-ref_rank" else L[f]
            top = L.assign(v=col).sort_values("v", ascending=False).groupby(["case", "z"]).head(1)
            out.append({"feature": f, "auc_all": auc(-d["ref_rank"] if f == "-ref_rank" else d[f], d.touches),
                        "top1_on_lesion_slices": top.touches.mean()})
        base_top1 = L[L.baseline].touches.sum() / L.groupby(["case", "z"]).ngroups
        print(pd.DataFrame(out).round(3).to_string(index=False))
        print(f"original choice is a touching candidate on {base_top1:.3f} of the solvable lesion slices")


if __name__ == "__main__":
    main()
