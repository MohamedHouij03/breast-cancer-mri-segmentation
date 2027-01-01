"""Root-cause breakdown and localization study on the MAMA-MIA bank (CPU only, no MedSAM).

    python scripts/diagnose_tracking.py --role dev

For each case, the stored proposals are turned into per-slice candidates
(`tracking.slice_candidates`), and each localization rule picks at most one mask per slice:
- `baseline`: the original choice (`consensus.cv_consensus`);
- `score`: the best-scoring persistent candidate of each slice;
- `chain`: the volume-level tracks of `tracking.best_chains`.

The chosen CV consensus masks are scored against the expert mask on the 0.8 mm grid:
- whole-volume Dice, precision and recall;
- lesion slices that are found, missed, or wrongly localized (mask present but not touching the
  lesion);
- false-positive slices;
- jumps between consecutive masks.

Root-cause funnel for the original choice, per expert lesion slice (`funnel.csv`):
1. the lesion is inside the layout breast ROI;
2. some top-3 proposal of some phase touches the lesion;
3. some top-5 proposal touches it;
4. some phase-persistent candidate touches it;
5. the original choice touches it.

Outputs go to results/audit/: tracking_<role>_cases.csv, tracking_<role>_variants.csv and
funnel_<role>.csv.

`--pool` is the follow-up on the persistence loss of the funnel. It tests larger candidate pools
(k = 5, score_enh chains only):
- `both`: the candidates of the first and of the last reference phase, without duplicates;
- `-f0.5`: persistence in >= 50 % of the phases instead of 75 %.
Outputs: tracking_<role>_pool_variants.csv and pool_funnel_<role>.csv.
"""
import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.tracking import _overlap, best_chains, node_value, pool_candidates, slice_candidates  # noqa: E402

MODES = ("first", "last")
TOPK = (3, 5)
OFFSETS = (0.3, 0.4, 0.5, 0.6, 0.7)
NODES = ("score", "score_enh")
SECONDARY = (0.0, 0.5)
PAD = 5


def load(path):
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    P, Z = meta["P"], meta["Z"]
    h, w = meta["hw"]
    rows = d["props"]
    bits = np.unpackbits(d["crop_bits"])
    off = d["crop_offsets"]
    gt = np.unpackbits(d["gt_proc"])[: Z * h * w].reshape(Z, h, w).astype(bool)
    roi = np.unpackbits(d["roi"])[: Z * h * w].reshape(Z, h, w).astype(bool)
    tissue = d["tissue"]
    by_slice = [[] for _ in range(Z)]
    for i, r in enumerate(rows):
        by_slice[int(r[0])].append(i)

    def proposals(z):
        out = [[] for _ in range(P)]
        for i in by_slice[z]:
            r = rows[i]
            x1, y1, x2, y2 = (int(v) for v in r[3:7])
            m = np.zeros((h, w), bool)
            m[y1:y2, x1:x2] = bits[off[i]:off[i + 1]].reshape(y2 - y1, x2 - x1)
            out[int(r[1])].append(({"bbox_xyxy": [x1, y1, x2, y2], "proposal_rank_score": float(r[7]),
                                    "edge_penalty": float(r[13]), "inten": [float(v) for v in r[15:15 + P]],
                                    "tissue": [float(v) for v in tissue[z]]}, m))
        return out
    return meta, gt, roi, proposals


def cand_stats(c, g):
    x1, y1, x2, y2 = c["bbox"]
    inter = int(np.count_nonzero(c["crop"] & g[y1:y2, x1:x2]))
    H, W = g.shape
    box_hit = bool(g[max(0, y1 - PAD):min(H, y2 + PAD), max(0, x1 - PAD):min(W, x2 + PAD)].any())
    return inter, box_hit


def score_choice(choice, cands, stats, gt_area):
    """choice: {z: candidate index}. Returns metric dict on the processing grid."""
    Z = len(gt_area)
    les = gt_area > 0
    tp = fp = 0
    found = wrong = 0
    fp_slices = 0
    jumps = 0
    prev = None
    for z in range(Z):
        j = choice.get(z)
        if j is None:
            prev = None
            continue
        inter, _ = stats[z][j]
        area = cands[z][j]["area"]
        tp += inter
        fp += area - inter
        if les[z]:
            found += inter > 0
            wrong += inter == 0
        else:
            fp_slices += 1
        if prev is not None and _overlap(cands[z][j], cands[z - 1][prev]) == 0:
            jumps += 1
        prev = j
    fn = int(gt_area.sum()) - tp
    n_les, n_emp = int(les.sum()), int((~les).sum())
    return {"dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "detected": float(tp > 0), "lesion_slices_found": found / max(1, n_les),
            "lesion_slices_wrong_place": wrong / max(1, n_les),
            "lesion_slices_missed": (n_les - found - wrong) / max(1, n_les),
            "fp_slice_rate": fp_slices / max(1, n_emp), "predicted_slices": len(choice),
            "jumps_per_predicted_slice": jumps / max(1, len(choice))}


def run_case(path):
    meta, gt, roi, proposals = load(path)
    P, Z = meta["P"], meta["Z"]
    gt_area = gt.sum((1, 2))
    cands = {(m, k): [] for m in MODES for k in TOPK}
    base = {m: {} for m in MODES}
    funnel = []
    for z in range(Z):
        props = proposals(z)
        for m in MODES:
            for k in TOPK:
                c, b = slice_candidates(props, 0 if m == "first" else P - 1, top_k=k)
                cands[(m, k)].append(c)
                if k == 3 and b is not None:
                    base[m][z] = b
        if gt_area[z]:
            g = gt[z]
            touch = lambda mm: bool((mm & g).any())
            funnel.append({"case": meta["case"], "z": z, "gt_area": int(gt_area[z]),
                           "gt_in_roi": float((g & roi[z]).sum() / gt_area[z]),
                           "any_top3": any(touch(mm) for pp in props for _, mm in pp[:3]),
                           "any_top5": any(touch(mm) for pp in props for _, mm in pp[:5]),
                           **{f"persistent_{m}": any(cand_stats(c, g)[0] > 0 for c in cands[(m, 3)][z]) for m in MODES},
                           **{f"chosen_{m}": (z in base[m] and cand_stats(cands[(m, 3)][z][base[m][z]], g)[0] > 0)
                              for m in MODES}})
    rows = []
    for (m, k), cz in cands.items():
        stats = [[cand_stats(c, gt[z]) for c in cz[z]] for z in range(Z)]
        variants = {}
        if k == 3:
            variants[f"{m}|baseline"] = base[m]
        for nd in NODES:
            variants[f"{m}|k{k}|{nd}"] = {z: int(np.argmax([node_value(c, nd) for c in cz[z]])) for z in range(Z) if cz[z]}
        for nd, off, sec in itertools.product(NODES, OFFSETS, SECONDARY):
            variants[f"{m}|k{k}|chain-{nd}|o{off}|s{sec}"] = best_chains(cz, offset=off, secondary=sec, node=nd)
        for name, ch in variants.items():
            rows.append({"case": meta["case"], "collection": meta["case"].split("_")[0], "variant": name,
                         **score_choice(ch, cz, stats, gt_area)})
    return rows, funnel


POOL_MODES = ("first", "last", "both", "first-f0.5", "last-f0.5", "both-f0.5")


def pool_mode(props, mode, k=5):
    ref, _, f = mode.partition("-f")
    return pool_candidates(props, ref, fraction=float(f) if f else 0.75, top_k=k)[0]


def run_case_pool(path):
    meta, gt, roi, proposals = load(path)
    Z = meta["Z"]
    gt_area = gt.sum((1, 2))
    cands = {m: [] for m in POOL_MODES}
    funnel = []
    for z in range(Z):
        props = proposals(z)
        for m in POOL_MODES:
            cands[m].append(pool_mode(props, m))
        if gt_area[z]:
            funnel.append({"case": meta["case"], "z": z, **{m: any(cand_stats(c, gt[z])[0] > 0 for c in cands[m][z])
                                                           for m in POOL_MODES},
                           **{f"n_{m}": len(cands[m][z]) for m in POOL_MODES}})
    rows = []
    for m, cz in cands.items():
        stats = [[cand_stats(c, gt[z]) for c in cz[z]] for z in range(Z)]
        variants = {f"{m}|k5|score_enh": {z: int(np.argmax([node_value(c, "score_enh") for c in cz[z]]))
                                         for z in range(Z) if cz[z]}}
        for off, sec in itertools.product(OFFSETS, SECONDARY):
            variants[f"{m}|k5|chain-score_enh|o{off}|s{sec}"] = best_chains(cz, offset=off, secondary=sec, node="score_enh")
        for name, ch in variants.items():
            rows.append({"case": meta["case"], "collection": meta["case"].split("_")[0], "variant": name,
                         **score_choice(ch, cz, stats, gt_area)})
    return rows, funnel


def main_pool(role, files, out, workers):
    with Pool(workers) as pool:
        res = pool.map(run_case_pool, files)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    fn = pd.DataFrame([f for _, fun in res for f in fun])
    fn.to_csv(out / f"pool_funnel_{role}.csv", index=False)
    g = df.groupby("variant")
    s = g.mean(numeric_only=True).assign(dice_median=g.dice.median(), cases=g.size())
    s = s.sort_values("dice", ascending=False).round(4)
    s.to_csv(out / f"tracking_{role}_pool_variants.csv")
    print("persistent candidate touches the lesion (share of lesion slices):")
    print(fn[list(POOL_MODES)].mean().round(3).to_string())
    print("mean candidates per lesion slice:")
    print(fn[[f"n_{m}" for m in POOL_MODES]].mean().round(2).to_string())
    cols = ["dice", "dice_median", "precision", "recall", "detected", "lesion_slices_found", "lesion_slices_wrong_place",
            "fp_slice_rate", "jumps_per_predicted_slice"]
    print(s[cols].head(20).to_string())
    for m in POOL_MODES:
        print(m, "best:", s[s.index.str.startswith(m + "|")].dice.idxmax(), s[s.index.str.startswith(m + "|")].dice.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pool", action="store_true")
    args = ap.parse_args()
    files = sorted((ROOT / "outputs" / "mamamia_bank" / args.role).glob("*.npz"))
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    if args.pool:
        return main_pool(args.role, files, out, args.workers)
    with Pool(args.workers) as pool:
        res = pool.map(run_case, files)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    fn = pd.DataFrame([f for _, fun in res for f in fun])
    df.to_csv(out / f"tracking_{args.role}_cases.csv", index=False)
    fn.to_csv(out / f"funnel_{args.role}.csv", index=False)
    g = df.groupby("variant")
    s = g.mean(numeric_only=True).assign(dice_median=g.dice.median(), cases=g.size())
    s = s.sort_values("dice", ascending=False).round(4)
    s.to_csv(out / f"tracking_{args.role}_variants.csv")
    print(f"{args.role}: {len(files)} cases, {len(fn)} lesion slices")
    print("funnel (share of expert lesion slices):")
    print(fn.drop(columns=["case", "z", "gt_area"]).assign(gt_in_roi=fn.gt_in_roi > 0.5).mean().round(3).to_string())
    cols = ["dice", "dice_median", "precision", "recall", "detected", "lesion_slices_found", "lesion_slices_wrong_place",
            "lesion_slices_missed", "fp_slice_rate", "jumps_per_predicted_slice"]
    print(s[cols].head(15).to_string())
    print(s.loc[[v for v in s.index if "baseline" in v or v.endswith("score") or v.endswith("score_enh")], cols].to_string())


if __name__ == "__main__":
    main()
