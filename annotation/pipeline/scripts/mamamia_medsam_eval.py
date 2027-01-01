"""Stage B of the 2026-12-29 audit. Run MedSAM on the boxes of the localization rules and score against the expert masks.

    python scripts/mamamia_medsam_eval.py --role dev --variants "last|baseline" "last|k3|chain|o0.4|s0.0"

For each case:
- the bank (scripts/mamamia_bank.py) gives each rule's chosen candidate per slice;
- the case is rendered again;
- MedSAM runs on the same sampled slices as before (scripts/run_mamamia.py: up to 10 lesion and 10
  random lesion-free slices, weighted back to whole-volume estimates);
- the prompt is the chosen candidate's box (CV consensus mask + 5 px), as in the original pipeline.

Dev only. Held-out roles are scored on whole volumes, once, by scripts/mamamia_volume_eval.py.

Scores are at native resolution, for each rule x output (cv, medsam_consensus, hybrid,
medsam_phase) x agreement filter t (0, 0.5, 0.7).

Outputs, in results/audit/:
- medsam_<role>_cases.csv: one row per case x variant;
- medsam_<role>_variants.csv: means over cases;
- medsam_<role>_slices.csv: one row per scored slice: agreement, box hit, Dice vs expert.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_tracking import load  # noqa: E402
from medsam_annotation.consensus import box_from_mask, required_votes  # noqa: E402
from medsam_annotation.mamamia import MamaMiaCase  # noqa: E402
from medsam_annotation.medsam import preprocess  # noqa: E402
from medsam_annotation.tracking import best_chains, full_mask, node_value, pool_candidates  # noqa: E402
from medsam_annotation import validation_gate as gate  # noqa: E402
from medsam_annotation.paths import name_part  # noqa: E402

N_LESION, N_EMPTY = 10, 10
OUTPUTS = ("cv", "medsam_consensus", "hybrid", "medsam_phase")
FILTERS = (0.0, 0.5, 0.7)


def sample_slices(gt_native, case_id):
    """Identical to scripts/run_mamamia.py, so the baseline reproduces the earlier validation."""
    area = gt_native.sum((1, 2))
    les = np.flatnonzero(area > 0)
    emp = np.flatnonzero(area == 0)
    if len(les) > N_LESION:
        pick = set(np.round(np.linspace(les[0], les[-1], N_LESION)).astype(int)) & set(les.tolist())
        pick |= {int(les[np.argmax(area[les])])}
        extra = [z for z in les if z not in pick]
        while len(pick) < N_LESION and extra:
            pick.add(int(extra.pop(len(extra) // 2)))
        les_s = np.array(sorted(pick))
    else:
        les_s = les
    rng = np.random.default_rng(zlib.crc32(case_id.encode()))
    emp_s = np.sort(rng.choice(emp, size=min(N_EMPTY, len(emp)), replace=False)) if len(emp) else emp
    return les_s, emp_s, len(les) / max(len(les_s), 1), len(emp) / max(len(emp_s), 1)


parse = gate.parse_rule


def choices(variants, P, Z, proposals):
    combos = {(s["mode"], s["k"]) for s in variants.values()}
    cands = {c: [] for c in combos}
    base = {c: {} for c in combos}
    for z in range(Z):
        props = proposals(z)
        for (m, k) in combos:
            ref, _, f = m.partition("-f")
            c, b = pool_candidates(props, ref, fraction=float(f) if f else 0.75, top_k=k)
            cands[(m, k)].append(c)
            if b is not None:
                base[(m, k)][z] = b
    out = {}
    for name, s in variants.items():
        cz = cands[(s["mode"], s["k"])]
        if s["rule"] == "baseline":
            ch = base[(s["mode"], s["k"])]
        elif s["rule"] in ("score", "score_enh"):
            ch = {z: int(np.argmax([node_value(c, s["rule"]) for c in cz[z]])) for z in range(Z) if cz[z]}
        else:
            ch = best_chains(cz, offset=s["offset"], secondary=s["secondary"], node=s["node"])
        out[name] = (cz, ch)
    return out


def to_native(m, hw):
    return m if m.shape == hw else cv2.resize(m.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR) >= 0.5


def run_case(case_id, role_dir, variants, medsam):
    t0 = time.time()
    meta, _, _, proposals = load(role_dir / f"{case_id}.npz")
    P, Z = meta["P"], meta["Z"]
    hw = tuple(meta["hw"])
    chosen = choices(variants, P, Z, proposals)
    c = MamaMiaCase(case_id, ROOT / "data" / "mamamia")
    les_s, emp_s, w_les, w_emp = sample_slices(c.gt_native, case_id)
    zs = np.concatenate([les_s, emp_s]).astype(int)
    is_les = np.r_[np.ones(len(les_s), bool), np.zeros(len(emp_s), bool)]
    wt = np.r_[np.full(len(les_s), w_les), np.full(len(emp_s), w_emp)]
    nhw = c.native_hw
    need = required_votes(P)
    gt = c.gt_native[zs]
    central = int(np.argmax(np.where(is_les, gt.sum((1, 2)), -1)))
    emb_cache = {}

    def embedding(z, p):
        if (z, p) not in emb_cache:
            emb_cache[(z, p)] = medsam.embed_preprocessed(preprocess(np.repeat(c.images[p, z][:, :, None], 3, -1)))
        return emb_cache[(z, p)]

    rows, slice_rows = [], []
    for name, (cz, ch) in chosen.items():
        per = {o: [] for o in OUTPUTS}
        agr = np.full(len(zs), -1.0)
        for i, z in enumerate(zs):
            j = ch.get(int(z))
            g = gt[i]
            if j is None:
                for o in OUTPUTS:
                    per[o].append([np.zeros(nhw, bool)] * (P if o == "medsam_phase" else 1))
                continue
            cv = full_mask(cz[z][j], hw)
            box = box_from_mask(cv, 5)
            ms = np.stack([medsam.segment(embedding(int(z), p), box, hw[0], hw[1]) for p in range(P)])
            mc = ms.sum(0) >= need
            s = mc.sum() + cv.sum()
            agr[i] = 2 * (mc & cv).sum() / s if s else 1.0
            nat = {"cv": [to_native(cv, nhw)], "medsam_consensus": [to_native(mc, nhw)],
                   "hybrid": [to_native(mc & cv, nhw)], "medsam_phase": [to_native(m, nhw) for m in ms]}
            for o in OUTPUTS:
                per[o].append(nat[o])
            if is_les[i]:
                H, W = nhw
                sy, sx = H / hw[0], W / hw[1]
                x1, y1, x2, y2 = box
                hit = bool(g[int(y1 * sy):int(np.ceil(y2 * sy)), int(x1 * sx):int(np.ceil(x2 * sx))].any())
                d = lambda a: float(2 * (a & g).sum() / max(1, a.sum() + g.sum()))
                slice_rows.append({"case": case_id, "variant": name, "z": int(z), "central": i == central,
                                   "agreement": float(agr[i]), "box_hits_lesion": hit,
                                   "dice_medsam_consensus": d(nat["medsam_consensus"][0]), "dice_cv": d(nat["cv"][0]),
                                   "dice_hybrid": d(nat["hybrid"][0])})
        for o in OUTPUTS:
            n_masks = len(per[o][0])
            for t in FILTERS:
                keep = agr >= t
                res = []
                for k in range(n_masks):
                    st = np.zeros((len(zs), 3))
                    for i in range(len(zs)):
                        m = per[o][i][k] if keep[i] else np.zeros(nhw, bool)
                        tp = int((m & gt[i]).sum())
                        st[i] = [tp, int(m.sum()) - tp, int(gt[i].sum()) - tp]
                    TP, FP, FN = (st * wt[:, None]).sum(0)
                    sd = np.where(is_les, 2 * st[:, 0] / np.maximum(2 * st[:, 0] + st[:, 1] + st[:, 2], 1), np.nan)
                    pred_any = st[:, 0] + st[:, 1] > 0
                    emp = ~is_les
                    res.append({"dice": 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0,
                                "iou": TP / (TP + FP + FN) if (TP + FP + FN) else 0.0,
                                "precision": TP / (TP + FP) if TP + FP else 0.0,
                                "recall": TP / (TP + FN) if TP + FN else 0.0, "detected": float(TP > 0),
                                "lesion_slice_dice": float(np.nanmean(sd)) if is_les.any() else np.nan,
                                "central_slice_dice": float(sd[central]) if is_les.any() else np.nan,
                                "fp_slice_rate": float((pred_any[emp] * wt[emp]).sum() / wt[emp].sum()) if emp.any() else np.nan,
                                "lesion_slices_wrong_place": float(np.mean([(pred_any[i] and st[i, 0] == 0)
                                                                            for i in np.flatnonzero(is_les)])) if is_les.any() else np.nan})
                row = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
                row.update(case=case_id, collection=case_id.split("_")[0], variant=f"{name}|{o}|t{t}", rule=name,
                           output=o, filter=t)
                rows.append(row)
    return rows, slice_rows, {"case": case_id, "P": P, "Z": Z, "embedded": len(emb_cache), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--tag", default="", type=name_part)
    args = ap.parse_args()
    role_dir = ROOT / "outputs" / "mamamia_bank" / args.role
    variants = {v: parse(v) for v in args.variants}
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"medsam_{args.role}{args.tag}"
    run_rec = None
    if args.role in gate.ROLES:
        sys.exit("held-out roles are scored on whole volumes, once: scripts/mamamia_volume_eval.py")
    from medsam_annotation.medsam import MedSAM
    medsam = MedSAM()
    all_rows, all_slices = [], []
    files = sorted(role_dir.glob("*.npz"))
    for n, f in enumerate(files, 1):
        rows, srows, info = run_case(f.stem, role_dir, variants, medsam)
        all_rows += rows
        all_slices += srows
        print(f"[{n}/{len(files)}]", info, flush=True)
        pd.DataFrame(all_rows).to_csv(out / f"{tag}_cases.csv", index=False)
        pd.DataFrame(all_slices).to_csv(out / f"{tag}_slices.csv", index=False)
    df = pd.DataFrame(all_rows)
    g = df.groupby("variant")
    s = g.mean(numeric_only=True).assign(dice_median=g.dice.median(), cases=g.size())
    s = s.sort_values("dice", ascending=False).round(4)
    s.to_csv(out / f"{tag}_variants.csv")
    if run_rec is not None:
        run_rec.update(completed=True, finished_at=time.strftime(gate.TIME), cases=len(files))
        (out / f"{tag}_run.json").write_text(json.dumps(run_rec, indent=1))
    print(s[["dice", "dice_median", "iou", "precision", "recall", "detected", "central_slice_dice", "fp_slice_rate",
             "lesion_slices_wrong_place", "cases"]].head(30).to_string())


if __name__ == "__main__":
    main()
