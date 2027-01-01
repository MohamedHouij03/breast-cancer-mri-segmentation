"""Whole-volume MedSAM evaluation on MAMA-MIA (2026-12-29 audit, second round).

    python scripts/mamamia_volume_eval.py --role dev --variants "last|baseline" "first|k5|chain-score_enh|o0.4|s0.5"

This uses the same rules, boxes, MedSAM and outputs as scripts/mamamia_medsam_eval.py, but MedSAM
runs on every slice that any rule chooses, so every slice of the volume is scored. The metrics of
the earlier sampled-slice protocol are computed from the same masks, under the same column names,
so the earlier results can be checked case by case. Images are preprocessed in parallel; each one
is embedded alone, as before, so the masks are identical.

Whole-volume metrics (prefix `vol_`) are computed per case x rule x output x agreement filter, at
native resolution, against the expert mask. A slice whose mask is empty counts as no prediction.
- `dice`, `iou`, `precision`, `recall`; `ratio` = predicted / expert voxels.
- `detected`: some predicted voxel lies on the expert mask.
- `lesions`, `lesion_detect_rate`, `missed_lesion_rate`: an expert lesion is a 3D connected
  component of >= 20 voxels. It is detected if some predicted voxel lies on it.
- Of the expert lesion slices, the fraction with a prediction on the lesion (`lesion_slice_sens`),
  with no prediction (`lesion_slice_missed`), and with a prediction only elsewhere
  (`lesion_slice_wrong`, wrong place); `lesion_slice_gap`: unhit expert slices between two hit slices
  of the same lesion run (missing portions of a tracked lesion).
- `largest_lesion_detected`, `other_lesions_detect_rate`: the largest expert lesion, and the others
  (multiple lesions); `expert_mm3`, `expert_largest_mm3`: expert volumes.
- `fp_slice_rate`: the fraction of lesion-free slices with a prediction.
- `components`, `fp_components`: predicted 3D components, and those that touch no expert voxel.
- `main_correct`: the largest predicted 3D component touches the expert mask.
- Continuity:
  - `runs`: runs of consecutive predicted slices;
  - `jumps`: neighbouring predicted slices whose masks do not overlap;
  - `discontinuities` = jumps + the runs beyond the expert's own runs.
- On lesion slices with a hit:
  - mean slice precision and recall (`hit_precision`, `hit_recall`);
  - the fraction under-segmented (`under`: recall < 0.5 and precision >= 0.5);
  - the fraction over-segmented (`over`: precision < 0.5 and recall >= 0.5).
- `phase_agreement` (per rule): mean pairwise Dice between the per-phase MedSAM masks of a slice.

For `medsam_phase`, every metric is the mean over phases; `vol_dice_phase<k>` is phase k.

Held-out roles (`test`, `test_untouched`) are scored only with a frozen config and the frozen code,
and only once (`medsam_annotation/validation_gate.py`). The run is recorded in
`volume_<role>_run.json`.

Outputs, in results/audit/:
- `volume_<role>_cases.csv`: one row per case x variant;
- `volume_<role>_variants.csv`: means over cases;
- `volume_<role>_slices.csv`: one row per slice chosen by a rule: expert area, agreement, whether the
  box touches the lesion, box centre (fraction of the image), predicted area and overlap per output.
"""
import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from diagnose_tracking import load  # noqa: E402
from mamamia_medsam_eval import FILTERS, choices, parse, sample_slices, to_native  # noqa: E402
from medsam_annotation import validation_gate as gate  # noqa: E402
from medsam_annotation.paths import name_part  # noqa: E402
from medsam_annotation.consensus import box_from_mask, required_votes  # noqa: E402
from medsam_annotation.mamamia import MamaMiaCase  # noqa: E402
from medsam_annotation.medsam import preprocess  # noqa: E402
from medsam_annotation.tracking import full_mask  # noqa: E402

MIN_LESION_VOXELS = 20
STRUCT = np.ones((3, 3, 3), bool)


def _prep(img):
    return preprocess(np.repeat(img[:, :, None], 3, -1))[:, :, 0]


def unpack(b, shape):
    return np.unpackbits(b)[: int(np.prod(shape))].reshape(shape).astype(bool)


def n_runs(zs):
    s = set(zs)
    return sum(1 for z in s if z - 1 not in s)


def segment_case(case_id, role_dir, variants, medsam, prep):
    """GPU part: the MedSAM masks of every (slice, box) that any rule needs."""
    t0 = time.time()
    meta, _, _, proposals = load(role_dir / f"{case_id}.npz")
    P, Z, hw = meta["P"], meta["Z"], tuple(meta["hw"])
    chosen = choices(variants, P, Z, proposals)
    c = MamaMiaCase(case_id, ROOT / "data" / "mamamia")
    picks, jobs = {}, {}
    for name, (cz, ch) in chosen.items():
        picks[name] = {}
        for z, j in ch.items():
            cv = full_mask(cz[z][j], hw)
            box = tuple(int(v) for v in box_from_mask(cv, 5))
            picks[name][int(z)] = (np.packbits(cv), box)
            jobs.setdefault(int(z), set()).add(box)
    zs = sorted(jobs)
    it = prep.imap(_prep, (c.images[p, z] for z in zs for p in range(P)), chunksize=2)
    seg = {}
    for z in zs:
        emb = [medsam.embed_preprocessed(np.repeat(next(it)[:, :, None], 3, -1)) for _ in range(P)]
        for box in jobs[z]:
            seg[(z, box)] = np.packbits(np.stack([medsam.segment(e, list(box), hw[0], hw[1]) for e in emb]))
    gt = c.gt_native
    return {"case": case_id, "P": P, "Z": Z, "hw": hw, "gt": np.packbits(gt), "gt_shape": gt.shape,
            "spacing": tuple(float(v) for v in c.native_spacing),
            "picks": picks, "seg": seg, "embedded": len(zs) * P, "seconds_gpu": round(time.time() - t0, 1)}


def sampled_metrics(masks, agr, zs, gt_s, is_les, wt, central, nhw):
    """The earlier sampled-slice protocol (scripts/mamamia_medsam_eval.py), from the same masks."""
    out = {}
    a = np.array([agr.get(int(z), -1.0) for z in zs])
    for t in FILTERS:
        keep = a >= t
        st = np.zeros((len(zs), 3))
        for i, z in enumerate(zs):
            m = masks[int(z)] if (keep[i] and int(z) in masks) else np.zeros(nhw, bool)
            tp = int((m & gt_s[i]).sum())
            st[i] = [tp, int(m.sum()) - tp, int(gt_s[i].sum()) - tp]
        TP, FP, FN = (st * wt[:, None]).sum(0)
        sd = np.where(is_les, 2 * st[:, 0] / np.maximum(2 * st[:, 0] + st[:, 1] + st[:, 2], 1), np.nan)
        pred_any = st[:, 0] + st[:, 1] > 0
        emp = ~is_les
        out[t] = {"dice": 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0,
                  "iou": TP / (TP + FP + FN) if (TP + FP + FN) else 0.0,
                  "precision": TP / (TP + FP) if TP + FP else 0.0,
                  "recall": TP / (TP + FN) if TP + FN else 0.0, "detected": float(TP > 0),
                  "lesion_slice_dice": float(np.nanmean(sd)) if is_les.any() else np.nan,
                  "central_slice_dice": float(sd[central]) if is_les.any() else np.nan,
                  "fp_slice_rate": float((pred_any[emp] * wt[emp]).sum() / wt[emp].sum()) if emp.any() else np.nan,
                  "lesion_slices_wrong_place": float(np.mean([(pred_any[i] and st[i, 0] == 0)
                                                              for i in np.flatnonzero(is_les)])) if is_les.any() else np.nan}
    return out


def volume_metrics(masks, agr, ctx):
    gt, lab, lesions, gt_area, L, E, gt_runs = (ctx[k] for k in ("gt", "lab", "lesions", "gt_area", "L", "E", "gt_runs"))
    st, M = {}, {}
    for z, m in masks.items():
        a = int(m.sum())
        if not a:
            continue
        ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        st[z] = (a, int((m & gt[z]).sum()), set(np.unique(lab[z][m]).tolist()) - {0},
                 (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1))
        M[z] = m
    nxt = {z: bool((M[z] & M[z + 1]).any()) for z in st if z + 1 in st}
    G = int(gt_area.sum())
    out = {}
    for t in FILTERS:
        keep = sorted(z for z in st if agr[z] >= t)
        kept = set(keep)
        TP, PP = sum(st[z][1] for z in keep), sum(st[z][0] for z in keep)
        FP, FN = PP - TP, G - TP
        hit_l = set().union(*(st[z][2] for z in keep)) if keep else set()
        lz_hit = [z for z in L if z in kept and st[z][1] > 0]
        r = {"dice": 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0,
             "iou": TP / (TP + FP + FN) if (TP + FP + FN) else 0.0,
             "precision": TP / PP if PP else 0.0, "recall": TP / G if G else 0.0,
             "ratio": PP / G if G else np.nan, "detected": float(TP > 0), "lesions": len(lesions),
             "lesion_detect_rate": len(hit_l & lesions) / len(lesions) if lesions else np.nan,
             "lesion_slice_sens": len(lz_hit) / len(L) if len(L) else np.nan,
             "lesion_slice_missed": sum(z not in kept for z in L) / len(L) if len(L) else np.nan,
             "lesion_slice_wrong": sum(z in kept and st[z][1] == 0 for z in L) / len(L) if len(L) else np.nan,
             "fp_slice_rate": sum(z in kept for z in E) / len(E) if len(E) else np.nan}
        r["missed_lesion_rate"] = 1 - r["lesion_detect_rate"]
        others = lesions - {ctx["largest"]}
        r["largest_lesion_detected"] = float(ctx["largest"] in hit_l) if ctx["largest"] else np.nan
        r["other_lesions_detect_rate"] = len(hit_l & others) / len(others) if others else np.nan
        hz_all, gap = set(lz_hit), 0
        for seg_z in ctx["segments"]:                     # unhit slices between two hit slices of one lesion run
            hz = [z for z in seg_z if z in hz_all]
            if len(hz) >= 2:
                gap += sum(1 for z in seg_z if hz[0] < z < hz[-1] and z not in hz_all)
        r["lesion_slice_gap"] = gap / len(L) if len(L) else np.nan
        runs = n_runs(keep)
        jumps = sum(1 for z in keep if z + 1 in kept and not nxt[z])
        r.update(runs=runs, jumps=jumps, discontinuities=jumps + max(runs - gt_runs, 0))
        if keep:
            y0 = min(st[z][3][0] for z in keep)
            y1 = max(st[z][3][1] for z in keep)
            x0 = min(st[z][3][2] for z in keep)
            x1 = max(st[z][3][3] for z in keep)
            vol = np.zeros((keep[-1] - keep[0] + 1, y1 - y0, x1 - x0), bool)
            for z in keep:
                vol[z - keep[0]] = M[z][y0:y1, x0:x1]
            pl, pn = ndimage.label(vol, STRUCT)
            touching = set(np.unique(pl[gt[keep[0]:keep[-1] + 1, y0:y1, x0:x1]]).tolist()) - {0}
            sizes = np.bincount(pl.ravel(), minlength=pn + 1)
            sizes[0] = 0
            r.update(components=pn, fp_components=pn - len(touching), main_correct=float(int(np.argmax(sizes)) in touching))
        else:
            r.update(components=0, fp_components=0, main_correct=0.0)
        sp = [st[z][1] / st[z][0] for z in lz_hit]
        sr = [st[z][1] / gt_area[z] for z in lz_hit]
        r.update(hit_precision=float(np.mean(sp)) if sp else np.nan, hit_recall=float(np.mean(sr)) if sr else np.nan,
                 under=float(np.mean([q < 0.5 and p >= 0.5 for p, q in zip(sp, sr)])) if sp else np.nan,
                 over=float(np.mean([p < 0.5 and q >= 0.5 for p, q in zip(sp, sr)])) if sp else np.nan)
        out[t] = r
    return out


def score_case(pl):
    """CPU part: every metric of every rule x output x filter of one case."""
    t0 = time.time()
    case_id, P, hw, need = pl["case"], pl["P"], pl["hw"], required_votes(pl["P"])
    gt = unpack(pl["gt"], pl["gt_shape"])
    nhw = gt.shape[1:]
    lab = np.zeros(gt.shape, np.uint16)
    n = ndimage.label(gt, STRUCT, output=lab)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    gt_area = gt.sum((1, 2))
    L, E = np.flatnonzero(gt_area > 0), np.flatnonzero(gt_area == 0)
    lesions = {i for i in range(1, n + 1) if sizes[i] >= MIN_LESION_VOXELS}
    largest = max(lesions, key=lambda i: sizes[i]) if lesions else 0
    segments = np.split(L, np.flatnonzero(np.diff(L) > 1) + 1) if len(L) else []
    ctx = {"gt": gt, "lab": lab, "lesions": lesions, "largest": largest, "segments": [x.tolist() for x in segments],
           "gt_area": gt_area, "L": L, "E": E, "gt_runs": n_runs(L.tolist())}
    voxel_mm3 = float(np.prod(pl["spacing"]))
    les_s, emp_s, w_les, w_emp = sample_slices(gt, case_id)
    zs = np.concatenate([les_s, emp_s]).astype(int)
    is_les = np.r_[np.ones(len(les_s), bool), np.zeros(len(emp_s), bool)]
    wt = np.r_[np.full(len(les_s), w_les), np.full(len(emp_s), w_emp)]
    gt_s = gt[zs]
    central = int(np.argmax(np.where(is_les, gt_s.sum((1, 2)), -1)))
    rows, srows = [], []
    outputs = ["cv", "medsam_consensus", "hybrid"] + list(range(P))       # ints: medsam_phase, phase k
    for name, pk in pl["picks"].items():
        agr, pa = {}, []
        for z, (cvb, box) in pk.items():
            cv = unpack(cvb, hw)
            ms = unpack(pl["seg"][(z, box)], (P,) + hw)
            mc = ms.sum(0) >= need
            s = mc.sum() + cv.sum()
            agr[z] = 2 * (mc & cv).sum() / s if s else 1.0
            d = [2 * (ms[i] & ms[j]).sum() / (ms[i].sum() + ms[j].sum())
                 for i in range(P) for j in range(i + 1, P) if ms[i].sum() + ms[j].sum()]
            if d:
                pa.append(np.mean(d))
            g = gt[z]
            H, W = nhw
            sy, sx = H / hw[0], W / hw[1]
            x1, y1, x2, y2 = box
            row = {"case": case_id, "rule": name, "z": z, "gt_area": int(gt_area[z]), "agreement": float(agr[z]),
                   "box_hits_lesion": bool(g[int(y1 * sy):int(np.ceil(y2 * sy)), int(x1 * sx):int(np.ceil(x2 * sx))].any()),
                   "box_cy": (y1 + y2) / 2 / hw[0], "box_cx": (x1 + x2) / 2 / hw[1]}
            for o, m in (("cv", cv), ("medsam_consensus", mc), ("hybrid", mc & cv)):
                mn = to_native(m, nhw)
                a, tp = int(mn.sum()), int((mn & g).sum())
                row.update({f"area_{o}": a, f"tp_{o}": tp, f"dice_{o}": 2 * tp / (a + gt_area[z]) if a + gt_area[z] else np.nan})
            row["dice_best_phase"] = max(2 * int((to_native(ms[k], nhw) & g).sum()) / max(1, int(to_native(ms[k], nhw).sum()) + gt_area[z])
                                         for k in range(P)) if gt_area[z] else np.nan
            srows.append(row)
        res = {}
        for o in outputs:                       # one output at a time keeps the memory small
            nat = {}
            for z, (cvb, box) in pk.items():
                cv = unpack(cvb, hw)
                ms = unpack(pl["seg"][(z, box)], (P,) + hw)
                if o == "cv":
                    m = cv
                elif isinstance(o, int):
                    m = ms[o]
                else:
                    mc = ms.sum(0) >= need
                    m = mc if o == "medsam_consensus" else mc & cv
                nat[z] = to_native(m, nhw)
            res[o] = (sampled_metrics(nat, agr, zs, gt_s, is_les, wt, central, nhw), volume_metrics(nat, agr, ctx))
            del nat
        results = {o: res[o] for o in ("cv", "medsam_consensus", "hybrid")}
        ph = [res[k] for k in range(P)]
        for t in FILTERS:
            per = {o: ({**s[t], **{f"vol_{k}": v for k, v in vm[t].items()}}) for o, (s, vm) in results.items()}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mp = {k: float(np.mean([s[t][k] for s, _ in ph])) for k in ph[0][0][t]}
                mp.update({f"vol_{k}": float(np.nanmean([vm[t][k] for _, vm in ph])) for k in ph[0][1][t]})
            mp.update({f"vol_dice_phase{k}": ph[k][1][t]["dice"] for k in range(P)})
            per["medsam_phase"] = mp
            for o, row in per.items():
                row.update(case=case_id, collection=case_id.split("_")[0], variant=f"{name}|{o}|t{t}", rule=name,
                           output=o, filter=t, phases=P, phase_agreement=float(np.mean(pa)) if pa else np.nan,
                           expert_lesions=len(ctx["lesions"]), expert_voxels=int(gt_area.sum()),
                           expert_mm3=round(int(gt_area.sum()) * voxel_mm3, 1),
                           expert_largest_mm3=round(float(sizes[largest]) * voxel_mm3, 1) if largest else 0.0,
                           expert_slices=len(L), slices=int(pl["Z"]))
                rows.append(row)
    return rows, srows, {"case": case_id, "P": P, "Z": pl["Z"], "embedded": pl["embedded"],
                         "seconds_gpu": pl["seconds_gpu"], "seconds_scoring": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--tag", default="", type=name_part)
    ap.add_argument("--resume", action="store_true", help="keep the cases already in the cases CSV")
    ap.add_argument("--prep-workers", type=int, default=6)
    ap.add_argument("--score-workers", type=int, default=3)
    ap.add_argument("--cases", nargs="*", help="only these cases (not for held-out roles)")
    args = ap.parse_args()
    role_dir = ROOT / "outputs" / "mamamia_bank" / args.role
    variants = {v: parse(v) for v in args.variants}
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"volume_{args.role}{args.tag}"
    run_rec = None
    if args.role in gate.ROLES:                      # held out: frozen config and code, scored once
        if args.tag:
            sys.exit("no --tag for a held-out role")
        cfg = json.loads((ROOT / "configs" / "pipeline.json").read_text())
        run_rec = gate.require_frozen(cfg, ROOT, args.role, args.variants, out)
        (out / f"{tag}_run.json").write_text(json.dumps(run_rec, indent=1))
    all_rows, all_slices, done = [], [], set()
    if args.resume and (out / f"{tag}_cases.csv").exists():
        prev = pd.read_csv(out / f"{tag}_cases.csv")
        if set(prev.rule) != set(args.variants):
            sys.exit("--resume: the variants differ from the existing run")
        all_rows = prev.to_dict("records")
        all_slices = pd.read_csv(out / f"{tag}_slices.csv").to_dict("records")
        done = set(prev.case)
        print(f"resuming: {len(done)} cases done", flush=True)
    files = [f for f in sorted(role_dir.glob("*.npz")) if f.stem not in done]
    if args.cases:
        if run_rec is not None:
            sys.exit("--cases is not allowed for a held-out role")
        files = [f for f in files if f.stem in args.cases]
    from medsam_annotation.medsam import MedSAM
    medsam = MedSAM()

    def collect(res, n):
        rows, srows, info = res.get()
        all_rows.extend(rows)
        all_slices.extend(srows)
        print(f"[{n}/{len(files) + len(done)}]", info, flush=True)
        pd.DataFrame(all_rows).to_csv(out / f"{tag}_cases.csv", index=False)
        pd.DataFrame(all_slices).to_csv(out / f"{tag}_slices.csv", index=False)

    t_all, n = time.time(), len(done)
    with Pool(args.prep_workers) as prep, Pool(args.score_workers) as score:
        pending = []
        for f in files:
            pending.append(score.apply_async(score_case, (segment_case(f.stem, role_dir, variants, medsam, prep),)))
            while pending and (pending[0].ready() or len(pending) > args.score_workers):
                n += 1
                collect(pending.pop(0), n)
        for p in pending:
            n += 1
            collect(p, n)
    df = pd.DataFrame(all_rows)
    g = df.groupby("variant")
    s = g.mean(numeric_only=True).assign(dice_median=g.dice.median(), vol_dice_median=g.vol_dice.median(),
                                         cases=g.size())
    s = s.sort_values("vol_dice", ascending=False).round(4)
    s.to_csv(out / f"{tag}_variants.csv")
    if run_rec is not None:
        run_rec.update(completed=True, finished_at=time.strftime(gate.TIME), cases=len(set(df.case)))
        (out / f"{tag}_run.json").write_text(json.dumps(run_rec, indent=1))
    print(s[["vol_dice", "vol_dice_median", "vol_precision", "vol_recall", "vol_lesion_detect_rate", "vol_lesion_slice_sens",
             "vol_lesion_slice_wrong", "vol_fp_slice_rate", "vol_discontinuities", "dice", "cases"]].head(30).to_string())
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
