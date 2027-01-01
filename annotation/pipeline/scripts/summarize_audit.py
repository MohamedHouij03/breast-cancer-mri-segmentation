"""Write the audit report: results/audit/summary.md (project) and qc/qc_report.md (dataset, no images).

    python scripts/summarize_audit.py --dataset ../annotated_dataset

Sources (all produced by the audit scripts; nothing is re-computed here except paired statistics):
- results/audit/funnel_dev.csv, tracking_dev_variants.csv, tracking_dev_pool_variants.csv: CV-level root-cause study;
- results/audit/medsam_<role>_cases.csv: MedSAM scores per case for dev, test (confirmation) and test_untouched;
- results/audit/before/summary.json and after/summary.json: ACR5 automatic audit before and after;
- results/audit/after/before_after_slices.csv: per-slice change of the ACR5 masks;
- the dataset's annotations.csv: status, empty reasons, review flags.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.paths import inside_annotation  # noqa: E402

AUDIT = ROOT / "results" / "audit"
METRICS = ["dice", "iou", "precision", "recall", "detected", "lesion_slices_wrong_place", "fp_slice_rate"]
NAMES = {"dice": "Dice", "iou": "IoU", "precision": "precision", "recall": "recall", "detected": "lesion detected",
         "lesion_slices_wrong_place": "lesion slices marked in the wrong place", "fp_slice_rate": "lesion-free slices marked"}


def md(df, digits=3):
    cols = list(df.columns)
    out = "| " + " | ".join([df.index.name or ""] + cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    for i, r in df.iterrows():
        out += "| " + " | ".join([str(i)] + [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
                                             for v in r]) + " |\n"
    return out


def paired(cases, a, b, seed=0):
    """Per-case difference b - a in Dice: mean, bootstrap 95 % CI, Wilcoxon p, wins."""
    x = cases[cases.variant == a].set_index("case").dice
    y = cases[cases.variant == b].set_index("case").dice
    d = (y - x.reindex(y.index)).dropna()
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d.values, len(d)).mean() for _ in range(10000)]
    p = wilcoxon(d.values).pvalue if (d != 0).any() else 1.0
    return {"cases": len(d), "mean_diff": d.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
            "wilcoxon_p": p, "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def role_table(role, keys):
    f = AUDIT / f"medsam_{role}_cases.csv"
    if not f.exists():
        return None, None, None
    c = pd.read_csv(f)
    c = c[c.variant.isin(keys)]
    t = c.groupby("variant")[METRICS].mean().reindex(keys)
    t["dice_median"] = c.groupby("variant").dice.median().reindex(keys)
    t["cases"] = c.groupby("variant").size().reindex(keys)
    t.index.name = "variant"
    by = c.pivot_table(index="collection", columns="variant", values="dice", aggfunc="mean")[keys]
    by["cases"] = c[c.variant == keys[0]].groupby("collection").size()
    return t.rename(columns=NAMES), by, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT.parent / "annotated_dataset")
    args = ap.parse_args()
    args.dataset = inside_annotation(args.dataset)
    cfg = json.loads((ROOT / "configs" / "pipeline.json").read_text())
    val = cfg["validation"]
    frozen, prev = val["frozen_key"], val["previous_key"]
    keys = [prev, frozen]
    s = ["# Annotation audit, 2026-12-29: root causes, correction and validation\n",
         "All scores are against MAMA-MIA expert masks. ACR5 has no expert masks: its audit is automatic and checks "
         "consistency only, not accuracy. Nothing here is a clinical validation.\n"]

    # 1. root causes
    fn = pd.read_csv(AUDIT / "funnel_dev.csv")
    s.append("## 1. Root causes (54 MAMA-MIA dev cases, CV level, no MedSAM)\n")
    s.append(f"Where the original pipeline loses the {len(fn)} expert lesion slices (share of lesion slices):\n")
    steps = {"gt_in_roi": "lesion inside the breast ROI (> 50 %)", "any_top3": "some top-3 proposal of some phase touches it",
             "any_top5": "some top-5 proposal touches it", "persistent_first": "a phase-persistent candidate touches it (reference W0)",
             "persistent_last": "a phase-persistent candidate touches it (reference last phase)",
             "chosen_first": "the original choice touches it (reference W0)", "chosen_last": "the original choice touches it (reference last phase)"}
    f2 = fn.assign(gt_in_roi=fn.gt_in_roi > 0.5)
    s.append("| step | share |\n|---|---|\n" + "".join(f"| {v} | {f2[k].mean():.3f} |\n" for k, v in steps.items()) + "\n")
    tv = pd.read_csv(AUDIT / "tracking_dev_variants.csv", index_col=0)
    cols = ["dice", "dice_median", "precision", "recall", "detected", "lesion_slices_wrong_place", "fp_slice_rate",
            "jumps_per_predicted_slice"]
    sel = [v for v in ["last|baseline", "first|baseline", "last|k3|score_enh", "first|k5|score_enh"] if v in tv.index]
    sel += list(tv.index[:5])
    pool = AUDIT / "tracking_dev_pool_variants.csv"
    if pool.exists():
        pv = pd.read_csv(pool, index_col=0)
        sel_p = [v for v in pv.index[:5] if v not in tv.index]
        t = pd.concat([tv.loc[sel, cols], pv.loc[sel_p, cols]])
    else:
        t = tv.loc[sel, cols]
    t.index.name = "rule (CV masks only)"
    s.append("CV-level localization rules (mean over cases; selection data, not a test):\n\n" + md(t) + "\n")

    # 2. MedSAM: dev selection, confirmation, untouched test
    names = {"dev": "Dev (54 cases): selection", "test": "Confirmation set (72 cases, the earlier held-out test)",
             "test_untouched": "Untouched test (60 cases, chosen before download, scored once after the freeze)"}
    s.append("## 2. MedSAM pipeline on MAMA-MIA: before (v1) vs after (v2)\n")
    s.append(f"- before: `{prev}` (the dataset delivered on 2026-12-29 00:38);\n- after: `{frozen}` (frozen {cfg['frozen_at']}).\n")
    for role, title in names.items():
        t, by, c = role_table(role, keys)
        if t is None:
            s.append(f"### {title}\n\nnot scored.\n")
            continue
        s.append(f"### {title}\n\n" + md(t) + "\nMean Dice per collection:\n\n" + md(by) + "\n")
        pr = paired(c, prev, frozen)
        s.append(f"Paired per-case Dice difference (after - before): {pr['mean_diff']:+.3f} "
                 f"(bootstrap 95 % CI {pr['ci_low']:+.3f} to {pr['ci_high']:+.3f}; Wilcoxon p = {pr['wilcoxon_p']:.2g}); "
                 f"better in {pr['better']} cases, worse in {pr['worse']} of {pr['cases']}.\n")
    s.append("Whole-volume scores are estimated from sampled slices (up to 10 lesion and 10 lesion-free slices per case, "
             "weighted back), as in the v1 validation.\n")

    # 3. ACR5
    ds = args.dataset
    before = json.loads((AUDIT / "before" / "summary.json").read_text())
    after = json.loads((AUDIT / "after" / "summary.json").read_text())
    rows = {"images with a lesion mask": ("positive_images",), "slice positions with a mask": ("positive_slices",),
            "patients with more than one positive run": ("patients_with_more_than_one_run",),
            "median mask area (px)": ("positive_mask_area_median",)}
    tab = "| ACR5 (2,041 images, 256 slice positions) | before | after |\n|---|---|---|\n"
    tab += "".join(f"| {k} | {before[v[0]]} | {after[v[0]]} |\n" for k, v in rows.items())
    tab += "".join(f"| slice flag: {k} | {before['slice_flags'][k]} | {after['slice_flags'][k]} |\n" for k in before["slice_flags"])
    tab += "".join(f"| image flag on masks: {k} | {before['image_flags_on_positive_images'][k]} | "
                   f"{after['image_flags_on_positive_images'][k]} |\n" for k in before["image_flags_on_positive_images"])
    ch = pd.read_csv(AUDIT / "after" / "before_after_slices.csv")
    pa = pd.read_csv(AUDIT / "after" / "patient_audit.csv").set_index("patient")
    pb = pd.read_csv(AUDIT / "before" / "patient_audit.csv").set_index("patient")
    per = pd.DataFrame({"slices": pa.slices, "positive before": pb.positive_slices, "positive after": pa.positive_slices,
                        "runs before": pb.runs, "runs after": pa.runs})
    chp = ch.pivot_table(index="patient", columns="change", values="slice", aggfunc="count", fill_value=0)
    per = per.join(chp)
    per.index.name = "patient"
    ann = pd.read_csv(ds / "annotations.csv")
    sl = ann.drop_duplicates(["patient", "slice"])
    rank = ann.review_priority.map({"high": 2, "medium": 1, "low": 0})
    worst = rank.groupby([ann.patient, ann.slice]).max().map({2: "high", 1: "medium", 0: "low"}).rename("priority")
    sl = sl.set_index(["patient", "slice"]).join(worst).reset_index()
    status = sl.groupby(["status", "empty_reason"], dropna=False).size().rename("slice positions").to_frame()
    status.index = [f"{a} ({b})" if isinstance(b, str) and b else a for a, b in status.index]
    status.index.name = "status"
    prio = sl.groupby(["priority", "status"]).size().unstack(fill_value=0)
    prio.index.name = "review priority (slices)"
    changes = ch.change.value_counts().rename("slice positions").to_frame()
    changes.index.name = "change"
    acr5 = ("## 3. ACR5: automatic audit before and after\n\n"
            "The same audit (`scripts/audit_acr5.py`) ran on the dataset before and after the correction.\n\n" + tab +
            "\nChange of each slice position (union over phases; kept = Dice(old, new) >= 0.5):\n\n" + md(changes, 0) +
            "\nSlice status in the new dataset:\n\n" + md(status, 0) + "\n" + md(prio, 0) + "\n")
    s.append(acr5 + "Per-patient details are in the dataset's `qc/qc_report.md` (kept out of Git).\n")
    unresolved = sl[sl.priority == "high"].sort_values(["patient", "slice"])
    flags = ann.groupby(["patient", "slice"]).review_flags.apply(
        lambda x: ";".join(sorted({f for v in x.dropna() for f in v.split(";") if f})))
    unresolved = unresolved.set_index(["patient", "slice"]).join(flags.rename("flags")).reset_index()
    lst = "| patient | slice | status | flags |\n|---|---|---|---|\n" + "".join(
        f"| {r.patient} | {r.slice} | {r.status}{' (' + r.empty_reason + ')' if isinstance(r.empty_reason, str) else ''} | {r.flags} |\n"
        for r in unresolved.itertuples())
    s.append(f"### Unresolved annotations\n\n{len(unresolved)} slice positions have high review priority. They are listed in "
             "the dataset's `qc/qc_report.md`, with the reasons.\n")
    (AUDIT / "summary.md").write_text("\n".join(s), encoding="utf-8")
    qc = ["# ACR5 annotation QC report\n",
          f"Pipeline `{cfg['method_label']}` (frozen {cfg['frozen_at']}). Automatic pseudo-labels: no expert has validated "
          "them. An empty mask is never a confirmed negative.\n",
          acr5, "Per patient:\n\n" + md(per, 0) + "\n",
          f"## Unresolved annotations (high review priority, {len(unresolved)} slice positions)\n\n"
          "Check these first in `overlays/_summary/` and `qc/before_after/`, or in 3D Slicer.\n\n" + lst]
    (ds / "qc").mkdir(exist_ok=True)
    (ds / "qc" / "qc_report.md").write_text("\n".join(qc), encoding="utf-8")
    print((AUDIT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
