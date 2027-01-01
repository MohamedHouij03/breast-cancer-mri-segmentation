"""Compare MedSAM pipeline variants on MAMA-MIA whole volumes (results of scripts/mamamia_volume_eval.py).

    python scripts/compare_pipelines.py --role dev --rank
    python scripts/compare_pipelines.py --role test_untouched --a "last|baseline|hybrid|t0.7" --b "<frozen key>"

`--rank` applies the registered selection rule (docs/method.md) to every variant of the role. The
reference is `--a` (default: v1). It writes results/audit/selection_<role>.csv and prints a markdown
table.

`--a/--b` compares two variants on the same cases. For each metric it gives the means, the absolute
and relative difference (b − a), a paired 95 % bootstrap CI over cases, the Wilcoxon signed-rank p
value, and the number of cases where b is better or worse. It then breaks the results down by
collection, by lesion size and for multiple lesions. It analyses whether the change comes from
better segmentation or from suppressing predictions. It also lists the largest per-case gains and
losses.

Only aggregate numbers and public MAMA-MIA case ids are printed.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
V1 = "last|baseline|hybrid|t0.7"
# (label, column, direction): +1 higher is better, -1 lower is better, 0 neither
METRICS = [
    ("Mean Dice", "vol_dice", 1), ("Median Dice", "vol_dice@median", 1), ("IoU", "vol_iou", 1),
    ("Precision", "vol_precision", 1), ("Recall", "vol_recall", 1),
    ("Lesion detection (per expert lesion)", "vol_lesion_detect_rate", 1),
    ("Cases with the lesion touched", "vol_detected", 1),
    ("Lesion-slice sensitivity", "vol_lesion_slice_sens", 1),
    ("Incorrect localization (lesion slices marked only elsewhere)", "vol_lesion_slice_wrong", -1),
    ("Largest predicted component off the lesion", "main_wrong", -1),
    ("False-positive slice rate", "vol_fp_slice_rate", -1),
    ("False-positive 3D components per case", "vol_fp_components", -1),
    ("Missed lesion rate", "vol_missed_lesion_rate", -1),
    ("Missed lesion slices (no prediction)", "vol_lesion_slice_missed", -1),
    ("Gaps inside a tracked lesion (share of lesion slices)", "vol_lesion_slice_gap", -1),
    ("Spatial discontinuities per case", "vol_discontinuities", -1),
    ("Hit slices: recall (boundary completeness)", "vol_hit_recall", 1),
    ("Hit slices: precision", "vol_hit_precision", 1),
    ("Hit slices under-segmented", "vol_under", -1), ("Hit slices over-segmented", "vol_over", -1),
    ("Predicted / expert volume", "vol_ratio", 0),
    ("Agreement between per-phase MedSAM masks", "phase_agreement", 0),
    ("Dice, earlier sampled-slice protocol", "dice", 1),
]


def md(df):
    cells = [[str(i)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r] for i, r in zip(df.index, df.to_numpy())]
    head = "| variant | " + " | ".join(df.columns) + " |\n|---" + "|---" * len(df.columns) + "|\n"
    return head + "\n".join("| " + " | ".join(c) + " |" for c in cells)


def load(role):
    df = pd.read_csv(ROOT / "results" / "audit" / f"volume_{role}_cases.csv")
    df["main_wrong"] = np.where(df.vol_components > 0, 1 - df.vol_main_correct, np.nan)
    return df


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.quantile(m, [0.025, 0.975])


def paired_table(A, B):
    lines = ["| Metric | a | b | b − a | relative | paired 95 % CI | Wilcoxon p | b better / worse (cases) |",
             "|---|---|---|---|---|---|---|---|"]
    for label, col, dirn in METRICS:
        median = col.endswith("@median")
        c = col.split("@")[0]
        if c not in A:
            continue
        ok = A[c].notna() & B[c].notna()
        a, b = A[c][ok].to_numpy(float), B[c][ok].to_numpy(float)
        if not len(a):
            continue
        ma, mb = (np.median(a), np.median(b)) if median else (a.mean(), b.mean())
        d = b - a
        rel = f"{(mb - ma) / abs(ma):+.0%}" if ma else "n/a"
        if median:
            ci, p, bw = "", "", ""
        else:
            lo, hi = boot_ci(d)
            ci = f"[{lo:+.3f}, {hi:+.3f}]"
            try:
                p = f"{wilcoxon(b, a).pvalue:.3g}" if np.any(d) else "1"
            except ValueError:
                p = "n/a"
            better = (d > 0).sum() if dirn >= 0 else (d < 0).sum()
            worse = (d < 0).sum() if dirn >= 0 else (d > 0).sum()
            bw = f"{better} / {worse}" if dirn else ""
        n = "" if ok.all() else f" (n={ok.sum()})"
        lines.append(f"| {label}{n} | {ma:.3f} | {mb:.3f} | {mb - ma:+.3f} | {rel} | {ci} | {p} | {bw} |")
    return "\n".join(lines)


def breakdown(A, B):
    out = ["", "**By collection**", "",
           "| collection | cases | Dice a | Dice b | detection a | detection b | wrong place a | wrong place b | FP slices a | FP slices b |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for col, ga in A.groupby("collection"):
        gb = B.loc[ga.index]
        out.append(f"| {col} | {len(ga)} | {ga.vol_dice.mean():.3f} | {gb.vol_dice.mean():.3f} | "
                   f"{ga.vol_lesion_detect_rate.mean():.0%} | {gb.vol_lesion_detect_rate.mean():.0%} | "
                   f"{ga.vol_lesion_slice_wrong.mean():.0%} | {gb.vol_lesion_slice_wrong.mean():.0%} | "
                   f"{ga.vol_fp_slice_rate.mean():.0%} | {gb.vol_fp_slice_rate.mean():.0%} |")
    q = pd.qcut(A.expert_largest_mm3, 3, labels=["small", "medium", "large"])
    out += ["", "**By size of the largest expert lesion (tertiles of these cases)**", "",
            "| size | cases | volume range (mm³) | Dice a | Dice b | detection a | detection b | slice sensitivity a | slice sensitivity b |",
            "|---|---|---|---|---|---|---|---|---|"]
    for s in ["small", "medium", "large"]:
        i = q[q == s].index
        a, b = A.loc[i], B.loc[i]
        out.append(f"| {s} | {len(i)} | {a.expert_largest_mm3.min():.0f}–{a.expert_largest_mm3.max():.0f} | "
                   f"{a.vol_dice.mean():.3f} | {b.vol_dice.mean():.3f} | {a.vol_lesion_detect_rate.mean():.0%} | "
                   f"{b.vol_lesion_detect_rate.mean():.0%} | {a.vol_lesion_slice_sens.mean():.0%} | {b.vol_lesion_slice_sens.mean():.0%} |")
    m = A.index[A.expert_lesions >= 2]
    if len(m):
        out += ["", f"**Multiple expert lesions** ({len(m)} cases with >= 2 lesions of >= 20 voxels)", "",
                f"- largest lesion detected: a {A.loc[m].vol_largest_lesion_detected.mean():.0%}, "
                f"b {B.loc[m].vol_largest_lesion_detected.mean():.0%}",
                f"- other lesions detected: a {A.loc[m].vol_other_lesions_detect_rate.mean():.0%}, "
                f"b {B.loc[m].vol_other_lesions_detect_rate.mean():.0%}"]
    return "\n".join(out)


def suppression(A, B):
    da, db = A.vol_detected > 0, B.vol_detected > 0
    both = da & db
    la = (A.vol_lesion_detect_rate * A.vol_lesions).sum()
    lb = (B.vol_lesion_detect_rate * B.vol_lesions).sum()
    out = ["", "**Better segmentation or suppressed predictions?**", "",
           f"- Cases where the lesion is touched: both {both.sum()}, only a {(da & ~db).sum()}, only b {(~da & db).sum()}, "
           f"neither {(~da & ~db).sum()}.",
           f"- Expert lesions detected: a {la:.0f}, b {lb:.0f} of {A.vol_lesions.sum():.0f}.",
           f"- On the {both.sum()} cases that both touch: Dice a {A[both].vol_dice.mean():.3f}, b {B[both].vol_dice.mean():.3f}; "
           f"recall a {A[both].vol_recall.mean():.3f}, b {B[both].vol_recall.mean():.3f}; "
           f"precision a {A[both].vol_precision.mean():.3f}, b {B[both].vol_precision.mean():.3f}.",
           f"- All cases: mean recall change {(B.vol_recall - A.vol_recall).mean():+.3f} (expert voxels found); "
           f"mean precision change {(B.vol_precision - A.vol_precision).mean():+.3f}; "
           f"lesion-free slices marked {A.vol_fp_slice_rate.mean():.0%} → {B.vol_fp_slice_rate.mean():.0%}; "
           f"lesion slices hit {A.vol_lesion_slice_sens.mean():.0%} → {B.vol_lesion_slice_sens.mean():.0%}."]
    return "\n".join(out)


def per_case(A, B, k=6):
    d = (B.vol_dice - A.vol_dice).sort_values()
    out = ["", f"**Per case** (Dice b − a): better {(d > 0.01).sum()}, worse {(d < -0.01).sum()}, "
           f"within ±0.01 {(d.abs() <= 0.01).sum()} of {len(d)}", "",
           "| case | Dice a | Dice b | b − a | lesions detected a / b | lesion slices hit a / b | lesion-free slices marked a / b |",
           "|---|---|---|---|---|---|---|"]
    for c in list(d.index[:k]) + list(d.index[-k:][::-1]):
        a, b = A.loc[c], B.loc[c]
        out.append(f"| {c} | {a.vol_dice:.3f} | {b.vol_dice:.3f} | {d[c]:+.3f} | {a.vol_lesion_detect_rate:.0%} / "
                   f"{b.vol_lesion_detect_rate:.0%} | {a.vol_lesion_slice_sens:.0%} / {b.vol_lesion_slice_sens:.0%} | "
                   f"{a.vol_fp_slice_rate:.0%} / {b.vol_fp_slice_rate:.0%} |")
    return "\n".join(out)


def compare(df, a, b):
    A = df[df.variant == a].set_index("case")
    B = df[df.variant == b].set_index("case").loc[A.index]
    head = f"a = `{a}`, b = `{b}`, {len(A)} cases (whole volumes, expert masks).\n\n"
    return head + paired_table(A, B) + "\n" + breakdown(A, B) + "\n" + suppression(A, B) + "\n" + per_case(A, B)


def rank(df, ref, margin=0.05):
    g = df.groupby("variant")
    s = g.mean(numeric_only=True)
    s["vol_dice_median"] = g.vol_dice.median()
    s["cases"] = g.size()
    r = s.loc[ref]
    s["eligible"] = ((s.vol_lesion_detect_rate >= r.vol_lesion_detect_rate - margin)
                     & (s.vol_lesion_slice_sens >= r.vol_lesion_slice_sens - margin)
                     & (s.vol_lesion_slice_wrong <= r.vol_lesion_slice_wrong)
                     & (s.vol_fp_slice_rate <= r.vol_fp_slice_rate))
    el = s[s.eligible & (s.index != ref)].sort_values("vol_dice", ascending=False)
    pick = None
    if len(el) and el.vol_dice.iloc[0] > r.vol_dice:
        near = el[el.vol_dice >= el.vol_dice.iloc[0] - 0.005]
        pick = near.sort_values(["vol_lesion_detect_rate", "vol_discontinuities"], ascending=[False, True]).index[0]
    s["selected"] = s.index == pick
    return s.sort_values("vol_dice", ascending=False), pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--a", default=V1)
    ap.add_argument("--b")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    df = load(args.role)
    if args.rank:
        s, pick = rank(df, args.a)
        s.to_csv(ROOT / "results" / "audit" / f"selection_{args.role}.csv")
        cols = ["vol_dice", "vol_dice_median", "vol_precision", "vol_recall", "vol_lesion_detect_rate", "vol_lesion_slice_sens",
                "vol_lesion_slice_wrong", "vol_fp_slice_rate", "vol_discontinuities", "vol_hit_recall", "eligible"]
        show = pd.concat([s.loc[[args.a]], s.head(args.top)])
        print(md(show[cols]))
        print(f"\nreference {args.a}; eligible {int(s.eligible.sum()) - int(s.loc[args.a, 'eligible'])}; selected: {pick}")
    if args.b:
        print(compare(df, args.a, args.b))


if __name__ == "__main__":
    main()
