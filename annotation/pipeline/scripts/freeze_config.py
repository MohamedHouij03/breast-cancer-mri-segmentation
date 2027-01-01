"""Freeze the selected setting in configs/pipeline.json and register the held-out decision rule.

    python scripts/freeze_config.py --key "<rule>|<output>|t<filter>" --role dev

Run this once, after the dev selection (scripts/compare_pipelines.py --rank) and before any held-out
scoring. It writes:
- `tracking` and `variant`: the parameters of the key, as scripts/annotate_acr5.py reads them;
- `selection`: the rule and the dev results of the selected setting and of v1;
- `validation`: the frozen key, v1, the decision rule (criteria checked by
  medsam_annotation/validation_gate.py), the registration time and the pipeline code hash;
- `previous_version`: the v1 config as it was.

It refuses to overwrite a config that already holds a registered decision rule.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation import validation_gate as gate  # noqa: E402

V1 = "last|baseline|hybrid|t0.7"
MARGIN = 0.05
CRITERIA = [
    {"role": "test_untouched", "metric": "vol_dice", "statistic": "mean_difference", "op": ">", "value": 0},
    {"role": "test_untouched", "metric": "vol_dice", "statistic": "ci_low", "op": ">", "value": 0},
    {"role": "test_untouched", "metric": "vol_lesion_detect_rate", "statistic": "mean_difference", "op": ">=", "value": -MARGIN},
    {"role": "test_untouched", "metric": "vol_lesion_slice_sens", "statistic": "mean_difference", "op": ">=", "value": -MARGIN},
    {"role": "test", "metric": "vol_dice", "statistic": "mean_difference", "op": ">", "value": 0},
    {"role": "test", "metric": "vol_lesion_detect_rate", "statistic": "mean_difference", "op": ">=", "value": -MARGIN},
    {"role": "test", "metric": "vol_lesion_slice_sens", "statistic": "mean_difference", "op": ">=", "value": -MARGIN},
]
SHOW = ["vol_dice", "vol_dice_median", "vol_iou", "vol_precision", "vol_recall", "vol_lesion_detect_rate",
        "vol_lesion_slice_sens", "vol_lesion_slice_wrong", "vol_fp_slice_rate", "vol_discontinuities", "dice"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--role", default="dev", choices=("dev", "test", "test_untouched"))
    args = ap.parse_args()
    path = ROOT / "configs" / "pipeline.json"
    old = json.loads(path.read_text())
    if "decision_rule" in old.get("validation", {}):
        sys.exit("configs/pipeline.json already holds a registered decision rule: a held-out rule is registered once")
    sel = pd.read_csv(ROOT / "results" / "audit" / f"selection_{args.role}.csv", index_col=0)
    if not bool(sel.loc[args.key, "selected"]):
        sys.exit(f"{args.key} is not the variant selected by the registered rule on {args.role}")
    st = gate.key_settings(args.key)
    tracking = {k: st[k] for k in ("reference", "top_k", "rule", "persistence") if k in st}
    tracking.update({k: st[k] for k in ("node", "offset", "secondary", "link", "max_gap") if k in st})
    now = datetime.now().strftime(gate.TIME)
    cfg = {
        "frozen_at": now,
        "method_label": "medsam_box_from_cv_candidates_" + args.key.replace("|", "_"),
        "tracking": tracking,
        "variant": {"reference": st["reference"], "output": st["output"], "min_agreement": st["min_agreement"]},
        "selection": {
            "rule": "docs/method.md, 'Whole-volume evaluation and balanced selection': eligible if per-lesion detection "
                    f"and lesion-slice sensitivity >= v1 - {MARGIN}, wrong-place lesion slices and lesion-free slices "
                    "marked <= v1; then the highest mean whole-volume Dice, ties within 0.005 by detection, then "
                    f"discontinuities; must beat v1. {int(sel.cases.max())} MAMA-MIA {args.role} cases.",
            "selected": args.key, "results": {k: {m: round(float(sel.loc[k, m]), 4) for m in SHOW if m in sel}
                                              for k in (args.key, V1)},
            "eligible_variants": int(sel.eligible.sum()), "variants": int(len(sel)),
        },
        "validation": {
            "frozen_key": args.key, "previous_key": V1, "registered_at": now, "code_sha256": gate.code_sha256(ROOT),
            "decision_rule": {
                "text": "untouched (60): paired mean whole-volume Dice difference > 0 with 95 % bootstrap CI lower bound > 0, "
                        f"and paired differences in per-lesion detection and lesion-slice sensitivity >= -{MARGIN}; "
                        f"confirmation (72): Dice difference > 0 and the same detection condition. Otherwise keep v1.",
                "criteria": CRITERIA,
                "bootstrap": {"resamples": 10000, "seed": 0, "level": 0.95},
                "reproduction": {"file": "results/medsam_validation/test_per_case.csv", "variant": "last|hybrid|t0.7"},
            },
            "held_out_variants": sorted({args.key.rsplit("|", 2)[0], "last|baseline", "first|baseline"}),
        },
        "previous_version": {k: old[k] for k in ("frozen_at", "method_label", "variant", "selection", "test_report_variants")
                             if k in old},
        "parameters": old["parameters"],
    }
    cfg["parameters"]["tracking"] = ("medsam_annotation/tracking.py: phase-persistent candidates pooled per slice, "
                                     "chosen per slice or along linked tracks; see `tracking`")
    path.write_text(json.dumps(cfg, indent=1))
    print(json.dumps({k: cfg[k] for k in ("frozen_at", "tracking", "variant")}, indent=1))
    print("held-out variants to score:", cfg["validation"]["held_out_variants"])


if __name__ == "__main__":
    main()
