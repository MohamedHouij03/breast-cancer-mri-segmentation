"""Check that the new in-process pipeline reproduces the original experiment exactly.

On ACR5_19 slice 13 (W0-W7) it compares the CV consensus and the 8 MedSAM masks with the masks
of the original run (experiments/original_medsam_2026-11-27/results/archived_2026-11-27/).

    python scripts/check_reproduction.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.medsam import MedSAM  # noqa: E402
from medsam_annotation.pipeline import annotate_slice  # noqa: E402

ARCH = ROOT / "experiments" / "original_medsam_2026-11-27" / "results" / "archived_2026-11-27"


def main():
    files = [ROOT / "data" / "raw" / f"ACR5_19_W{p}_13.jpg" for p in range(8)]
    gray = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    rgb = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]
    res = annotate_slice(gray, rgb, MedSAM(), ref_modes=("first",))["first"]
    ref_cv = cv2.imread(str(ARCH / "consensus" / "consensus_mask.png"), 0) > 0
    report = {"box": res["box"], "cv_consensus_identical": bool(np.array_equal(res["cv"], ref_cv)), "phases": {}}
    for p in range(8):
        ref = cv2.imread(str(ARCH / f"medsam_w{p}" / "medsam_mask.png"), 0) > 0
        m = res["medsam"][p]
        d = 2 * (m & ref_cv).sum() / (m.sum() + ref_cv.sum())
        report["phases"][f"W{p}"] = {"identical_to_original": bool(np.array_equal(m, ref)),
                                     "differing_pixels": int((m != ref).sum()), "dice_vs_cv_consensus": round(float(d), 4)}
    mc = cv2.imread(str(ARCH / "medsam_consensus" / "medsam_consensus.png"), 0) > 0
    report["medsam_consensus_identical"] = bool(np.array_equal(res["medsam_consensus"], mc))
    report["all_identical"] = (report["cv_consensus_identical"] and report["medsam_consensus_identical"]
                               and all(v["identical_to_original"] for v in report["phases"].values()))
    print(json.dumps(report, indent=1))
    return 0 if report["all_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
