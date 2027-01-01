"""Does the anatomy move between the DCE phases of a slice? This decides whether one mask per slice
position (the same mask for every phase) is appropriate.

    python scripts/phase_motion.py [--images ../annotated_dataset/images] [--mamamia-role dev]

For every slice position, each phase is compared with the reference phase by rigid phase
correlation (OpenCV, Hanning window): the in-plane translation in pixels and its peak response.
- ACR5: every slice position, against the last phase. The last post-contrast phases look most alike;
  W0 is also compared, but its contrast differs.
- MAMA-MIA (optional): the expert lesion slices of the cases of one role. These are rendered as in
  the evaluation, at 0.8 mm per pixel, against the first post-contrast phase (index 1).

Writes results/audit/phase_motion_acr5.csv and phase_motion_mamamia_<role>.csv. Only the numbers
are written, no images.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.paths import inside_annotation  # noqa: E402

NAME = re.compile(r"^(?P<patient>ACR5_\d+)_W(?P<phase>\d)_(?P<slice>\d+)\.jpg$")


def shift(ref, img):
    a, b = ref.astype(np.float32), img.astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a - a.mean(), b - b.mean(), win)
    return dx, dy, resp


def acr5(folder: Path):
    idx = defaultdict(dict)
    for f in folder.rglob("ACR5_*.jpg"):
        m = NAME.match(f.name)
        if m:
            idx[(m["patient"], int(m["slice"]))][int(m["phase"])] = f
    rows = []
    for (patient, s), ph in sorted(idx.items()):
        ref_p = max(ph)
        ref = cv2.imread(str(ph[ref_p]), cv2.IMREAD_GRAYSCALE)
        for p, f in sorted(ph.items()):
            if p == ref_p:
                continue
            dx, dy, r = shift(ref, cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
            rows.append({"patient": patient, "slice": s, "phase": p, "ref_phase": ref_p, "dx": dx, "dy": dy,
                         "shift_px": float(np.hypot(dx, dy)), "response": r, "h": ref.shape[0], "w": ref.shape[1]})
    return pd.DataFrame(rows)


def mamamia(role: str):
    import json
    from medsam_annotation.mamamia import MamaMiaCase
    cases = json.loads((ROOT / "configs" / "mamamia_cases.json").read_text())[role]
    rows = []
    for case in cases:
        c = MamaMiaCase(case, ROOT / "data" / "mamamia")
        les = np.flatnonzero(c.gt_native.sum((1, 2)) > 0)
        for z in les:
            ref = c.images[1, z]
            for p in range(c.n_phases):
                if p == 1:
                    continue
                dx, dy, r = shift(ref, c.images[p, z])
                rows.append({"case": case, "collection": case.split("_")[0], "slice": int(z), "phase": p, "dx": dx, "dy": dy,
                             "shift_px": float(np.hypot(dx, dy)), "shift_mm": float(np.hypot(dx, dy)) * 0.8, "response": r})
        print(case, flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=ROOT.parent / "annotated_dataset" / "images")
    ap.add_argument("--mamamia-role", choices=("dev", "test", "test_untouched"))
    args = ap.parse_args()
    args.images = inside_annotation(args.images)
    out = ROOT / "results" / "audit"
    a = acr5(args.images)
    a.to_csv(out / "phase_motion_acr5.csv", index=False)
    post = a[a.phase >= 1]
    print("ACR5 shift (px) vs last phase, post-contrast phases:", post.shift_px.describe().round(2).to_dict())
    print("ACR5 shift (px) W0 vs last phase:", a[a.phase == 0].shift_px.describe().round(2).to_dict())
    print(a.groupby("patient").shift_px.agg(["median", lambda s: s.quantile(0.95), "max"]).round(2).to_string())
    if args.mamamia_role:
        m = mamamia(args.mamamia_role)
        m.to_csv(out / f"phase_motion_mamamia_{args.mamamia_role}.csv", index=False)
        print("MAMA-MIA shift (mm) vs phase 1:", m.shift_mm.describe().round(2).to_dict())
        print(m.groupby("collection").shift_mm.agg(["median", lambda s: s.quantile(0.95), "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
