"""Check that medsam_annotation.candidates.propose (windowed morphology) equals the verbatim original.

    python scripts/check_candidates_speedup.py
"""
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.candidates import propose  # noqa: E402

spec = importlib.util.spec_from_file_location("orig", ROOT / "experiments" / "original_medsam_2026-11-27" / "code" / "auto_breast_candidates.py")
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)


def same(a, b):
    if len(a[1]) != len(b[1]) or not np.array_equal(a[0], b[0]):
        return False
    return all(da == db and np.array_equal(ma, mb) for (da, ma), (db, mb) in zip(a[1], b[1]))


def main():
    imgs = []
    for f in sorted((ROOT.parent / "annotated_dataset" / "images").rglob("*.jpg"))[::8]:
        imgs.append((f.name, cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)))
    try:
        from medsam_annotation.mamamia import MamaMiaCase
        for cid in sorted(p.name[:-7] for p in (ROOT / "data" / "mamamia" / "masks").glob("*.nii.gz"))[:5]:
            c = MamaMiaCase(cid, ROOT / "data" / "mamamia")
            for z in np.linspace(0, c.n_slices - 1, 8).astype(int):
                imgs.append((f"{cid} z{z}", c.images[-1, z]))
    except Exception as e:  # MAMA-MIA not available: ACR5 images only
        print("MAMA-MIA skipped:", e)
    t_new = t_old = 0.0
    bad = []
    for name, im in imgs:
        t = time.time(); a = orig.propose(im, 5); t_old += time.time() - t
        t = time.time(); b = propose(im, 5); t_new += time.time() - t
        if not same(a, b):
            bad.append(name)
    print(f"{len(imgs)} images, {len(bad)} differ; original {t_old:.1f}s, windowed {t_new:.1f}s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
