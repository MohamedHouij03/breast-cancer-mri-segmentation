"""Stage A of the 2026-12-29 audit. Store the CV candidate regions of every slice and phase of MAMA-MIA cases.

    python scripts/mamamia_bank.py --role dev [--workers 14]

For each case and each slice z and phase p, the stage stores the top-K proposals of
`candidates.propose`, the same function the pipeline uses:
- box;
- rank score and features;
- mask, cropped to its box;
- mean intensity inside the mask in every phase of the slice.

It also stores the expert mask, at native resolution and on the 0.8 mm processing grid. The expert
mask is used only for scoring, never as an input.

Output: outputs/mamamia_bank/<role>/<case>.npz. The tracking rules are then studied and compared
offline, on the CPU, without running MedSAM.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.candidates import breast_roi, propose  # noqa: E402
from medsam_annotation.mamamia import MamaMiaCase  # noqa: E402

TOP_K = 5
FEATS = ["proposal_rank_score", "area_px", "local_signal_difference", "shape_irregularity_proxy", "signal_std",
         "eccentricity", "edge_penalty", "solidity"]


def slice_job(stack):
    """stack: (P, h, w) uint8 -> proposals of every phase, with per-phase mean intensity inside each mask."""
    P = stack.shape[0]
    out = []
    for p in range(P):
        _, props, _ = propose(stack[p], TOP_K)
        for k, (data, mask) in enumerate(props):
            x1, y1, x2, y2 = data["bbox_xyxy"]
            out.append({"p": p, "k": k, "box": [x1, y1, x2, y2], "feat": [float(data[f]) for f in FEATS],
                        "crop": mask[y1:y2, x1:x2].copy(), "inten": [float(stack[q][mask].mean()) for q in range(P)]})
    roi = breast_roi(stack[-1])
    tissue = [float(np.median(stack[q][roi])) if roi.any() else 0.0 for q in range(P)]
    return out, roi, tissue


def bank_case(case_id, pool, out_dir):
    t0 = time.time()
    c = MamaMiaCase(case_id, ROOT / "data" / "mamamia")
    P, Z, h, w = c.images.shape
    gt_proc = np.stack([cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
                        for g in c.gt_native])
    res = pool.map(slice_job, [c.images[:, z] for z in range(Z)], chunksize=2)
    rows, crops, rois, tissue = [], [], [], []
    for z, (props, roi, tis) in enumerate(res):
        rois.append(roi)
        tissue.append(tis)
        for d in props:
            rows.append([z, d["p"], d["k"], *d["box"], *d["feat"], *d["inten"]])
            crops.append(d["crop"].ravel())
    rows = np.array(rows, np.float32).reshape(-1, 7 + len(FEATS) + P)
    offsets = np.cumsum([0] + [len(x) for x in crops])
    np.savez_compressed(
        out_dir / f"{case_id}.npz",
        meta=json.dumps({"case": case_id, "P": P, "Z": Z, "hw": [h, w], "native_hw": list(c.native_hw),
                         "native_spacing": list(c.native_spacing), "axis": c.slice_axis, "top_k": TOP_K,
                         "columns": ["z", "p", "k", "x1", "y1", "x2", "y2", *FEATS] + [f"inten{q}" for q in range(P)]}),
        props=rows, crop_bits=np.packbits(np.concatenate(crops) if crops else np.zeros(0, bool)),
        crop_offsets=offsets, roi=np.packbits(np.stack(rois)), tissue=np.array(tissue, np.float32),
        gt_proc=np.packbits(gt_proc), gt_native=np.packbits(c.gt_native), gt_native_shape=np.array(c.gt_native.shape))
    return {"case": case_id, "P": P, "Z": Z, "hw": [h, w], "axis": c.slice_axis, "proposals": len(rows),
            "lesion_slices": int(c.gt_native.any((1, 2)).sum()), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=("dev", "test", "test_untouched"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--cases", nargs="*")
    args = ap.parse_args()
    cases = args.cases or json.loads((ROOT / "configs" / "mamamia_cases.json").read_text())[args.role]
    out_dir = ROOT / "outputs" / "mamamia_bank" / args.role
    out_dir.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for i, cid in enumerate(cases, 1):
            if (out_dir / f"{cid}.npz").exists():
                continue
            if not (ROOT / "data" / "mamamia" / "masks" / f"{cid}.nii.gz").exists():
                print(f"[{i}/{len(cases)}] {cid}: not downloaded yet, skipped", flush=True)
                continue
            try:
                print(f"[{i}/{len(cases)}]", bank_case(cid, pool, out_dir), flush=True)
            except (NotImplementedError, ValueError, FileNotFoundError) as e:
                print(f"[{i}/{len(cases)}] {cid}: skipped ({e})", flush=True)


if __name__ == "__main__":
    main()
