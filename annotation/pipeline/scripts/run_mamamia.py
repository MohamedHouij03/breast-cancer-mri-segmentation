"""Run the MedSAM annotation pipeline on MAMA-MIA cases (validation only).

Each case is rendered like the ACR5 screenshots. A fixed sample of slices is annotated with both
reference modes:
- up to 10 slices that contain expert lesion, evenly spaced over the lesion and always including
  the slice where the lesion is largest;
- up to 10 lesion-free slices, drawn at random with a seed fixed by the case name.

The pipeline is 2D: the prediction on a slice uses only that slice's phase images. Sampling
therefore does not change any prediction; it only reduces the run time (MedSAM costs about
0.6 s per image). scripts/evaluate_mamamia.py weights the sample back to whole-volume
estimates. The expert mask chooses which slices are scored; it is never a pipeline input.

Output: outputs/mamamia_runs/<role>/<case>.npz (local only).

    python scripts/run_mamamia.py --role dev
    python scripts/run_mamamia.py --role test        # only after configs/pipeline.json is frozen
"""
import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.mamamia import MamaMiaCase  # noqa: E402
from medsam_annotation.pipeline import REF_MODES, finish_slice, prepare_slice  # noqa: E402
from medsam_annotation.paths import inside_annotation  # noqa: E402

N_LESION, N_EMPTY = 10, 10


def sample_slices(gt_native: np.ndarray, case_id: str):
    area = gt_native.sum((1, 2))
    les = np.flatnonzero(area > 0)
    emp = np.flatnonzero(area == 0)
    if len(les) > N_LESION:
        pick = set(np.round(np.linspace(les[0], les[-1], N_LESION)).astype(int)) & set(les.tolist())
        pick |= {int(les[np.argmax(area[les])])}
        extra = [z for z in les if z not in pick]
        while len(pick) < N_LESION and extra:     # gaps (non-contiguous lesions): fill evenly
            pick.add(int(extra.pop(len(extra) // 2)))
        les_s = np.array(sorted(pick))
    else:
        les_s = les
    rng = np.random.default_rng(zlib.crc32(case_id.encode()))
    emp_s = np.sort(rng.choice(emp, size=min(N_EMPTY, len(emp)), replace=False)) if len(emp) else emp
    w_les = len(les) / max(len(les_s), 1)
    w_emp = len(emp) / max(len(emp_s), 1)
    return les_s, emp_s, w_les, w_emp


def _prep(gray_stack):
    gray = list(gray_stack)
    rgb = [np.repeat(g[:, :, None], 3, axis=-1) for g in gray]
    return prepare_slice(gray, rgb)


def load_case(case_id, pool):
    """CPU: render the case, choose the slices and start their preparation in the worker pool."""
    c = MamaMiaCase(case_id, ROOT / "data" / "mamamia")
    les_s, emp_s, w_les, w_emp = sample_slices(c.gt_native, case_id)
    zs = np.concatenate([les_s, emp_s]).astype(int)
    job = {"case": case_id, "t0": time.time(), "zs": zs, "n_les": len(les_s), "w_les": w_les, "w_emp": w_emp,
           "shape": c.images.shape, "native_hw": c.native_hw, "native_spacing": c.native_spacing,
           "axis": c.slice_axis, "gt": c.gt_native[zs].copy(), "gt_volume_vox": int(c.gt_native.sum()),
           "lesion_slices": int((c.gt_native.sum((1, 2)) > 0).sum())}
    job["async"] = pool.map_async(_prep, [c.images[:, z].copy() for z in zs])
    return job


def finish_case(job, medsam, out_dir):
    """GPU: MedSAM on the prepared slices, then save."""
    P, Z, h, w = job["shape"]
    zs, n_les = job["zs"], job["n_les"]
    n = len(zs)
    res = {m: {"cv": np.zeros((n, h, w), bool), "medsam": np.zeros((P, n, h, w), bool),
               "agreement": np.full(n, np.nan, np.float32), "persistence": np.zeros(n, np.int16),
               "box": np.full((n, 4), -1, np.int32)} for m in REF_MODES}
    for i, prep in enumerate(job["async"].get()):
        out = finish_slice(prep, medsam)
        for m in REF_MODES:
            r = out[m]
            res[m]["persistence"][i] = r["info"].get("persistence", 0)
            if "medsam" in r:
                res[m]["cv"][i] = r["cv"]
                res[m]["medsam"][:, i] = r["medsam"]
                res[m]["agreement"][i] = r["agreement"]
                res[m]["box"][i] = r["box"]
    store = {"shape": np.array([P, n, h, w]), "native_hw": np.array(job["native_hw"]), "z": zs,
             "is_lesion": np.r_[np.ones(n_les, bool), np.zeros(n - n_les, bool)],
             "weight": np.r_[np.full(n_les, job["w_les"]), np.full(n - n_les, job["w_emp"])],
             "n_slices": np.array(Z), "native_spacing": np.array(job["native_spacing"]),
             "gt_native": np.packbits(job["gt"]), "gt_shape": np.array(job["gt"].shape),
             "gt_volume_vox": np.array(job["gt_volume_vox"])}
    for m in REF_MODES:
        for k, v in res[m].items():
            store[f"{m}_{k}"] = np.packbits(v) if v.dtype == bool else v
    np.savez_compressed(out_dir / f"{job['case']}.npz", **store)
    return {"case": job["case"], "phases": int(P), "slices": int(Z), "lesion_slices": job["lesion_slices"],
            "scored": n, "hw": [int(h), int(w)], "axis": job["axis"], "seconds": round(time.time() - job["t0"], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("dev", "test"), required=True)
    ap.add_argument("--cases", nargs="*", help="subset of the role's cases")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "mamamia_runs")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out = inside_annotation(args.out)
    roles = json.loads((ROOT / "configs" / "mamamia_cases.json").read_text())
    if args.role == "test":
        frozen = json.loads((ROOT / "configs" / "pipeline.json").read_text())
        assert frozen.get("frozen_at"), "freeze configs/pipeline.json on dev before running the test cases"
    cases = args.cases or roles[args.role]
    assert set(cases) <= set(roles[args.role]), "case not in this role"
    out_dir = args.out / args.role
    out_dir.mkdir(parents=True, exist_ok=True)
    from medsam_annotation.medsam import MedSAM
    medsam = MedSAM()
    log = out_dir / "run_log.jsonl"
    todo = [c for c in cases if not (out_dir / f"{c}.npz").exists()]

    def start(i, pool):
        while i < len(todo):
            try:
                return i, load_case(todo[i], pool)
            except (NotImplementedError, ValueError, FileNotFoundError) as e:
                rec = {"case": todo[i], "skipped": str(e)}
                with log.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
                i += 1
        return i, None

    with Pool(args.workers) as pool:
        i, job = start(0, pool)
        while job is not None:
            i_next, nxt = start(i + 1, pool)          # render the next case while this one runs on the GPU
            rec = finish_case(job, medsam, out_dir)
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{i + 1}/{len(todo)}] {rec}", flush=True)
            i, job = i_next, nxt


if __name__ == "__main__":
    main()
