"""Annotate every ACR5 slice position with the frozen pipeline (configs/pipeline.json).

    python scripts/annotate_acr5.py [--images ../annotated_dataset/images] [--out outputs/acr5_run]

It runs only if the frozen config passed the MAMA-MIA validation gate
(`medsam_annotation/validation_gate.py`): held-out scores of exactly these settings and this code,
which meet the decision rule registered before scoring. The gate report is saved as
`<out>/validation_gate.json`. `--provisional` (user-approved, configs/provisional.json only) skips the
gate; its output is marked provisional and cannot be built into the final dataset.

For each patient:
1. Every phase image of every slice gets its CV proposals (`candidates.propose`), with their per-phase
   signal (`tracking.add_intensities`).
2. `tracking.pool_candidates` keeps every phase-persistent candidate of a slice, with the reference
   phase (first, last or both), persistence fraction and top_k of the config.
3. The candidates are then chosen per slice or along chains through the volume, according to the
   config's `tracking.rule` (`baseline`, `score` or `chain`) and `tracking.node` (`score` or
   `score_enh`).
4. On each chosen slice, the box of the candidate's CV consensus mask (+5 px) prompts MedSAM on
   every available phase. This gives the MedSAM masks, their consensus and the agreement.

A slice with missing phases uses the phases it has; the vote threshold is ceil(0.75 x available
phases). Images are read in place: the folder may be flat or have one subfolder per patient.

Output, per patient: outputs/acr5_run/<patient>.npz.
- `meta`: one JSON record per slice: candidates, choice, chain, gap, box, agreement.
- Packed masks of the chosen slices: `<i>_cv` and `<i>_medsam`.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.candidates import breast_roi, propose  # noqa: E402
from medsam_annotation import validation_gate  # noqa: E402
from medsam_annotation.paths import inside_annotation  # noqa: E402
from medsam_annotation.consensus import box_from_mask, required_votes  # noqa: E402
from medsam_annotation.tracking import (add_intensities, chain_gaps, full_mask, node_value,  # noqa: E402
                                        pool_candidates, track_chains)

NAME = re.compile(r"^(?P<patient>ACR5_\d+)_W(?P<phase>\d)_(?P<slice>\d+)\.jpg$")


def index_images(folder: Path):
    idx = defaultdict(lambda: defaultdict(dict))
    for f in sorted(folder.rglob("ACR5_*.jpg")):
        m = NAME.match(f.name)
        if m:
            idx[m["patient"]][int(m["slice"])][int(m["phase"])] = f
    return idx


def _prep(args):
    files, top_k = args
    gray = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
    props = [propose(g, top_k)[1] for g in gray]
    add_intensities(np.stack(gray), props, breast_roi(gray[-1]))
    return props


def choose(cands, tr):
    """Returns ({slice index: (candidate index, chain rank)}, gaps, chains)."""
    if tr["rule"] == "baseline":
        return {z: (b, None) for z, (c, b) in enumerate(cands) if b is not None}, [], []
    cz = [c for c, _ in cands]
    node = tr.get("node", "score")
    if tr["rule"] == "score":
        return {z: (int(np.argmax([node_value(x, node) for x in c])), None) for z, c in enumerate(cz) if c}, [], []
    chains = track_chains(cz, offset=tr["offset"], link=tr.get("link", 0.3), max_gap=tr.get("max_gap", 1),
                          secondary=tr.get("secondary", 0.0), node=node)
    chosen = {}
    for rank, ch in enumerate(chains, 1):
        for z, j in ch["nodes"]:
            chosen.setdefault(z, (j, rank))
    return chosen, chain_gaps(chains), chains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=ROOT.parent / "annotated_dataset" / "images")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "acr5_run")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--provisional", action="store_true",
                    help="user-approved provisional run of configs/provisional.json: no validation gate, output marked provisional")
    args = ap.parse_args()
    args.images = inside_annotation(args.images)
    args.out = inside_annotation(args.out)
    args.config = inside_annotation(args.config)
    cfg = json.loads(args.config.read_text())
    if args.provisional:
        if not cfg.get("provisional") or args.out.resolve() == (ROOT / "outputs" / "acr5_run").resolve():
            sys.exit("--provisional needs a config marked provisional and an output folder other than outputs/acr5_run")
        gate_report = {"passed": False, "provisional": True, "note": cfg["status"]}
    else:
        gate_report = validation_gate.enforce(cfg, ROOT)      # stops here unless MAMA-MIA validation passed
    tr = cfg["tracking"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation_gate.json").write_text(json.dumps(gate_report, indent=1))
    idx = index_images(args.images)
    from medsam_annotation.medsam import MedSAM, preprocess
    medsam = MedSAM()
    t_all = time.time()
    with Pool(args.workers) as pool:
        for patient in sorted(args.patients or idx):
            t0 = time.time()
            slices = sorted(idx[patient])
            files = [[idx[patient][s][p] for p in sorted(idx[patient][s])] for s in slices]
            props = pool.map(_prep, [(f, max(5, tr["top_k"])) for f in files])
            cands = []
            for pp in props:
                cands.append(pool_candidates(pp, tr["reference"], fraction=tr.get("persistence", 0.75), top_k=tr["top_k"]))
            chosen, gaps, chains = choose(cands, tr)
            records, arrays = [], {}
            for i, (s, fl) in enumerate(zip(slices, files)):
                c_list, base = cands[i]
                phases = sorted(idx[patient][s])
                h, w = cv2.imread(str(fl[0]), cv2.IMREAD_GRAYSCALE).shape
                rec = {"slice": s, "phases": phases, "files": [f.name for f in fl], "shape": [h, w],
                       "candidates": [{k: c[k] for k in ("bbox", "area", "persistence", "score", "enh", "ref_rank")}
                                      for c in c_list],
                       "baseline_choice": base, "gap": i in gaps}
                if i in chosen:
                    j, rank = chosen[i]
                    cv = full_mask(c_list[j], (h, w))
                    box = box_from_mask(cv, 5)
                    ms = []
                    for f in fl:
                        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)   # as MedSAM_Inference reads them
                        ms.append(medsam.segment(medsam.embed_preprocessed(preprocess(rgb)), box, h, w))
                    ms = np.stack(ms)
                    mc = ms.sum(0) >= required_votes(len(fl))
                    s_ = mc.sum() + cv.sum()
                    rec.update(chosen=j, chain_rank=rank, box=box, agreement=round(float(2 * (mc & cv).sum() / s_) if s_ else 1.0, 4))
                    arrays[f"{i}_cv"] = np.packbits(cv)
                    arrays[f"{i}_medsam"] = np.packbits(ms)
                records.append(rec)
            summary = {"chains": [{"slices": [slices[z] for z, _ in ch["nodes"]], "weight": round(ch["weight"], 4)}
                                  for ch in chains]}
            np.savez_compressed(args.out / f"{patient}.npz", meta=json.dumps(records), summary=json.dumps(summary), **arrays)
            print(f"{patient}: {len(slices)} slices, {len(chosen)} chosen, chains {[len(c['nodes']) for c in chains]}, "
                  f"gaps {[slices[g] for g in gaps]}, {time.time() - t0:.0f}s", flush=True)
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
