"""Build the training-ready ACR5 dataset from the ACR5 run and the frozen pipeline (configs/pipeline.json).

    python scripts/build_dataset.py --images ../annotated_dataset/images --out ../annotated_dataset_new

The script refuses to write into an existing folder. Output layout:

    images/<patient>/<image>.jpg            original images, byte-identical copies
    masks/<patient>/<image>.png             binary mask, same name and size, 0 = background, 255 = lesion
    overlays/<patient>/<image>_overlay.png  mask contour on the image (images with a lesion mask)
    slicer_annotations/<patient>/<patient>_W<k>.nrrd / .seg.nrrd   editable 3D Slicer files
    annotations.csv                         one row per image (pairing, status, review flags, hashes)
    splits.json                             patient-level splits
    annotation_config.json                  frozen pipeline configuration, code hashes
    README.md

Every slice gets a status:
- `lesion_mask`;
- `uncertain_empty`, with the reason:
  - `no_candidate`: no phase-persistent candidate;
  - `off_track`: candidates exist, but none is on a lesion track;
  - `track_gap`: a slice skipped inside a track, so a likely missed lesion slice;
  - `low_agreement`: MedSAM and the CV consensus disagree, below the frozen filter;
  - `empty_output`: the chosen output mask is empty.

An empty mask is never a confirmed negative. The QC flags (scripts/audit_acr5.py --write-flags) and
the overlay sheets (scripts/make_sheets.py) are added afterwards.
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation import validation_gate  # noqa: E402
from medsam_annotation.consensus import required_votes  # noqa: E402
from medsam_annotation.paths import inside_annotation  # noqa: E402

SPLITS = {
    "default": {"train": ["ACR5_19", "ACR5_23", "ACR5_24", "ACR5_25", "ACR5_4", "ACR5_9"], "val": ["ACR5_1"],
                "test": ["ACR5_3", "ACR5_5"]},
    "cv_3fold": [{"test": ["ACR5_1", "ACR5_23", "ACR5_9"]}, {"test": ["ACR5_19", "ACR5_25", "ACR5_5"]},
                 {"test": ["ACR5_24", "ACR5_3", "ACR5_4"]}],
}
CODE_FILES = ["medsam_annotation/candidates.py", "medsam_annotation/consensus.py", "medsam_annotation/medsam.py",
              "medsam_annotation/tracking.py", "scripts/annotate_acr5.py", "scripts/build_dataset.py"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(a, shape):
    return np.unpackbits(a)[: int(np.prod(shape))].reshape(shape).astype(bool)


def slice_status(rec, variant):
    """(status, empty reason) of a slice record of scripts/annotate_acr5.py."""
    if "chosen" not in rec:
        if rec.get("gap"):
            return "uncertain_empty", "track_gap"
        return "uncertain_empty", "off_track" if rec["candidates"] else "no_candidate"
    if rec["agreement"] < variant["min_agreement"]:
        return "uncertain_empty", "low_agreement"
    return "lesion_mask", ""


def slice_masks(rec, arrays, i, variant):
    """Masks for every phase image of slice record i under the frozen variant."""
    H, W = rec["shape"]
    P = len(rec["phases"])
    empty = [np.zeros((H, W), bool)] * P
    if slice_status(rec, variant)[0] != "lesion_mask":
        return empty
    cv = unpack(arrays[f"{i}_cv"], (H, W))
    ms = unpack(arrays[f"{i}_medsam"], (P, H, W))
    mc = ms.sum(0) >= required_votes(P)
    out = variant["output"]
    if out == "medsam_phase":
        return [ms[p] for p in range(P)]
    shared = {"medsam_consensus": mc, "cv": cv, "hybrid": mc & cv}[out]
    return [shared] * P


def overlay(gray, mask):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(bgr, contours, -1, (0, 255, 0), 1)
    return bgr


def write_slicer(out_dir: Path, patient: str, phase: int, slices: list[int], images: dict, masks: dict, hw):
    """One 8-bit volume and one Slicer segmentation (labelmap 1 = lesion) per patient and phase."""
    H, W = hw
    vol = np.zeros((len(slices), H, W), np.uint8)
    seg = np.zeros((len(slices), H, W), np.uint8)
    for k, s in enumerate(slices):
        if s in images:
            vol[k] = images[s]
            seg[k] = masks[s].astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    v = sitk.GetImageFromArray(vol)
    sitk.WriteImage(v, str(out_dir / f"{patient}_W{phase}.nrrd"), True)
    sg = sitk.GetImageFromArray(seg)
    meta = {"Segmentation_MasterRepresentation": "Binary labelmap",
            "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
            "Segmentation_ReferenceImageExtentOffset": "0 0 0",
            "Segment0_ID": "lesion", "Segment0_Name": "lesion", "Segment0_NameAutoGenerated": "0",
            "Segment0_Color": "0.9 0.2 0.2", "Segment0_ColorAutoGenerated": "0",
            "Segment0_LabelValue": "1", "Segment0_Layer": "0",
            "Segment0_Extent": f"0 {W - 1} 0 {H - 1} 0 {len(slices) - 1}",
            "Segment0_Tags": "Segmentation.Status:inprogress|"}
    for k, val in meta.items():
        sg.SetMetaData(k, val)
    sitk.WriteImage(sg, str(out_dir / f"{patient}_W{phase}.seg.nrrd"), True)


COLUMNS = """| column | meaning |
|---|---|
| image_file, mask_file | paths relative to this folder; the mask has the image's name with .png |
| patient, slice, phase | ACR5 patient, slice position (1-based, as in the file name), DCE phase W0-W7 |
| width, height | image size in pixels (the mask has the same size) |
| mask_area_px, mask_positive | lesion pixels in the mask, and whether there are any |
| status, empty_reason | `lesion_mask`, or `uncertain_empty` with its reason (no_candidate, off_track, track_gap, low_agreement, empty_output); an empty mask is never a confirmed negative |
| chain_rank, track_position | lesion track of the slice (1 = strongest) and its place in the track (start, inside, end, single) |
| candidate_score, enhancement, persistence | rank score, post/pre-contrast signal ratio and phase persistence of the chosen candidate |
| agreement | Dice(MedSAM consensus, CV consensus): self-consistency, NOT accuracy; masks need >= the frozen filter |
| phases_in_slice | phases available for the slice position (8 normally) |
| box_x1, box_y1, box_x2, box_y2 | MedSAM box prompt (pixels, x2/y2 exclusive); empty when the slice has no chosen candidate |
| review_flags, review_priority | automatic QC flags (scripts/audit_acr5.py) and the resulting review priority (high, medium, low) |
| split_default | train / val / test of the default patient-level split |
| sha256_image, sha256_mask | file hashes (the image is byte-identical to the original export) |
| annotation_method, expert_validated | method label; always False: no expert has reviewed these masks |
| slicer_volume, slicer_segmentation, slicer_slice_index | 3D Slicer files of the patient and phase, and the slice's index in them |
"""


def validation_text(rep: dict) -> str:
    """Whole-volume MAMA-MIA scores of this pipeline and the previous (v1) one, from the validation gate."""
    names = {"test_untouched": "untouched test (primary)", "test": "confirmation test"}
    cols = (("vol_dice", "Dice", "{:.3f}"), ("vol_precision", "precision", "{:.3f}"), ("vol_recall", "recall", "{:.3f}"),
            ("vol_lesion_detect_rate", "lesions detected", "{:.0%}"), ("vol_lesion_slice_sens", "lesion slices hit", "{:.0%}"),
            ("vol_lesion_slice_wrong", "lesion slices marked only elsewhere", "{:.0%}"),
            ("vol_fp_slice_rate", "lesion-free slices marked", "{:.0%}"))
    head = "| cases | pipeline | " + " | ".join(c[1] for c in cols) + " |\n|---|---|" + "---|" * len(cols) + "\n"
    rows = ""
    for role in ("test_untouched", "test"):
        r = rep["results"][role]
        for who, key in (("frozen", rep["frozen_key"]), ("previous", rep["previous_key"])):
            label = "this dataset" if who == "frozen" else "previous version"
            rows += (f"| {names[role]} ({r['vol_dice']['cases']}) | {label} (`{key}`) | "
                     + " | ".join(f.format(r[m][f"mean_{who}"]) for m, _, f in cols) + " |\n")
    u = rep["results"]["test_untouched"]["vol_dice"]
    return ("- Scored on whole volumes after the settings were frozen, on MAMA-MIA cases never used for design or\n"
            "  selection, against the expert masks.\n"
            "- The annotations were generated only because the pre-registered rule passed: on the untouched\n"
            f"  cases, mean paired Dice difference {u['mean_difference']:+.3f}, 95 % bootstrap CI "
            f"[{u['ci_low']:+.3f}, {u['ci_high']:+.3f}] (better on {u['better']}, worse on {u['worse']} cases).\n\n"
            + head + rows +
            "\n- Details: `annotation_config.json` (`validation_gate`) and `results/audit/summary.md` in the project.\n"
            "- Expect this order of accuracy on ACR5 too. ACR5 has no expert masks, so this is not verified.")


def write_readme(out: Path, ann: pd.DataFrame, cfg: dict, gate_report: dict):
    v, tr = cfg["variant"], cfg["tracking"]
    per = ann.groupby("patient").agg(images=("image_file", "size"), slices=("slice", "nunique"),
                                     positive=("mask_positive", "sum"), split=("split_default", "first"))
    table = "| patient | split | slice positions | images | images with a lesion mask |\n|---|---|---|---|---|\n"
    table += "".join(f"| {p} | {r.split} | {r.slices} | {r.images} | {r.positive} |\n" for p, r in per.iterrows())
    table += f"| all | | {int(per.slices.sum())} | {len(ann)} | {int(ann.mask_positive.sum())} |\n"
    text = f"""# ACR5 automatic lesion annotations (MedSAM pseudo-labels)

**Confidential medical data.** Do not publish, redistribute or commit these files.

**These masks are automatic pseudo-labels. No expert has validated them** (`expert_validated` = False).
Do not use them as ground truth for reporting accuracy.

## Method

The method is `{cfg["method_label"]}`. It keeps the approach of the original MedSAM experiment
(2026-11-27): CV lesion proposals, tracked across the DCE phases, give a box (+5 px) that prompts
pretrained MedSAM ViT-B. The 2026-12-29 audit added one volume-level step:
- every phase-persistent candidate of a slice is kept (reference phase `{tr["reference"]}`, top {tr["top_k"]}
  proposals per phase);
- the candidates are linked through neighbouring slices into lesion tracks, weighted by their
  lesion-likeness score x contrast enhancement (`{tr["rule"]}`, node `{tr.get("node", "score")}`,
  offset {tr.get("offset")}, secondary tracks kept at >= {tr.get("secondary")} x the best);
- only slices on a track get a mask.

Output `{v["output"]}`; a slice keeps its mask only if agreement >= {v["min_agreement"]}.
The settings were chosen on 54 MAMA-MIA dev cases against their expert masks.
Details: `annotation_config.json`, and `docs/method.md` and `results/audit/summary.md` in the project.

## Validation on MAMA-MIA expert masks

{validation_text(gate_report)}

## Empty masks and review flags

An empty mask means that no lesion was found. It never means that an expert confirmed there is
none (`status` = `uncertain_empty`, with `empty_reason`). The automatic QC
(`review_flags`, `review_priority`) marks the annotations to check first:
- high: masks with a sudden jump, isolated or fragmented masks, masks on the skin edge, or empty
  slices that look like a missed lesion slice;
- medium: track ends, secondary tracks, missing phases, empty slices next to a lesion;
- low: everything else. Low does not mean correct.

## Content

{table}
- `images/<patient>/`: the original JPG exports (byte-identical copies).
- `masks/<patient>/<image>.png`: binary masks of the same size (0 = background, 255 = lesion).
- `overlays/<patient>/`: mask contour (green) on each image that has a mask.
- `overlays/_summary/<patient>_p<k>.png`: every slice position x every phase of a patient, 10 slice
  positions per page, with the review priority.
- `qc/before_after/<patient>_p<k>.png`: previous masks (red) and the current ones (green), latest phase.
- `qc/qc_report.md`: QC summary and the list of unresolved annotations.
- `slicer_annotations/<patient>/<patient>_W<k>.nrrd` and `.seg.nrrd`: one 3D Slicer volume and
  segmentation per patient and phase, with the slices stacked in slice order (spacing 1, because the
  JPG exports carry no geometry). Open the volume, then the segmentation, to review and correct the masks.
- `annotations.csv`: one row per image. The columns are listed below.
- `splits.json`: patient-level splits. There is a default split (val ACR5_1, test ACR5_3 and
  ACR5_5) and a 3-fold cross-validation.
- `annotation_config.json`: parameters, code and checkpoint hashes.
- `validation_report.json`: integrity checks (`scripts/validate_dataset.py`).

{COLUMNS}
## Loading

```python
from acr5_dataset import ACR5Segmentation   # from annotation/pipeline
ds = ACR5Segmentation("annotated_dataset", split="train", size=256)
```
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "outputs" / "acr5_run")
    ap.add_argument("--images", type=Path, default=ROOT.parent / "annotated_dataset" / "images",
                    help="folder holding the original JPGs (flat or one subfolder per patient)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.run = inside_annotation(args.run)
    args.images = inside_annotation(args.images)
    args.config = inside_annotation(args.config)
    args.out = inside_annotation(args.out)
    if args.out.exists():
        sys.exit(f"{args.out} exists: choose a new folder")
    cfg = json.loads(args.config.read_text())
    gate_report = validation_gate.enforce(cfg, ROOT)      # stops here unless MAMA-MIA validation passed
    run_gate = args.run / "validation_gate.json"
    if not run_gate.exists():
        sys.exit(f"{run_gate} missing: the run was not made by the gated scripts/annotate_acr5.py")
    rg = json.loads(run_gate.read_text())
    if (rg["settings_sha256"], rg["code_sha256"]) != (gate_report["settings_sha256"], gate_report["code_sha256"]):
        sys.exit("the run was made with other settings or code than the validated config")
    variant = cfg["variant"]
    out = args.out
    rows = []
    split_of = {p: s for s, ps in SPLITS["default"].items() for p in ps}
    source = {f.name: f for f in args.images.rglob("ACR5_*.jpg")}
    for run in sorted(args.run.glob("ACR5_*.npz")):
        patient = run.stem
        d = np.load(run)
        meta = json.loads(str(d["meta"]))
        chain_slices = {}
        for rec in meta:
            if "chosen" in rec:
                chain_slices.setdefault(rec.get("chain_rank"), []).append(rec["slice"])
        by_phase_img, by_phase_msk = {}, {}
        for i, rec in enumerate(meta):
            masks = slice_masks(rec, d, i, variant)
            status, reason = slice_status(rec, variant)
            if status == "lesion_mask" and not any(m.any() for m in masks):
                status, reason = "uncertain_empty", "empty_output"     # e.g. hybrid of non-overlapping masks
            cand = rec["candidates"][rec["chosen"]] if "chosen" in rec else {}
            track = chain_slices.get(rec.get("chain_rank"), []) if "chosen" in rec else []
            position = ("" if not track else "single" if len(track) == 1 else "start" if rec["slice"] == min(track)
                        else "end" if rec["slice"] == max(track) else "inside")
            for p, fname, m in zip(rec["phases"], rec["files"], masks):
                src = source[fname]
                stem = Path(fname).stem
                img_rel = Path("images") / patient / fname
                msk_rel = Path("masks") / patient / f"{stem}.png"
                (out / img_rel).parent.mkdir(parents=True, exist_ok=True)
                (out / msk_rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out / img_rel)
                cv2.imwrite(str(out / msk_rel), m.astype(np.uint8) * 255)
                gray = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
                by_phase_img.setdefault(p, {})[rec["slice"]] = gray
                by_phase_msk.setdefault(p, {})[rec["slice"]] = m
                if m.any():
                    ov_rel = Path("overlays") / patient / f"{stem}_overlay.png"
                    (out / ov_rel).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out / ov_rel), overlay(gray, m))
                box = rec.get("box", [np.nan] * 4)
                rows.append({"image_file": img_rel.as_posix(), "mask_file": msk_rel.as_posix(), "patient": patient,
                             "slice": rec["slice"], "phase": f"W{p}", "width": gray.shape[1], "height": gray.shape[0],
                             "mask_area_px": int(m.sum()), "mask_positive": bool(m.any()),
                             "status": status, "empty_reason": reason, "chain_rank": rec.get("chain_rank"),
                             "track_position": position, "candidate_score": cand.get("score", np.nan),
                             "enhancement": cand.get("enh", np.nan), "persistence": cand.get("persistence", np.nan),
                             "agreement": rec.get("agreement", np.nan), "phases_in_slice": len(rec["phases"]),
                             "box_x1": box[0], "box_y1": box[1], "box_x2": box[2], "box_y2": box[3],
                             "review_flags": "", "review_priority": "",
                             "split_default": split_of[patient], "sha256_image": sha256(src),
                             "sha256_mask": sha256(out / msk_rel), "annotation_method": cfg["method_label"],
                             "expert_validated": False})
        slices = sorted(r["slice"] for r in meta)
        hw = cv2.imread(str(source[meta[0]["files"][0]]), 0).shape
        for p in sorted(by_phase_img):
            write_slicer(out / "slicer_annotations" / patient, patient, p, slices, by_phase_img[p], by_phase_msk[p], hw)
        print(f"{patient}: {len(meta)} slices", flush=True)
    ann = pd.DataFrame(rows)
    ann["slicer_volume"] = [f"slicer_annotations/{p}/{p}_{ph}.nrrd" for p, ph in zip(ann.patient, ann.phase)]
    ann["slicer_segmentation"] = [f"slicer_annotations/{p}/{p}_{ph}.seg.nrrd" for p, ph in zip(ann.patient, ann.phase)]
    positions = {p: sorted(g.slice.unique()) for p, g in ann.groupby("patient")}
    ann["slicer_slice_index"] = [positions[p].index(s) for p, s in zip(ann.patient, ann.slice)]
    ann.to_csv(out / "annotations.csv", index=False)
    (out / "splits.json").write_text(json.dumps(SPLITS, indent=1))
    config = {**cfg, "validation_gate": gate_report, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "source_run": (args.run.relative_to(ROOT).as_posix() if args.run.is_relative_to(ROOT) else args.run.name),
              "code_sha256": {f: sha256(ROOT / f) for f in CODE_FILES},
              "medsam_checkpoint_sha256": sha256(ROOT / "checkpoints" / "medsam_vit_b.pth")}
    (out / "annotation_config.json").write_text(json.dumps(config, indent=1))
    write_readme(out, ann, cfg, gate_report)
    print(f"{len(ann)} images, {int(ann.mask_positive.sum())} with a lesion mask -> {out}")


if __name__ == "__main__":
    main()
