"""Check the integrity of a built dataset. It exits with code 1 if any check fails.

    python scripts/validate_dataset.py ../annotated_dataset

Checks:
- pairing: every row has an image and a mask, and there are no orphan files;
- images match their recorded SHA-256 (and data/raw, when present);
- masks are binary (0/255) and the same size as their image;
- CSV areas and hashes are correct, and overlays exist for positive masks;
- splits are patient-level and disjoint, and cover every patient;
- each 3D Slicer volume and segmentation matches the PNG images and masks;
- status: `lesion_mask` exactly for the positive masks, one status per slice position, an empty
  reason for every `uncertain_empty` slice, and a review priority (high, medium, low) on every row;
- coverage: when data/raw is gone, compare names and SHA-256 with the source image inventory
  retained from the original export.

Writes validation_report.json into the dataset folder unless --check-only is set.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.paths import inside_annotation  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Verify image, mask and 3D Slicer integrity.")
    parser.add_argument("dataset", type=Path, nargs="?", default=ROOT.parent / "annotated_dataset")
    parser.add_argument("--check-only", action="store_true", help="Print the outcome without writing a report.")
    parser.add_argument("--partial", action="store_true", help="Skip the previous export inventory check.")
    args = parser.parse_args()
    ds = inside_annotation(args.dataset)
    if not (ds / "annotations.csv").is_file():
        parser.error(f"Missing {ds / 'annotations.csv'}. Provide the path to the separate ACR5 dataset.")
    raw = ROOT / "data" / "raw"
    errors = defaultdict(list)
    ann = pd.read_csv(ds / "annotations.csv")
    cfg = json.loads((ds / "annotation_config.json").read_text())
    if not cfg.get("frozen_at"):
        errors["config"].append("annotation_config.json has no frozen_at")
    if ann.expert_validated.any():
        errors["labels"].append("rows marked expert_validated")
    if ann.duplicated(["patient", "slice", "phase"]).any() or ann.image_file.duplicated().any():
        errors["pairing"].append("duplicate rows")

    listed_img, listed_msk = set(ann.image_file), set(ann.mask_file)
    # A compact provisional review export shares the full original image tree.
    # Keep exact set equality (including orphans) and all per-file hash checks.
    image_root = "images"
    if cfg.get("provisional") and cfg.get("image_root") == "../annotated_dataset/images":
        image_root = cfg["image_root"]
    on_disk_img = {f"{image_root}/{p.relative_to(ds/image_root).as_posix()}"
                   for p in (ds / image_root).rglob("*") if p.is_file()}
    on_disk_msk = {p.relative_to(ds).as_posix() for p in (ds / "masks").rglob("*") if p.is_file()}
    errors["orphans"] += sorted(on_disk_img - listed_img) + sorted(on_disk_msk - listed_msk)
    errors["missing"] += sorted(listed_img - on_disk_img) + sorted(listed_msk - on_disk_msk)
    has_raw = raw.is_dir()
    raw_names = {p.name for p in raw.glob("ACR5_*.jpg")} if has_raw else set()
    ds_names = {Path(f).name for f in ann.image_file}
    if has_raw and raw_names != ds_names:
        errors["coverage"].append(f"{len(raw_names - ds_names)} raw images not in dataset, "
                                  f"{len(ds_names - raw_names)} dataset images not in raw")
    prev_csv = ROOT / "results" / "audit" / "before" / "source_images.csv"
    if not prev_csv.exists():
        prev_csv = prev_csv.with_name("annotations_before.csv")
    prev = None
    if not has_raw and prev_csv.exists() and not args.partial:
        prev = pd.read_csv(prev_csv)
        prev_hash = dict(zip(prev.image_file.map(lambda f: Path(f).name), prev.sha256_image))
        if set(prev_hash) != ds_names:
            errors["coverage"].append(f"{len(set(prev_hash) - ds_names)} previous images not in dataset, "
                                      f"{len(ds_names - set(prev_hash))} new names")
        bad = [f for f, h in zip(ann.image_file, ann.sha256_image) if prev_hash.get(Path(f).name) != h]
        errors["image_hash"] += bad
    if "status" in ann:
        per_slice = ann.groupby(["patient", "slice"]).agg(pos=("mask_positive", "any"), st=("status", "first"))
        if ((per_slice.st == "lesion_mask") != per_slice.pos).any():
            errors["status"].append("status lesion_mask does not match the slices with a positive mask")
        if (ann.groupby(["patient", "slice"]).status.nunique() > 1).any():
            errors["status"].append("phases of one slice position have different statuses")
        if (ann[ann.status != "lesion_mask"].empty_reason.isna()).any():
            errors["status"].append("uncertain_empty rows without an empty reason")
        if not ann.review_priority.isin(["high", "medium", "low"]).all():
            errors["status"].append("rows without a review priority")

    masks = {}
    for row in ann.itertuples():
        img_p, msk_p = ds / row.image_file, ds / row.mask_file
        if not (img_p.exists() and msk_p.exists()):
            continue
        h_img = sha256(img_p)
        if h_img != row.sha256_image or (has_raw and h_img != sha256(raw / img_p.name)):
            errors["image_hash"].append(row.image_file)
        if sha256(msk_p) != row.sha256_mask:
            errors["mask_hash"].append(row.mask_file)
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(msk_p), cv2.IMREAD_UNCHANGED)
        if m.ndim != 2 or m.shape != img.shape or (row.height, row.width) != img.shape:
            errors["size"].append(row.mask_file)
            continue
        if not set(np.unique(m)) <= {0, 255}:
            errors["binary"].append(row.mask_file)
        area = int((m > 0).sum())
        if area != row.mask_area_px or (area > 0) != row.mask_positive:
            errors["area"].append(row.mask_file)
        ov = ds / "overlays" / row.patient / f"{img_p.stem}_overlay.png"
        if ov.exists() != (area > 0):
            errors["overlay"].append(ov.relative_to(ds).as_posix())
        masks[(row.patient, row.phase, row.slicer_slice_index)] = (img, m > 0)

    splits = json.loads((ds / "splits.json").read_text())
    patients = set(ann.patient)
    d = splits["default"]
    parts = [set(d[k]) for k in ("train", "val", "test")]
    if sum(map(len, parts)) != len(set().union(*parts)) or set().union(*parts) != patients:
        errors["splits"].append("default split is not a patient-level partition")
    if any(row.split_default not in d or row.patient not in d[row.split_default] for row in ann.itertuples()):
        errors["splits"].append("split_default column disagrees with splits.json")
    folds = [set(f["test"]) for f in splits["cv_3fold"]]
    if sum(map(len, folds)) != len(patients) or set().union(*folds) != patients:
        errors["splits"].append("cv_3fold test folds are not a partition of the patients")

    n_vol = 0
    for (patient, phase), g in ann.groupby(["patient", "phase"]):
        vol = sitk.GetArrayFromImage(sitk.ReadImage(str(ds / g.slicer_volume.iloc[0])))
        seg_img = sitk.ReadImage(str(ds / g.slicer_segmentation.iloc[0]))
        seg = sitk.GetArrayFromImage(seg_img)
        n_vol += 1
        if seg_img.GetMetaData("Segment0_LabelValue") != "1" or not set(np.unique(seg)) <= {0, 1}:
            errors["slicer"].append(f"{patient} {phase}: segment metadata or labels")
        for k in g.slicer_slice_index:
            img, m = masks.get((patient, phase, k), (None, None))
            if img is None:
                continue
            if not np.array_equal(vol[k], img) or not np.array_equal(seg[k] > 0, m):
                errors["slicer"].append(f"{patient} {phase} slice index {k}")
        present = set(g.slicer_slice_index)
        if any(seg[k].any() for k in range(seg.shape[0]) if k not in present):
            errors["slicer"].append(f"{patient} {phase}: labels on a slice without an image")

    report = {"dataset": ds.name, "checked_against_raw": has_raw, "checked_against_previous_export": prev is not None,
              "images": len(ann), "masks": len(ann),
              "positive_masks": int(ann.mask_positive.sum()), "patients": len(patients),
              "slice_positions": int(ann.groupby("patient").slice.nunique().sum()),
              "slicer_volume_pairs": n_vol,
              "per_patient": {p: {"images": int(len(g)), "positive": int(g.mask_positive.sum()),
                                  "split": g.split_default.iloc[0]} for p, g in ann.groupby("patient")},
              "failures": {k: v[:20] for k, v in errors.items() if v},
              "passed": not any(errors.values())}
    if not args.check_only:
        (ds / "validation_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_patient"}, indent=1))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
