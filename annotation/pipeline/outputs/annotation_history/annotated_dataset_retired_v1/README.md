# ACR5 automatic lesion annotations (MedSAM pseudo-labels)

**Confidential medical data.** Do not publish, redistribute or commit these files.

**These masks are automatic pseudo-labels. No expert has validated them** (`expert_validated` = False).
Do not use them as ground truth for reporting accuracy.

## Method

The method is `medsam_box_from_cv_consensus_last_hybrid_t0.7`. It is the original MedSAM experiment (2026-11-27), applied to
every slice position.
- Automatic CV lesion proposals are tracked across the DCE phases.
- Their consensus bounding box (+5 px) prompts pretrained MedSAM ViT-B.

The frozen variant:
- reference phase of the consensus: `last`;
- output: `hybrid`;
- agreement filter: a slice keeps its mask only if agreement >= 0.7.

The variant was chosen on 54 MAMA-MIA dev cases, against their expert masks. Details: `annotation_config.json`, and
`../project_work/docs/method.md`.

## Validation on MAMA-MIA expert masks (held-out test cases)

- The scores below come from 72 held-out MAMA-MIA cases, scored once after the freeze.
  - The frozen variant reaches a mean whole-volume Dice of 0.220 (median 0.130).
  - Its precision is 0.201 and its recall 0.395.
  - It detects part of the lesion in 86% of cases.
  - It marks 44% of the lesion-free slices.
- The original method scores a mean Dice of 0.146.
- Details: `../project_work/results/medsam_validation/summary.md`.
- Expect this order of accuracy on ACR5 too. ACR5 has no expert masks, so this is not verified.

## Content

| patient | split | slice positions | images | images with a lesion mask |
|---|---|---|---|---|
| ACR5_1 | val | 13 | 104 | 64 |
| ACR5_19 | train | 30 | 240 | 136 |
| ACR5_23 | train | 47 | 376 | 152 |
| ACR5_24 | train | 33 | 264 | 144 |
| ACR5_25 | train | 20 | 160 | 80 |
| ACR5_3 | test | 23 | 183 | 135 |
| ACR5_4 | train | 36 | 282 | 72 |
| ACR5_5 | test | 15 | 120 | 112 |
| ACR5_9 | train | 39 | 312 | 56 |
| all | | 256 | 2041 | 951 |

- `images/<patient>/`: the original JPG exports (byte-identical copies).
- `masks/<patient>/<image>.png`: binary masks of the same size (0 = background, 255 = lesion).
  An empty mask means that no lesion was found. It does not mean that an expert confirmed there is none.
- `overlays/<patient>/`: mask contour (green) on each image that has a mask.
- `overlays/_summary/<patient>.png`: every slice of a patient, at its latest phase.
- `slicer_annotations/<patient>/<patient>_W<k>.nrrd` and `.seg.nrrd`: one 3D Slicer volume and
  segmentation per patient and phase, with the slices stacked in slice order (spacing 1, because the
  JPG exports carry no geometry). Open the volume, then the segmentation, to review and correct the masks.
- `annotations.csv`: one row per image. The columns are listed below.
- `splits.json`: patient-level splits. There is a default split (val ACR5_1, test ACR5_3 and
  ACR5_5) and a 3-fold cross-validation.
- `annotation_config.json`: parameters, code and checkpoint hashes.
- `validation_report.json`: integrity checks (`scripts/validate_dataset.py`).

| column | meaning |
|---|---|
| image_file, mask_file | paths relative to this folder; the mask has the image's name with .png |
| patient, slice, phase | ACR5 patient, slice position (1-based, as in the file name), DCE phase W0-W7 |
| width, height | image size in pixels (the mask has the same size) |
| mask_area_px, mask_positive | lesion pixels in the mask, and whether there are any |
| agreement | Dice(MedSAM consensus, CV consensus) of the slice: the original experiment's self-consistency metric, NOT accuracy |
| persistence, phases_in_slice | phases in which the tracked CV proposal was found, out of the phases available |
| box_x1, box_y1, box_x2, box_y2 | MedSAM box prompt (pixels, x2/y2 exclusive); empty when no consensus was found |
| split_default | train / val / test of the default patient-level split |
| sha256_image, sha256_mask | file hashes (the image is byte-identical to the original export) |
| annotation_method, expert_validated | method label; always False: no expert has reviewed these masks |
| slicer_volume, slicer_segmentation, slicer_slice_index | 3D Slicer files of the patient and phase, and the slice's index in them |

## Loading

```python
from training.acr5_dataset import ACR5Segmentation   # run from ../project_work
ds = ACR5Segmentation("../annotated_dataset", split="train", size=256)
```
