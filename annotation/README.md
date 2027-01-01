# Annotation

The ACR5 images came without lesion masks. This folder contains the pipeline that generated a mask for every slice
and the resulting annotated dataset, which is used to train the segmentation models in `training/`.

## Data

- **ACR5**: 9 patients (ACR5_1, 3, 4, 5, 9, 19, 23, 24, 25), 256 slice positions, 8 dynamic phases (W0–W7), giving
  2,041 grayscale DCE-MRI slices of 311 × 226 or 311 × 227 pixels.
- **MAMA-MIA**: a public breast DCE-MRI dataset with expert segmentations. It was used only to choose and evaluate the
  annotation method: 54 development cases and 72 held-out test cases. Its volumes are not included here.
- **MedSAM ViT-B**: pretrained segmentation model, used as is (no fine-tuning).

## Organisation

```
annotation/
├── annotated_dataset/          final dataset
│   ├── images/<patient>/       original slices, <patient>_<phase>_<slice>.jpg
│   ├── masks/<patient>/        binary masks (0/255), same name as the image, .png
│   ├── overlays/<patient>/     contour drawn on the slice, for lesion masks
│   ├── annotations.csv         one row per slice: paths, lesion area, status, review priority, split, SHA-256
│   ├── splits.json             patient-level train/val/test split and 3 cross-validation folds
│   ├── qc/                     review queue, alternative contours, automatic audits, patient overviews
│   ├── slicer_annotations/     3D Slicer volumes (.nrrd) and segmentations (.seg.nrrd)
│   └── review.html             offline viewer of every slice, phase and mask
├── annotated_dataset.zip       the same dataset zipped, uploaded to Colab for training (not in Git)
└── pipeline/
    ├── medsam_annotation/      candidates, phase consensus, MedSAM, tracking, validation gate
    ├── scripts/                annotation runs, export, integrity check, MAMA-MIA evaluation, audits
    ├── configs/                pipeline.json (frozen v1 settings), provisional.json, MAMA-MIA case split
    ├── results/                MAMA-MIA scores (medsam_validation/) and audit tables
    ├── experiments/            first single-slice MedSAM test, kept as it was run
    ├── outputs/                tables of the earlier dataset exports
    ├── acr5_dataset.py         PyTorch Dataset for annotated_dataset/
    └── requirements*.txt
```

## Method

For each slice position, all available phases are processed together.

1. **Candidates** (`candidates.py`): inside a breast region taken from the image layout (rows 34–95 %, columns
   5–95 %), the image is thresholded at the 65th, 75th, 85th and 90th percentiles. Regions are ranked by contrast,
   irregularity, local variation and compactness; the best three per phase are kept.
2. **Phase consensus** (`consensus.py`): proposals are matched across phases (bounding-box IoU ≥ 0.3). The most
   persistent one must appear in at least 75 % of the phases, and its pixels are kept by the same 75 % vote.
3. **MedSAM** (`medsam.py`): the bounding box of the consensus mask, enlarged by 5 pixels, prompts MedSAM on every
   phase (1024 × 1024 input, threshold 0.5). The v1 mask is the intersection of the MedSAM phase consensus with the
   image-processing mask, kept when the two agree with a Dice of at least 0.7.
4. **Tracking** (`tracking.py`, `scripts/provisional_acr5.py`): candidates are linked across neighbouring slices by
   dynamic programming, which fills gaps and removes jumps to other structures.
5. **Local re-prompts** (`scripts/review_prompts.py`, `scripts/review_corrections.py`): MedSAM is prompted again at
   track ends, gaps and clipped boxes. A pixel needs 75 % of the phase votes and a majority of the prompts.
6. **Export** (`scripts/export_review.py`): one mask per slice position, shared by its phases, plus overlays,
   alternative contours, 3D Slicer files, quality flags and a review queue.

## Evaluation of the method

On the 72 held-out MAMA-MIA cases, the frozen v1 pipeline reached a mean Dice of **0.220** against the expert masks
(median 0.130, precision 0.201, recall 0.395, lesion detected in 86.1 % of the cases), against 0.146 for the first
version. Tracking raised the estimated mean Dice from 0.148 to 0.272 on 38 development cases (exploratory). The final
ACR5 corrections (steps 4–6) have no held-out score. The first single-slice test in `experiments/` reported a Dice of
0.69, but it compared MedSAM with the mask that produced its own prompt, not with an expert.

## Final annotations

| | |
|---|---:|
| Image and mask pairs | 2,041 |
| Masks with a lesion / empty masks | 1,127 / 914 |
| Slice positions with a lesion | 141 of 256 |
| 3D Slicer volume and segmentation pairs | 72 |
| Positions in the review queue (`qc/review_queue.csv`) | 108 |

An empty mask means that no lesion was found, not that the slice is healthy (`status = uncertain_empty`, with an
`empty_reason`). The split is by patient: training ACR5_4, 9, 19, 23, 24, 25; validation ACR5_1; test ACR5_3 and
ACR5_5. The masks are automatic pseudo-labels and have not been checked by a radiologist.

## Running

Integrity check of the dataset (CPU only), from `annotation/pipeline`:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-check.txt
.venv\Scripts\python -B scripts/validate_dataset.py ../annotated_dataset --check-only
```

It checks files, SHA-256 values, binary masks, the patient split and the 3D Slicer files, and prints
`"passed": true`. Open `annotated_dataset/review.html` in a browser to browse the masks.

Running the full pipeline needs a GPU and `requirements.txt` (PyTorch with CUDA 12.8), the MedSAM repository cloned
into `pipeline/external/MedSAM` at commit `d71e8a1a99ad751840a22a7fa3ecfb4166fb1488`, and its checkpoint
`medsam_vit_b.pth` (SHA-256 `34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74`) in
`pipeline/checkpoints/`. The MAMA-MIA evaluation also needs the licensed volumes in `pipeline/data/mamamia/`
(`scripts/download_mamamia.py`).
