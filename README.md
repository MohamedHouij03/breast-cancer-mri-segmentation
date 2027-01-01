# Breast Cancer MRI Lesion Segmentation

University engineering project on the segmentation of breast lesions in dynamic contrast-enhanced MRI (DCE-MRI).
We started from 2,041 unannotated MRI slices of 9 patients (the ACR5 subset), generated lesion masks for them,
trained deep-learning segmentation models on these masks, and built a web interface that segments new slices with
the selected model.

> Academic project, not a medical device. The masks used for training were generated automatically and have not
> been validated by a radiologist, so the scores measure agreement with these masks, not clinical accuracy.

## Objectives

- Build an annotated dataset: one lesion mask for every MRI slice.
- Train and compare U-Net, Attention U-Net and ResNet34 U-Net models with a patient-level split.
- Evaluate them with Dice, IoU, precision and recall on validation and test patients.
- Provide a local web interface that runs the selected model on uploaded images.

## Technologies

- Python, NumPy, OpenCV, pandas, scikit-image, SimpleITK
- PyTorch (models and training), MedSAM (pretrained segmentation model used for annotation)
- Jupyter notebook on Google Colab (GPU training)
- FastAPI and Uvicorn (backend), React, TypeScript, Vite and Tailwind CSS (frontend)

## Project structure

```
├── annotation/
│   ├── README.md
│   ├── annotated_dataset/      images, masks, overlays, annotations.csv, patient split, QC, 3D Slicer files
│   └── pipeline/               annotation code (candidates, MedSAM, tracking), configs, MAMA-MIA evaluation
├── training/
│   ├── README.md
│   ├── BreastCancer_Training_Clean.ipynb
│   └── results/                metrics, learning curves, cross-validation, model weights (final_model/best.pt)
├── interface/
│   ├── backend/                FastAPI service: upload checks, preprocessing, U-Net inference
│   └── frontend/               React interface
├── README.md
└── .gitignore
```

## Annotation

Each slice position has 8 phases (W0–W7). For every position, candidate regions are found by thresholding and
ranked by contrast and shape, kept only if they persist across at least 75 % of the phases, and refined by MedSAM
with a box prompt. The masks are then linked across neighbouring slices, gaps are re-prompted, and the result is
exported with quality flags and a review queue.

The method was first tested on 72 held-out cases of MAMA-MIA, a public dataset with expert masks: mean Dice 0.220.
The final dataset has 2,041 image and mask pairs, 1,127 of them with a lesion. Details: [annotation/README.md](annotation/README.md).

## Training and evaluation

The notebook trains the three models on 6 patients, selects on 1 validation patient (ACR5_1) and tests on 2 patients
(ACR5_3, ACR5_5). Slices are resized to 320 × 224 and normalised per image. Training uses Dice + BCE loss, AdamW,
augmentation, a sampler that favours lesion slices, and early stopping on the validation Dice averaged over 3 epochs.
A 3-fold patient cross-validation checks the selected configuration. Details: [training/README.md](training/README.md).

## Main results

| Model | Validation Dice (3-epoch mean) | Validation Dice | Dice on lesion slices |
|---|---:|---:|---:|
| **U-Net (selected)** | **0.628** | **0.647** | 0.696 |
| Attention U-Net | 0.619 | 0.621 | 0.605 |
| ResNet34 U-Net | 0.587 | 0.586 | 0.550 |

- Selected model on the test patients (279 lesion slices): Dice 0.527, IoU 0.457, precision 0.578, recall 0.521.
  Results differ strongly between patients: 0.777 on ACR5_3 and 0.197 on ACR5_5.
- Cross-validation of the selected configuration: mean validation Dice 0.432 ± 0.127 over 3 folds, lower than on the
  single validation patient.
- The plain U-Net did better than the attention gates and the pretrained ResNet34 encoder on this small dataset.

![Validation Dice of the three models during training](training/results/comparison_curves.png)

## Web interface

The interface runs locally. It accepts one or several PNG or JPEG slices (button or drag and drop), segments them with
the selected U-Net and shows the original slice, the predicted mask and the overlay side by side. The overlay
opacity, zoom and pan can be adjusted, and the mask or the overlay can be exported as PNG at the original size. The
backend applies the training preprocessing, returns the mask at the size of the uploaded image and loads the model
from `training/results/final_model/best.pt`.

## Installation and execution

Requirements: Python 3.10 or later, Node.js 20 or later. Commands for Windows PowerShell, from the repository root.

**Backend**

```powershell
cd interface\backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

**Frontend**

```powershell
cd interface\frontend
npm install
npm run build
```

**Run**

```powershell
cd interface\backend
.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The backend serves the built frontend and the API (`/api/health`, `/api/model`,
`/api/segment`). If port 8000 is busy, use `--port 8001`. For frontend development with live reload, keep the backend
running on port 8000 and run `npm run dev` in `interface\frontend` (http://127.0.0.1:5173).

**Tests** (from `interface\backend`): `.venv\Scripts\python -m unittest test_api -v`

**Annotation and training:** the dataset check and the annotation pipeline are described in
[annotation/README.md](annotation/README.md), and the Colab notebook in [training/README.md](training/README.md).
