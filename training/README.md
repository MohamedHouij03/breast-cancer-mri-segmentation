# Training

`BreastCancer_Training_Clean.ipynb` trains and compares three segmentation models on the annotated dataset
(`annotation/annotated_dataset`) and exports the selected model, which the web interface uses. It was run on a
Google Colab GPU; its outputs are kept in the notebook and in `results/`.

## Dataset preparation and split

The split is by patient, so no patient appears in two sets.

| Set | Patients | Slices used | With a lesion | Empty masks |
|---|---|---:|---:|---:|
| Training | ACR5_4, 9, 19, 23, 24, 25 | 1,314 | 784 | 530 |
| Validation | ACR5_1 | 104 (72 for scoring) | 64 | 40 (8 for scoring) |
| Test | ACR5_3, ACR5_5 | 303 (279 for scoring) | 279 | 24 (ambiguous) |

- Empty masks whose reason makes them ambiguous (`removed_unsupported`, `track_inconsistent`, `low_agreement`,
  `alternative_only`, `track_gap`, or the flags `suspicious_empty` and `gap`) are removed from training and from the
  scores used for selection.
- The loss of each slice is weighted by the review priority of its mask: 1.0 (low), 0.8 (medium), 0.6 (high).
- Images are resized to 320 × 224 (height × width) with area interpolation and divided by 255, then z-scored per
  image. Masks are resized with nearest neighbour, so they stay binary.
- Training augmentation, identical for image and mask: horizontal flip (p = 0.5); rotation ±10°, scale 0.9–1.1 and
  shift ±5 % (p = 0.7); gamma 0.8–1.25 on the image (p = 0.3).
- A weighted sampler draws 70 % lesion slices per epoch, and lesions of at most 500 pixels twice as often.

## Models and experiments

| Experiment | Model | Parameters |
|---|---|---:|
| 1 | U-Net: 4 levels, 32 to 512 channels, skip connections | 7.76 M |
| 2 | Attention U-Net: the same U-Net with attention gates on the skip connections | 7.85 M |
| 3 | ResNet34 U-Net: ResNet34 encoder with ImageNet weights, U-Net decoder | 24.43 M |

Experiment 1 also compares two losses: Dice + BCE and Dice + focal loss.

## Training configuration

- Loss: soft Dice computed over the whole batch + binary cross-entropy (or focal loss, γ = 2).
- AdamW, learning rate 1e-4, weight decay 1e-4, cosine decay to 1e-6, batch size 8, dropout 0.2 in the deepest
  layer, mixed precision, seed 42, at most 50 epochs.
- The checkpoint kept is the epoch with the best mean validation Dice over 3 consecutive epochs. Training stops after
  10 epochs without improvement.
- The decision threshold stays at 0.5 unless another value gains at least 0.01 of validation Dice.

## Evaluation metrics

Metrics are computed per slice at the original image size, then averaged.

- **Dice** = 2·TP / (2·TP + FP + FN) and **IoU** = TP / (TP + FP + FN). An empty mask with an empty prediction scores 1;
  any prediction on an empty mask scores 0.
- **Dice lesion**, **precision**, **recall**: on slices with a lesion only.
- **Detection**: share of lesion slices where the prediction touches the mask. **Empty predictions**: share of lesion
  slices with no prediction. **False alarms**: share of empty masks with a prediction.
- **Micro Dice**: Dice of all pixels pooled together.

## Results

**Validation** (ACR5_1, 72 slices):

| Model | Loss | Epochs | Selected epoch | Smoothed Dice | Dice | Dice lesion | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **U-Net** | Dice + BCE | 16 | 6 | **0.628** | **0.647** | 0.696 | 0.736 | 0.760 |
| U-Net | Dice + focal | 17 | 7 | 0.587 | 0.587 | 0.645 | 0.735 | 0.633 |
| Attention U-Net | Dice + BCE | 16 | 6 | 0.619 | 0.621 | 0.605 | 0.750 | 0.560 |
| ResNet34 U-Net | Dice + BCE | 21 | 11 | 0.587 | 0.586 | 0.550 | 0.738 | 0.533 |

Dice + BCE was also more stable than Dice + focal (standard deviation of the validation Dice over the last 10 epochs:
0.034 against 0.122). Threshold check on validation: 0.3 → 0.429, 0.4 → 0.625, 0.5 → 0.647, 0.6 → 0.638,
0.7 → 0.649; 0.5 is kept because 0.7 gains only 0.002.

**Cross-validation** of the selected configuration (U-Net, Dice + BCE, 3 folds by patient, `splits.json`):

| Fold | Validation patients | Smoothed Dice | Dice lesion |
|---|---|---:|---:|
| 1 | ACR5_1, ACR5_23, ACR5_9 | 0.524 | 0.178 |
| 2 | ACR5_19, ACR5_25 | 0.485 | 0.631 |
| 3 | ACR5_24, ACR5_4 | 0.287 | 0.064 |
| Mean ± std | | 0.432 ± 0.127 | 0.291 ± 0.299 |

The scores depend strongly on the patient, and the single validation patient gives an optimistic estimate.

**Test** (ACR5_3 and ACR5_5, 279 slices with a lesion), selected model:

| Dice | IoU | Precision | Recall | Detection | Empty predictions | Micro Dice |
|---:|---:|---:|---:|---:|---:|---:|
| 0.527 | 0.457 | 0.578 | 0.521 | 69.9 % | 21.5 % | 0.730 |

- By patient: ACR5_3 0.777, ACR5_5 0.197 (no prediction on 48 % of its lesion slices).
- By lesion size: small (≤ 500 px, 56 slices) 0.431, medium (215) 0.540, large (> 2,000 px, 8) 0.868.
- Errors: 163 good (Dice ≥ 0.5), 28 under-segmented, 4 over-segmented, 60 missed with no prediction, 24 missed
  at the wrong location.

The `Baseline model` rows in the result files come from an earlier configuration (learning rate 1e-3, Dice per image)
evaluated on the same test patients. All scores measure agreement with automatic pseudo-labels, not clinical accuracy.

## Final model

Experiment 1, U-Net with Dice + BCE, weights of epoch 6, threshold 0.5: `results/final_model/best.pt`. It stores the
weights together with the architecture, input size, normalisation and threshold. The interface loads this file.

## Running the notebook

1. Open the notebook in Google Colab with a GPU runtime.
2. Upload `annotation/annotated_dataset.zip` to `/content/` (or set `DATA_ZIP`), and keep
   `AUTHORIZED_ENVIRONMENT = True`.
3. Run all cells. Results are written to `RESULTS_DIR` on Google Drive; an interrupted run resumes from its last
   checkpoint. The last cell zips them as `segmentation_results.zip`.

## Results folder

| Path | Content |
|---|---|
| `comparison.csv`, `comparison_curves.png` | validation comparison of all runs |
| `experiment_*/` | configuration, per-epoch history and learning curves of each model; `best.pt` weights for experiments 2 and 3 |
| `experiment_1_unet/loss_*` | Dice + BCE and Dice + focal runs, and the loss choice |
| `evaluation/` | dataset statistics, threshold check, validation and test results per slice, size, patient and error type, cross-validation |
| `cross_validation/fold_*/` | configuration and history of each fold |
| `final_model/` | `best.pt` (experiment 1 weights), metrics, model description, exported inference code |
