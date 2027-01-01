import cv2
import numpy as np
import subprocess
import sys
import torch
import os
from pathlib import Path

# Acquisition phase (W0-W7)
phase = int(sys.argv[1]) if len(sys.argv) > 1 else 7

if not 0 <= phase <= 7:
    raise ValueError("Phase must be between 0 and 7")

# Configuration
image_path = Path(f"data/raw/ACR5_19_W{phase}_13.jpg")
mask_path = Path("outputs/consensus/consensus_mask.png")
checkpoint = Path("checkpoints/medsam_vit_b.pth")
medsam_script = Path("external/MedSAM/MedSAM_Inference.py")

output = Path(f"outputs/medsam_w{phase}")
output.mkdir(parents=True, exist_ok=True)

# Load image and consensus mask
image = cv2.imread(str(image_path))
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise ValueError("Unable to load image or mask")

if image.shape[:2] != mask.shape:
    raise ValueError("Image and mask dimensions differ")

# Automatically generate bounding box
ys, xs = np.nonzero(mask > 0)

if len(xs) == 0:
    raise ValueError("Consensus mask is empty")

h, w = mask.shape
padding = 5

box = [
    max(0, int(xs.min()) - padding),
    max(0, int(ys.min()) - padding),
    min(w, int(xs.max()) + padding + 1),
    min(h, int(ys.max()) + padding + 1)
]

print("Automatic bounding box:", box)

# Save input as PNG
input_png = output / "input.png"
cv2.imwrite(str(input_png), image)

# GPU selection
device = "cuda:0" if torch.cuda.is_available() else "cpu"

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Run MedSAM
subprocess.run([
    sys.executable,
    str(medsam_script),
    "-i", str(input_png),
    "-o", str(output),
    "--box", str(box),
    "--device", device,
    "-chk", str(checkpoint)
], check=True, env={**os.environ, "MPLBACKEND": "Agg"})

# Load MedSAM prediction
prediction = cv2.imread(
    str(output / "seg_input.png"),
    cv2.IMREAD_GRAYSCALE
)

if prediction is None:
    raise ValueError("MedSAM output missing")

if prediction.shape != mask.shape:
    raise ValueError("Prediction dimensions differ")

prediction = prediction > 0
consensus = mask > 0

# Compare MedSAM with consensus
intersection = np.logical_and(prediction, consensus).sum()
union = np.logical_or(prediction, consensus).sum()

iou = intersection / (union + 1e-8)

dice = (
    2 * intersection /
    (prediction.sum() + consensus.sum() + 1e-8)
)

print("\n=== SEGMENTATION COMPARISON ===")
print("Consensus area:", consensus.sum())
print("MedSAM area:", prediction.sum())
print(f"IoU: {iou:.4f}")
print(f"Dice: {dice:.4f}")

# Save MedSAM mask
cv2.imwrite(
    str(output / "medsam_mask.png"),
    prediction.astype(np.uint8) * 255
)

# Generate MedSAM overlay
overlay = image.copy()
overlay[prediction] = (0, 255, 0)

result = cv2.addWeighted(
    image, 0.65, overlay, 0.35, 0
)

cv2.imwrite(
    str(output / "medsam_overlay.png"), result
)

# Generate consensus overlay on W7
consensus_overlay = image.copy()
consensus_overlay[consensus] = (0, 255, 255)

consensus_result = cv2.addWeighted(
    image, 0.65, consensus_overlay, 0.35, 0
)

# Generate disagreement visualization
comparison = image.copy()

# Yellow: consensus only
comparison[consensus & ~prediction] = (0, 255, 255)

# Red: MedSAM only
comparison[prediction & ~consensus] = (0, 0, 255)

# Green: agreement
comparison[prediction & consensus] = (0, 255, 0)

comparison = cv2.addWeighted(
    image, 0.5, comparison, 0.5, 0
)

# Side-by-side comparison
panels = [
    image.copy(),
    consensus_result,
    result,
    comparison
]

titles = [
    "Original W7",
    "Consensus",
    "MedSAM",
    "Agreement"
]

for panel, title in zip(panels, titles):
    cv2.putText(
        panel, title, (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45, (255, 255, 255), 1
    )

combined = np.hstack(panels)

cv2.imwrite(
    str(output / "comparison.png"),
    combined
)

print("\nResults saved in:", output)
print("Research masks only. Not clinically validated.")
