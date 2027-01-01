
import cv2
import numpy as np
from pathlib import Path

output = Path("outputs/medsam_consensus")
output.mkdir(parents=True, exist_ok=True)

masks = []

# Load all eight MedSAM masks
for phase in range(8):
    path = Path(
        f"outputs/medsam_w{phase}/medsam_mask.png"
    )

    mask = cv2.imread(str(path), 0)

    if mask is None:
        raise FileNotFoundError(path)

    masks.append(mask > 0)

# Count pixel-level agreement
votes = np.sum(np.stack(masks), axis=0)

# Keep pixels detected in at least 6/8 acquisitions
consensus = votes >= 6

# Load classical CV consensus
original = cv2.imread(
    "outputs/consensus/consensus_mask.png", 0
)

if original is None:
    raise ValueError("Missing CV consensus mask")

original = original > 0

# Compare both methods
intersection = np.logical_and(original, consensus)
union = np.logical_or(original, consensus)

iou = intersection.sum() / (union.sum() + 1e-8)

dice = (
    2 * intersection.sum() /
    (original.sum() + consensus.sum() + 1e-8)
)

# Hybrid mask: agreement between both approaches
hybrid = intersection

# Save masks
for name, mask in [
    ("medsam_consensus", consensus),
    ("hybrid_mask", hybrid)
]:
    cv2.imwrite(
        str(output / f"{name}.png"),
        mask.astype(np.uint8) * 255
    )

# Load reference image
image = cv2.imread("data/raw/ACR5_19_W7_13.jpg")

if image is None or image.shape[:2] != consensus.shape:
    raise ValueError("Invalid reference image dimensions")

def overlay(mask, color):
    result = image.copy()
    result[mask] = color
    return cv2.addWeighted(image, 0.6, result, 0.4, 0)

panels = [
    image.copy(),
    overlay(original, (0, 255, 255)),
    overlay(consensus, (0, 255, 0)),
    overlay(hybrid, (255, 255, 0))
]

titles = [
    "Original",
    "CV Consensus",
    "MedSAM Consensus",
    "Hybrid Agreement"
]

for panel, title in zip(panels, titles):
    cv2.putText(
        panel, title, (5, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4, (255, 255, 255), 1
    )

cv2.imwrite(
    str(output / "comparison.png"),
    np.hstack(panels)
)

print("CV area:", original.sum())
print("MedSAM consensus area:", consensus.sum())
print("Hybrid area:", hybrid.sum())
print(f"IoU: {iou:.4f}")
print(f"Dice: {dice:.4f}")
print("Results saved:", output)
print("Research masks only - not medically validated.")
