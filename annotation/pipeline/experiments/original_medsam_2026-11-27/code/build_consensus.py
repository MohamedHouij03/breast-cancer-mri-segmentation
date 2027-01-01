
import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path("outputs/temporal_test")
OUT = Path("outputs/consensus")
OUT.mkdir(parents=True, exist_ok=True)

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)
    aa = (a[2]-a[0]) * (a[3]-a[1])
    ab = (b[2]-b[0]) * (b[3]-b[1])

    return inter / (aa + ab - inter + 1e-8)


reports = {}

for path in ROOT.rglob("features.json"):
    data = json.loads(path.read_text())

    if not data["image"].startswith("ACR5_19_W"):
        continue

    if not data["image"].endswith("_13.jpg"):
        continue

    phase = int(data["image"].split("_W")[1].split("_")[0])
    reports[phase] = (path.parent, data["proposals"])

if set(reports) != set(range(8)):
    raise ValueError("Missing acquisition reports")

# Track candidates automatically
tracks = []

for ref in reports[0][1]:
    matches = []

    for phase in range(8):
        folder, proposals = reports[phase]

        if not proposals:
            continue

        best = max(proposals, key=lambda p: iou(
            ref["bbox_xyxy"], p["bbox_xyxy"]
        ))

        overlap = iou(ref["bbox_xyxy"], best["bbox_xyxy"])

        if overlap >= 0.3:
            matches.append((folder, best, overlap))

    tracks.append((ref, matches))

# Select the most persistent candidate
reference, matches = max(
    tracks,
    key=lambda t: (
        len(t[1]),
        np.mean([m[2] for m in t[1]])
    )
)

if len(matches) < 6:
    raise ValueError("No sufficiently persistent candidate")

# Load corresponding segmentation masks
masks = []

for folder, proposal, overlap in matches:
    path = folder / f"proposal_{proposal['proposal_id']}.png"

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(path)

    masks.append(mask > 0)

# Pixel-wise voting
votes = np.sum(np.stack(masks), axis=0)

consensus = (votes >= 6).astype(np.uint8) * 255

cv2.imwrite(str(OUT / "consensus_mask.png"), consensus)

# Create voting heatmap
heatmap = cv2.applyColorMap(
    (votes / 8 * 255).astype(np.uint8),
    cv2.COLORMAP_JET
)

cv2.imwrite(str(OUT / "voting_heatmap.png"), heatmap)

# Overlay consensus on original image
image = cv2.imread("data/raw/ACR5_19_W0_13.jpg")

if image is None or image.shape[:2] != consensus.shape:
    raise ValueError("Image and mask dimensions do not match")

overlay = image.copy()
overlay[consensus > 0] = (0, 255, 0)

result = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)

cv2.imwrite(str(OUT / "consensus_overlay.png"), result)

print("Selected proposal:", reference["proposal_id"])
print("Persistence:", len(matches), "/ 8")
print("Consensus area:", np.count_nonzero(consensus))
print("Results saved in:", OUT)
