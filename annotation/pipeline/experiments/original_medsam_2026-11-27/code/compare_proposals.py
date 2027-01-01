import json
import numpy as np
from pathlib import Path

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    return intersection / (area_a + area_b - intersection + 1e-8)


# Load all eight feature reports
reports = {}

for path in Path("outputs/temporal_test").rglob("features.json"):
    data = json.loads(path.read_text())
    phase = int(data["image"].split("_W")[1].split("_")[0])
    reports[phase] = data["proposals"]

if set(reports) != set(range(8)):
    raise ValueError("Expected reports for W0 through W7")

# Automatically track every W0 candidate
for reference in reports[0]:

    matches = [(0, reference, 1.0)]

    for phase in range(1, 8):

        candidates = reports[phase]

        if not candidates:
            continue

        best = max(
            candidates,
            key=lambda p: iou(
                reference["bbox_xyxy"],
                p["bbox_xyxy"]
            )
        )

        overlap = iou(
            reference["bbox_xyxy"],
            best["bbox_xyxy"]
        )

        if overlap >= 0.3:
            matches.append((phase, best, overlap))

    print(f"\n=== W0 Proposal {reference['proposal_id']} ===")

    print(f"Persistence: {len(matches)}/8")
    print(f"Mean IoU: {np.mean([m[2] for m in matches]):.3f}")
    print(f"Mean area: {np.mean([m[1]['area_px'] for m in matches]):.1f}")
    print(f"Mean edge penalty: {np.mean([m[1]['edge_penalty'] for m in matches]):.3f}")

    for phase, proposal, overlap in matches:
        print(
            f"W{phase}: "
            f"P{proposal['proposal_id']} | "
            f"IoU={overlap:.3f} | "
            f"Area={proposal['area_px']}"
        )