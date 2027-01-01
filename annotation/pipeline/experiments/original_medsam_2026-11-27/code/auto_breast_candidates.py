"""Research-only 2D breast MRI candidate proposal tool.

Not a tumor detector, clinical diagnostic tool, BI-RADS or Kaiser score.
Designed for the supplied downward-facing breast JPG screenshot layout.
All thresholds and ranking weights are unvalidated engineering heuristics.
No manual ROI selection. No network access or pretrained model required.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import disk, opening, closing

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))   # annotation/pipeline
from medsam_annotation.paths import inside_annotation  # noqa: E402


def largest_component(mask):
    labels, count = ndi.label(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def breast_roi(image):
    """Layout-specific approximate mask, NOT anatomical segmentation."""
    h, w = image.shape
    valid = np.zeros_like(image, dtype=bool)
    # Screenshots supplied here have chest above and annotation text below.
    valid[round(0.34*h):round(0.95*h), round(0.05*w):round(0.95*w)] = True
    smooth = cv2.GaussianBlur(image, (0, 0), 1.3)
    tissue = closing((smooth > 12) & valid, disk(4)) & valid
    tissue = largest_component(ndi.binary_fill_holes(tissue))
    # Suppress strong skin-edge responses; can exclude peripheral lesions.
    return ndi.distance_transform_edt(tissue) >= 4


def unit(value):
    return float(np.clip(value, 0, 1))


def features(image, smoothed, region, mask, roi, distance, scale):
    # Compare intensity against surrounding tissue, not air or text.
    ring = ndi.binary_dilation(mask, structure=disk(6)) & ~mask & roi
    if ring.sum() < 12:
        return None
    inner = image[mask].astype(np.float32)
    outer = image[ring].astype(np.float32)
    local_contrast = float(np.median(smoothed[mask]) - np.median(smoothed[ring]))
    if local_contrast <= 0:
        return None
    circularity = unit(4*np.pi*region.area / (region.perimeter_crofton**2 + 1e-8))
    solidity = unit(region.solidity)
    irregularity = unit(((1-circularity) + (1-solidity))/2)
    # Local variation is not actual contrast enhancement.
    variation = float(np.std(inner))
    # Signal variation in the inner rim versus the core. This is NOT rim enhancement.
    core = ndi.binary_erosion(mask, structure=disk(3))
    rim = mask & ~core
    rim_difference = float(np.mean(image[rim]) - np.mean(image[core])) if core.any() and rim.any() else None
    # Thin structures and mask-boundary artifacts receive a penalty, not a hard medical exclusion.
    edge_penalty = float(np.mean(distance[mask] < 3))
    compactness = unit(1 - region.eccentricity)
    contrast_score = unit(local_contrast / scale)
    variation_score = unit(variation / scale)
    score = (0.55*contrast_score + 0.20*irregularity +
             0.15*variation_score + 0.10*compactness) * (1-0.65*edge_penalty)
    return {
        'bbox_xyxy': [int(region.bbox[1]), int(region.bbox[0]), int(region.bbox[3]), int(region.bbox[2])],
        'area_px': int(region.area),
        'local_signal_difference': round(local_contrast, 3),
        'circularity': round(circularity, 3),
        'solidity': round(solidity, 3),
        'shape_irregularity_proxy': round(irregularity, 3),
        'signal_std': round(variation, 3),
        'rim_minus_core_signal': None if rim_difference is None else round(rim_difference, 3),
        'eccentricity': round(float(region.eccentricity), 3),
        'edge_penalty': round(edge_penalty, 3),
        'proposal_rank_score': round(float(score), 4),
    }


def propose(image, top_k=3):
    roi = breast_roi(image)
    if roi.sum() < 300:
        return roi, [], 'No sufficiently large approximate breast ROI; review layout.'
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2)
    distance = ndi.distance_transform_edt(roi)
    scale = max(10.0, float(np.percentile(smooth[roi], 95) - np.percentile(smooth[roi], 20)))
    candidates = []
    # Multi-threshold region extraction; not a calibrated lesion detector.
    for q in (65, 75, 85, 90):
        threshold = np.percentile(smooth[roi], q)
        for radius in (2, 4):
            mask = opening((smooth > threshold) & roi, disk(radius))
            mask = closing(mask, disk(3)) & roi
            labels, _ = ndi.label(mask)
            for r in regionprops(labels):
                if r.area < 40 or r.area > 0.40*roi.sum():
                    continue
                component = labels == r.label
                data = features(image, smooth, r, component, roi, distance, scale)
                if data is not None:
                    data['threshold_percentile'] = q
                    data['opening_radius_px'] = radius
                    candidates.append((data, component))
    candidates.sort(key=lambda item: item[0]['proposal_rank_score'], reverse=True)
    selected = []
    # Suppress duplicate proposals of the same structure, even if nested.
    for data, mask in candidates:
        if any(np.count_nonzero(mask & old) / max(1, min(mask.sum(), old.sum())) > 0.50
               for _, old in selected):
            continue
        selected.append((data, mask))
        if len(selected) >= top_k:
            break
    return roi, selected, 'Research proposals only; not clinically validated.'


def process(path, out, top_k):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    roi, candidates, status = propose(image, top_k)
    out.mkdir(parents=True, exist_ok=True)
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # Show the approximate ROI separately, so cropping failures are visible.
    cv2.imwrite(str(out/'breast_roi.png'), roi.astype(np.uint8)*255)
    roi_view = overlay.copy()
    contours, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(roi_view, contours, -1, (255, 200, 0), 1)
    cv2.imwrite(str(out/'roi_overlay.png'), roi_view)
    combined = np.zeros_like(image)
    records = []
    for i, (data, mask) in enumerate(candidates, 1):
        combined[mask] = 255
        color = np.array([0, 180, 255], dtype=np.float32)
        overlay[mask] = (overlay[mask]*0.65 + color*0.35).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 180, 255), 1)
        x1, y1, x2, y2 = data['bbox_xyxy']
        cv2.rectangle(overlay, (x1, y1), (x2-1, y2-1), (0, 180, 255), 1)
        cv2.putText(overlay, f'P{i}', (x1, max(10, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 180, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out/f'proposal_{i}.png'), mask.astype(np.uint8)*255)
        records.append({'proposal_id': i, **data})
    cv2.imwrite(str(out/'proposals.png'), combined)
    cv2.imwrite(str(out/'overlay.png'), overlay)
    report = {
        'image': path.name,
        'status': status,
        'clinical_diagnosis': None,
        'image_shape_hw': list(image.shape),
        'approx_roi_fraction': round(float(roi.mean()), 4),
        'unavailable_features': ['true contrast enhancement', 'washout kinetics', 'edema', 'ADC', 'validated spiculation', 'non-mass enhancement characterization'],
        'proposals': records,
    }
    (out/'features.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='One JPG/PNG or directory of images')
    parser.add_argument('--output', type=Path, default=Path('outputs/auto_candidates'))
    parser.add_argument('--top-k', type=int, default=3, help='Maximum proposals per image; not a diagnostic threshold')
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    src = inside_annotation(args.input)
    args.output = inside_annotation(args.output)
    if not src.exists():
        parser.error('Input does not exist')
    paths = [src] if src.is_file() else sorted(p for p in src.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not paths:
        parser.error('No images found')
    for p in paths:
        rel = Path(p.stem) if src.is_file() else p.relative_to(src).with_suffix('')
        try:
            report = process(p, args.output/rel, args.top_k)
            print(f'{p.name}: {len(report["proposals"])} proposals (not confirmed lesions)')
        except (ValueError, OSError, cv2.error) as exc:
            print(f'{p}: ERROR: {exc}')


if __name__ == '__main__':
    main()
