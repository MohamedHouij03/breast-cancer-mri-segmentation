"""Candidate proposals: the functions of the original experiment, unchanged.

Copied verbatim from experiments/original_medsam_2026-11-27/code/auto_breast_candidates.py
(largest_component, breast_roi, unit, features, propose). Only the command-line part
(process, main) is left out. Do not edit these functions: they define the approach.

Speed change (2026-12-29), results unchanged: the per-region dilation (disk 6) and erosion (disk 3)
in `features` run on a window around the region (its box plus the structuring-element radius plus
1) instead of the whole image. Pixels farther away cannot change. Window borders that are not image
borders are out of reach of the structuring element, so the output is bit-identical.
In `propose`, the binary opening and closing use scipy's binary operators instead of skimage's grey
operators. On a boolean mask that stays more than 4 px from the image border (the ROI excludes the
outer 5 % of rows and columns), both give the same result.
`scripts/check_candidates_speedup.py` checks this against the verbatim original. On a 425 x 425
DUKE slice this cuts `propose` about 3x.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import disk, closing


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


def _windowed(op, mask, region, radius):
    """op(mask, structure=disk(radius)) restricted to the region's box + radius + 1 (identical result)."""
    r0, c0, r1, c1 = region.bbox
    H, W = mask.shape
    m = radius + 1
    a0, b0, a1, b1 = max(0, r0 - m), max(0, c0 - m), min(H, r1 + m), min(W, c1 + m)
    out = np.zeros_like(mask, dtype=bool)
    out[a0:a1, b0:b1] = op(mask[a0:a1, b0:b1], structure=disk(radius))
    return out


def features(image, smoothed, region, mask, roi, distance, scale):
    # Compare intensity against surrounding tissue, not air or text.
    ring = _windowed(ndi.binary_dilation, mask, region, 6) & ~mask & roi
    if ring.sum() < 12:
        return None
    inner = image[mask].astype(np.float32)
    local_contrast = float(np.median(smoothed[mask]) - np.median(smoothed[ring]))
    if local_contrast <= 0:
        return None
    circularity = unit(4*np.pi*region.area / (region.perimeter_crofton**2 + 1e-8))
    solidity = unit(region.solidity)
    irregularity = unit(((1-circularity) + (1-solidity))/2)
    # Local variation is not actual contrast enhancement.
    variation = float(np.std(inner))
    # Signal variation in the inner rim versus the core. This is NOT rim enhancement.
    core = _windowed(ndi.binary_erosion, mask, region, 3)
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
            mask = ndi.binary_opening((smooth > threshold) & roi, structure=disk(radius))
            mask = ndi.binary_closing(mask, structure=disk(3)) & roi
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
