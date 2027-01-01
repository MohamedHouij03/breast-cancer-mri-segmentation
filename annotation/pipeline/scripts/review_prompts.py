"""Local, provisional re-prompting of ACR5 from CV tracks and existing masks.

Run from annotation/pipeline with .venv/Scripts/python.exe -B scripts/review_prompts.py
The cache is private, stores only votes and geometry, and cannot replace the
original annotations or any validation output. No patient IDs drive the rules.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.consensus import box_from_mask

SRC = ROOT.parent / "annotated_dataset_provisional"
V1 = ROOT.parent / "annotated_dataset"
OUT = ROOT.parent / "annotated_dataset_review"
CACHE = ROOT / "outputs" / "review_votes"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def index():
    groups = defaultdict(lambda: defaultdict(list))
    with (SRC / "annotations.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["patient"]][int(row["slice"])].append(row)
    return groups


def read(path):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(path)
    return a


def patient_data(name, groups):
    masks, images, tracks, records = {}, {}, {}, {}
    with np.load(ROOT / "outputs" / "acr5_provisional" / (name + ".npz")) as f:
        for i, rec in enumerate(json.loads(str(f["meta"]))):
            z = rec["slice"]
            records[z] = rec
            rows = groups[z]
            rows.sort(key=lambda r: r["phase"])
            if [Path(r["image_file"]).name for r in rows] != rec["files"]:
                raise ValueError("Phase order or image set changed")
            images[z] = np.stack([read(SRC / r["image_file"]) for r in rows])
            masks[z] = read(SRC / rows[-1]["mask_file"]) > 0
            if "chosen" in rec:
                a = np.unpackbits(f[f"{i}_cv"])[:masks[z].size]
                tracks[z] = a.reshape(masks[z].shape).astype(bool)
    return masks, images, tracks, records


def box(m):
    return np.array(box_from_mask(m, 0))


def region(shape, bounds):
    a = np.zeros(shape, bool)
    x, y, X, Y = bounded(shape, bounds, 0)
    a[y:Y, x:X] = True
    return a


def bounded(shape, bounds, padding=5):
    h, w = shape
    b = np.rint(bounds).astype(int) + [-padding, -padding, padding, padding]
    return np.clip(b, 0, [w, h, w, h]).tolist()


def components(mask):
    n, labels = cv2.connectedComponents(mask.astype("uint8"))
    return [labels == j for j in range(1, n)]


def intensity_core(images, window, anchor, percentile=None):
    """Local CV signal support. No morphological changes to the predicted mask."""
    signal = cv2.GaussianBlur(np.median(images, 0).astype("float32"), (0, 0), 2)
    v = signal[window]
    level = cv2.threshold(v.astype("uint8"), 0, 255, cv2.THRESH_OTSU)[0]
    if percentile:
        level = max(level, np.percentile(v, percentile))
    parts = components(window & (signal > level))
    return max(parts, key=lambda m: (m & anchor).sum(), default=np.zeros_like(anchor))


def gaps(masks):
    return [z for z, m in masks.items() if not m.any() and z-1 in masks and z+1 in masks
            and (masks[z-1] & masks[z+1]).any()]


def plan(masks, images, tracks, records):
    """Each retry needs two different sources of prompt support."""
    shape = next(iter(masks.values())).shape
    h, w = shape
    jobs = {}
    for z in gaps(masks):
        a, b = masks[z-1], masks[z+1]
        # Decode in the missing image itself. Neither neighbour is copied.
        jobs[z] = ("gap", [bounded(shape, (box(a)+box(b))/2), bounded(shape, box(a | b))])

    def candidate(z):
        r = records[z]
        return r["candidates"][r["chosen"]]

    # breast_roi crops the top and side and then excludes a 3 px margin.
    # Repeated contacts by a broad, enhancing track indicate a censored box.
    top = [z for z, m in tracks.items() if box(m)[1] <= round(.34*h)+4
           and np.ptp(np.nonzero(m)[1]) >= .20*w and candidate(z)["enh"] >= 1.2]
    if len(top) >= 5:
        for z in range(max(min(records), min(top)-2), min(max(records), max(top)+5)+1):
            near = [j for j in top if abs(j-z) <= 4]
            if len(near) < 2:
                if z < min(top) or z > max(top)+5:
                    continue
                near = top[-3:]
            x, y, X, Y = np.median([box(tracks[j]) for j in near], 0)
            if z > max(top)+2:
                # Last measured positions, including off-chain tail proposals.
                near_boxes = [box(masks[j]) for j in masks if abs(j-z) <= 2 and masks[j].any()
                              and box(masks[j])[1] <= round(.34*h)+6]
                if len(near_boxes) < 2:
                    continue
                x, y, X, Y = np.median(near_boxes, 0)
            # Infer a search window from the non-truncated transverse extent.
            # This changes the prompt only. The segmenter supplies the boundary.
            width = X - x
            spatial = [x, min(y, Y-width), X, Y]
            anchor = region(shape, spatial)
            if z > max(top) and not any((masks[j] & anchor).any() for j in masks if abs(j-z) <= 1):
                continue
            win = region(shape, bounded(shape, spatial, 7))
            core = intensity_core(images[z], win, anchor)
            if core.any():
                jobs[z] = ("top_clip", [bounded(shape, spatial), bounded(shape, box(core)),
                                        bounded(shape, spatial, 1)])

    # A lateral track can grow long spurs when it includes the skin outline.
    # Locate its persistent thick centre rather than following the full extent.
    side = [z for z, m in tracks.items() if box(m)[0] <= round(.05*w)+4
            or box(m)[2] >= round(.95*w)-4]
    if len(side) >= 5:
        for z in side:
            near = [j for j in side if abs(z-j) <= 3]
            centres = []
            for j in near:
                dt = cv2.distanceTransform(tracks[j].astype("uint8"), cv2.DIST_L2, 5)
                _, radius, _, (x, y) = cv2.minMaxLoc(dt)
                centres.append([x, y, radius])
            cx, cy, radius = np.median(centres, 0)
            if radius < 6:
                continue
            d = 1.5*radius
            spatial = [cx-d, cy-d, cx+d, cy+d]
            win = region(shape, bounded(shape, spatial, 6))
            core = intensity_core(images[z], win, tracks[z])
            if core.any() and (core & tracks[z]).sum() > 0:
                jobs[z] = ("side_clip", [bounded(shape, box(core)), bounded(shape, spatial),
                                         bounded(shape, box(core), 2)])
    # Bright end of a reliable track may have no original candidate because
    # the normal detector requires persistence in the top 3 at every slice.
    primary = [j for j in tracks if records[j]["chain_rank"] == 1 and (tracks[j] & masks[j]).any()]
    if len(primary) >= 4 and len(top) < 5:
        start = min(primary)
        if all(j in primary and candidate(j)["enh"] > 1.15 for j in range(start, start+3)):
            anchor = masks[start]
            for z in (start-1, start-2):
                if z not in images or masks[z].any() or z in jobs:
                    break
                win = region(shape, bounded(shape, box(anchor), 12))
                core = intensity_core(images[z], win, anchor, 82)
                if (core & anchor).sum() < 0.15*anchor.sum():
                    break
                jobs[z] = ("end", [bounded(shape, box(core)), bounded(shape, box(anchor)),
                                   bounded(shape, box(core), 2)])
                anchor = core
    return jobs


def local_signal(images, window, anchor, percentile=65):
    """Phase-persistent component in the local window, before MedSAM."""
    smooth = np.stack([cv2.GaussianBlur(v.astype("float32"), (0, 0), 2) for v in images])
    cut = np.percentile(smooth[:, window], percentile, axis=1)
    support = window & ((smooth > cut[:, None, None]).sum(0) >= .75*len(images))
    return max(components(support), key=lambda x: (x & anchor).sum(), default=np.zeros_like(anchor))


def verify_gap(masks, images, z):
    # The two neighbours need not have similar size. Use a third, in-plane
    # source of localization, independent of their two prompt sizes.
    a, b = masks[z-1], masks[z+1]
    window = region(a.shape, bounded(a.shape, box(a | b), 6))
    core = local_signal(images[z], window, a | b, 75)
    if not core.any():
        return None
    return ("local_gap", [bounded(a.shape, box(core)), bounded(a.shape, box(core), 2)])


def cache_file(name, z, images, job):
    key = hashlib.sha256(images.tobytes()+json.dumps(job).encode()).hexdigest()[:12]
    return CACHE / f"{name}_{z}_{key}.npz"


def bridge(name, z, images, jobs):
    """Cross-check a contested clipped box from both adjacent phase votes."""
    anchors = []
    for j in (z-1, z+1):
        if j not in jobs or jobs[j][0] != "top_clip":
            return None
        with np.load(cache_file(name, j, images[j], jobs[j])) as f:
            votes = f["votes"] >= .75*len(images[j])
            m = votes.sum(0) >= 2
            if not m.any() or min((m & a).sum()/m.sum() for a in votes) < .70:
                return None
            anchors.append(m)
    a, b = anchors
    return ("bridge", [bounded(a.shape, (box(a)+box(b))/2), bounded(a.shape, box(a | b))])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, groups in index().items():
        m, images, tracks, records = patient_data(name, groups)
        jobs_by_z = plan(m, images, tracks, records)
        requested = list(jobs_by_z.items())
        requested.extend((z, verify_gap(m, images, z)) for z in gaps(m))
        if "--bridge" in sys.argv:
            from review_corrections import retry
            requested = [(z, bridge(name, z, images, jobs_by_z)) for z, job in jobs_by_z.items()
                         if job[0] == "top_clip" and retry(name, z, job, m, images[z], tracks)[2]]
        for z, job in requested:
            if job is None:
                continue
            f = cache_file(name, z, images[z], job)
            print(name, z, *job, "cached" if f.exists() else "")
            if not f.exists():
                jobs.append((f, job, images[z]))
    if not jobs or "--plan" in sys.argv:
        return
    from medsam_annotation.medsam import MedSAM
    model = MedSAM()
    print("Inference", model.device, len(jobs), flush=True)
    for i, (f, (reason, boxes), images) in enumerate(jobs, 1):
        votes = np.zeros((len(boxes), *images.shape[1:]), np.uint8)
        areas = []
        for im in images:
            embedding = model.embed(cv2.cvtColor(im, cv2.COLOR_GRAY2RGB))
            ms = np.stack([model.segment(embedding, b, *im.shape) for b in boxes])
            votes += ms.astype("uint8")
            areas.append(ms.sum((1, 2)))
            del embedding
        tmp = f.with_suffix(".part.npz")
        np.savez_compressed(tmp, votes=votes, areas=areas, boxes=boxes)
        tmp.replace(f)
        print(f"{i}/{len(jobs)} {f.stem} {reason}", flush=True)


if __name__ == "__main__":
    main()
