"""Verify current masks and build an offline viewer with no legacy dataset dependencies."""
from collections import Counter, defaultdict
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import SimpleITK as sitk
import review_prompts as rp
from export_review import png, overlay
from make_sheets import tile, grid
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsam_annotation.paths import inside_annotation  # noqa: E402


def csp_hash(page, tag):
    """CSP source of the page's inline <tag> block (its SHA-256), so the page needs no 'unsafe-inline'."""
    body = page.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
    return "'sha256-" + base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode() + "'"


def main():
    OUT = inside_annotation(sys.argv[1]) if len(sys.argv) > 1 else rp.ROOT.parent / "annotated_dataset"
    if not json.loads((OUT/"validation_report.json").read_text())["passed"] or (OUT/"INCOMPLETE.txt").exists():
        raise ValueError("Finish the export first")
    data = defaultdict(lambda: defaultdict(list))
    with (OUT/"annotations.csv").open() as f:
        for r in csv.DictReader(f):
            data[r["patient"]][int(r["slice"])].append(r)
    cards = []
    alternatives = {}
    counts = Counter()
    for name, groups in data.items():
        tiles = []
        for z in sorted(groups):
            phases = {}
            for r in sorted(groups[z], key=lambda row: row["phase"]):
                ph = r["phase"]
                mask_file = OUT/r["mask_file"]
                if rp.digest(mask_file) != r["sha256_mask"]:
                    raise ValueError(mask_file)
                m = rp.read(mask_file) > 0
                raw = r["image_file"]
                im = rp.read(OUT/raw)
                rel = f"overlays/{name}/{name}_{ph}_{z}_overlay.png"
                if m.any() and not np.array_equal(cv2.imread(str(OUT/rel)), overlay(im, m)):
                    raise ValueError("Contour mismatch " + rel)
                display = [raw, rel if m.any() else raw]
                layers = [(m, (0, 255, 0))]
                ref = r["alternative_segmentation"]
                if ref:
                    if ref not in alternatives:
                        alternatives[ref] = sitk.GetArrayFromImage(sitk.ReadImage(str(OUT/ref)))
                    a = alternatives[ref][int(r["slicer_slice_index"])] > 0
                    if not a.any() or a.shape != m.shape:
                        raise ValueError("Alternative mismatch " + ref)
                    layers.append((a, (0, 174, 255)))
                    preview = f"qc/alternatives/{name}/{name}_{ph}_{z}.png"
                    view = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                    contours, _ = cv2.findContours(a.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(view, contours, -1, (0,174,255), 1)
                    if not np.array_equal(cv2.imread(str(OUT/preview)), view):
                        raise ValueError("Alternative preview mismatch " + ref)
                    display.append(preview)
                phases[ph] = display
                counts[r["change"]] += 1
            tiles.append(tile(im, layers, f"s{z} {ph}", "ALTERNATIVE" if ref else
                              "CHECK" if r["review_priority"] == "high" else ""))
            cards.append(dict(p=name,z=z,state=r["change"],priority=r["review_priority"],
                              why=r["review"],audit=r["audit_flags"],empty=r["empty_reason"],
                              area=int(r["mask_area_px"]),phases=phases))
        png(OUT/"qc/overview"/(name+".png"), grid(tiles,8))
    if sum(counts.values()) != 2041 or len(cards) != 256:
        raise ValueError("Missing cases")
    report = dict(image_changes=counts, current_mask_hashes_match=True,
                  positive_overlays_match=True, alternative_volumes=len(alternatives),
                  slice_changes=Counter(r["state"] for r in cards),
                  review_priority=Counter(r["priority"] for r in cards))
    (OUT/"qc/review_checks.json").write_text(json.dumps(report, indent=2))
    page = (rp.ROOT/"scripts/review_template.html").read_text(encoding="utf-8")
    page = page.replace("/*DATA*/", json.dumps(cards).replace("<",r"\u003c"))
    page = page.replace("'sha256-STYLE_HASH'", csp_hash(page, "style"))
    page = page.replace("'sha256-SCRIPT_HASH'", csp_hash(page, "script"))
    (OUT/"review.html").write_text(page, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
