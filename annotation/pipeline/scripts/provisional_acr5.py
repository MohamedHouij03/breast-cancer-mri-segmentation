"""PROVISIONAL ACR5 annotations: keep satisfactory v1 masks, recover lesions along tracks.

    python scripts/provisional_acr5.py [--patients ACR5_1 ...]

Historical merge step using configs/provisional.json, performed before independent evaluation.
This script requires the original v1 export. The current reviewed export cannot serve as v1.
Use validate_dataset.py --check-only to inspect the delivered files.

Inputs (read only):
- the original dataset `../annotated_dataset` (v1 at the time of the merge), which is read only;
- its audit flags, `results/audit/before/slice_audit.csv` and `image_audit.csv`;
- the provisional run, `outputs/acr5_provisional/<patient>.npz` (`scripts/annotate_acr5.py --provisional`).

Per slice position:
- O is the v1 mask (the union over phases; v1 uses the same mask for every phase);
- N is the tracked mask: hybrid, with agreement >= min_agreement, only on a lesion track of the
  neighbouring slices;
- a high flag is a v1 audit flag: isolated, jump, area_jump, fragmented, skin_edge or low_contrast.

| O | N | result | change |
|---|---|---|---|
| empty | empty | empty (`uncertain_empty`, reason from the track) | `empty` |
| empty | present | N | `added` |
| present, no high flag | empty or overlapping O | O | `kept` |
| present, no high flag | disjoint from O | O + N if a neighbouring slice supports O, else N | `added_region` (review) / `replaced` |
| present, high flag | present | N | `replaced` |
| present, high flag | empty | empty (`uncertain_empty`, `removed_unsupported`) | `removed` |

N is used only where it grows consistently along its track. It starts from the slices where it
confirms an unflagged v1 mask; a track that v1 never found starts from its slice of highest agreement.
It then extends slice by slice while the next mask shows no jump and no area jump against the
previous one, with the audit's own definitions: overlap, centroid shift <= 0.15 x image width,
area ratio <= 4. It stops at the first break. Slices beyond a break are `track_inconsistent`
(review).

The same mask is used for every phase of a slice, as in v1 (no phase-specific change without evidence).

Output: `../annotated_dataset_provisional/`. There are no image copies; image paths point to
`../annotated_dataset/images`.
- `masks/<patient>/<stem>.png`: binary 0/255, the same names as the v1 masks.
- `overlays/<patient>/<stem>_overlay.png`: for every image with a provisional mask.
- `overlays/_summary/<patient>_p<k>.png`: every slice x every phase (green = provisional mask; the
  note gives the change).
- `qc/before_after/<patient>.png`: v1 (red) against provisional (green), union over phases, drawn
  on the last phase.
- `changes.csv`: per slice, the decision and its reason, areas, v1 flags, track, and the SHA-256 of
  the v1 and provisional masks. Every change can be undone from it and the untouched v1 dataset.
- `annotations.csv` (per image), `README.md`.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset import overlay, slice_masks, slice_status  # noqa: E402
from make_sheets import grid, tile  # noqa: E402
from medsam_annotation.paths import inside_annotation  # noqa: E402

GREEN, RED = (0, 255, 0), (0, 0, 255)
SLICE_FLAGS = ["isolated", "jump", "area_jump"]
IMAGE_FLAGS = ["fragmented", "skin_edge", "low_contrast"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def consistent(a, b, width):
    """The audit's own definitions (scripts/audit_acr5.py): no jump, no area jump."""
    if not (a & b).any():
        return False
    ca, cb = (np.array(np.nonzero(m)).mean(1) for m in (a, b))
    ra = max(a.sum(), b.sum()) / max(1, min(a.sum(), b.sum()))
    return np.hypot(*(ca - cb)) <= 0.15 * width and ra <= 4


def accept_tracks(info, width):
    """Tracked masks that are accepted: grown along each track from its anchors while consistent."""
    accepted, rejected = {}, {}
    ranks = {x["rank"] for x in info.values() if x["N"] is not None}
    for r in ranks:
        nodes = sorted(z for z, x in info.items() if x["rank"] == r and x["N"] is not None)
        anchors = [z for z in nodes if info[z]["O"].any() and not info[z]["high"] and (info[z]["O"] & info[z]["N"]).any()]
        if not anchors:
            anchors = [max(nodes, key=lambda z: info[z]["agr"])]
        acc = {z: (info[z]["O"] if z in anchors and info[z]["O"].any() and not info[z]["high"] else info[z]["N"]) for z in anchors}
        for direction in (1, -1):
            for start in anchors:
                seq = [z for z in nodes if (z - start) * direction > 0]
                seq.sort(key=lambda z: abs(z - start))
                prev = start
                for z in seq:
                    if z in acc:
                        prev = z
                        continue
                    if abs(z - prev) > 2 or not consistent(acc[prev], info[z]["N"], width):
                        for q in seq[seq.index(z):]:        # this and every later slice of the track that way
                            if q not in acc:
                                rejected.setdefault(q, r)
                        break
                    acc[z] = info[z]["N"]
                    prev = z
        for z in acc:
            if z not in anchors or not (info[z]["O"].any() and not info[z]["high"]):
                accepted.setdefault(z, []).append(info[z]["N"])
            rejected.pop(z, None) if z in rejected and rejected[z] == r else None
    return accepted, rejected


def decide(x, acc_masks, neighbour_support):
    O, high = x["O"], x["high"]
    A = np.any(acc_masks, axis=0) if acc_masks else None
    if not O.any():
        return (A, "added") if A is not None else (np.zeros_like(O), "empty")
    if not high:
        if A is None or (O & A).any():
            return O, "kept"
        if any((O & m).any() for m in neighbour_support):    # a second region, supported by a neighbouring slice
            return O | A, "added_region"
        return A, "replaced"                                  # v1 region disjoint from the track and unsupported
    if A is None:
        return np.zeros_like(O), "removed"
    return (O, "kept") if np.array_equal(O, A) else (A, "replaced")


def patient_run(patient, v1, flags, run_dir, variant, out):
    d = np.load(run_dir / f"{patient}.npz")
    meta = json.loads(str(d["meta"]))
    rows, changes, sheet = [], [], []
    g1 = v1[v1.patient == patient]
    info = {}
    for i, rec in enumerate(meta):
        z = rec["slice"]
        gz = g1[g1.slice == z].sort_values("phase")
        O = np.any([cv2.imread(str(DS / f), cv2.IMREAD_GRAYSCALE) > 0 for f in gz.mask_file], axis=0)
        status, reason = slice_status(rec, variant)
        N = slice_masks(rec, d, i, variant)[0] if status == "lesion_mask" else None
        if status == "lesion_mask" and not N.any():
            status, reason, N = "uncertain_empty", "empty_output", None
        fl = flags.get((patient, z), [])
        info[z] = {"rec": rec, "gz": gz, "O": O, "N": N, "status": status, "reason": reason, "fl": fl,
                   "high": [f for f in fl if f in SLICE_FLAGS + IMAGE_FLAGS], "rank": rec.get("chain_rank"),
                   "agr": rec.get("agreement", 0.0)}
    width = next(iter(info.values()))["O"].shape[1]
    accepted, rejected = accept_tracks(info, width)
    support = {z: [m for m in accepted.get(z, [])] + ([x["O"]] if x["O"].any() and not x["high"] else []) for z, x in info.items()}
    for z, x in info.items():
        rec, gz, O, N, status, reason, fl, high = (x[k] for k in ("rec", "gz", "O", "N", "status", "reason", "fl", "high"))
        final, ch = decide(x, accepted.get(z), support.get(z - 1, []) + support.get(z + 1, []))
        if final.any():
            st, er = "lesion_mask", ""
            source = {"kept": "v1", "added": "track", "added_region": "v1+track", "replaced": "track"}[ch]
        else:
            st = "uncertain_empty"
            er = ("removed_unsupported" if ch == "removed" else "track_inconsistent" if z in rejected
                  else (reason or "v1_empty"))
            source = ""
        on_track = z in accepted or (N is not None and z not in rejected and x["O"].any() and (x["O"] & N).any())
        review = []
        if ch == "added_region":
            review.append("second_region_beside_track")
        if z in rejected:
            review.append("track_continuation_rejected")
        if reason == "low_agreement" and not final.any():
            review.append("on_track_low_agreement_possible_miss")
        if ch == "kept" and not on_track:
            review.append("v1_mask_not_on_a_track")
        if ch in ("added", "replaced"):
            review.append(f"{ch}_by_track")
        high_r = {"second_region_beside_track", "track_continuation_rejected", "on_track_low_agreement_possible_miss"}
        priority = "high" if high_r & set(review) else "medium" if review else "low"
        last = gz.iloc[-1]
        new_files = []
        for _, r in gz.iterrows():
            stem = Path(r.image_file).stem
            mf = out / "masks" / patient / f"{stem}.png"
            mf.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mf), final.astype(np.uint8) * 255)
            new_files.append(mf)
            if final.any():
                of = out / "overlays" / patient / f"{stem}_overlay.png"
                of.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(of), overlay(cv2.imread(str(DS / r.image_file), cv2.IMREAD_GRAYSCALE), final))
            rows.append({"image_file": f"../annotated_dataset/{r.image_file}", "mask_file": f"masks/{patient}/{stem}.png",
                         "patient": patient, "slice": z, "phase": r.phase, "mask_area_px": int(final.sum()),
                         "mask_positive": bool(final.any()), "status": st, "empty_reason": er, "change": ch,
                         "source": source, "review": ";".join(review), "review_priority": priority,
                         "v1_flags": ";".join(fl), "chain_rank": rec.get("chain_rank"),
                         "track_agreement": rec.get("agreement"), "provisional": True, "expert_validated": False,
                         "sha256_mask": sha(mf)})
        changes.append({"patient": patient, "slice": z, "change": ch, "status": st, "empty_reason": er,
                        "review": ";".join(review), "review_priority": priority,
                        "v1_area": int(O.sum()), "track_area": int(N.sum()) if N is not None else 0,
                        "provisional_area": int(final.sum()), "v1_flags": ";".join(fl), "high_flags": ";".join(high),
                        "track_status": status, "track_reason": reason, "track_rejected": z in rejected,
                        "chain_rank": rec.get("chain_rank"),
                        "track_agreement": rec.get("agreement"), "phases": len(gz),
                        "v1_mask_sha256_last_phase": sha(DS / last.mask_file), "provisional_mask_sha256_last_phase": sha(new_files[-1])})
        sheet.append((z, gz, O, final, ch, st, er + (" | " + priority.upper() if priority != "low" else "")))
    return rows, changes, sheet


def write_sheets(patient, sheet, out, phases):
    (out / "overlays" / "_summary").mkdir(parents=True, exist_ok=True)
    (out / "qc" / "before_after").mkdir(parents=True, exist_ok=True)
    for page, k in enumerate(range(0, len(sheet), 10), 1):
        tiles = []
        for z, gz, O, final, ch, st, er in sheet[k:k + 10]:
            gzp = gz.set_index("phase")
            note = ch.upper() + " " + (st if st == "lesion_mask" else er)
            for ph in phases:
                if ph not in gzp.index:
                    tiles.append(tile(np.zeros((180, 180), np.uint8), [], f"s{z} {ph} missing"))
                    continue
                gray = cv2.imread(str(DS / gzp.loc[ph].image_file), cv2.IMREAD_GRAYSCALE)
                tiles.append(tile(gray, [(final, GREEN)], f"s{z} {ph}", note if ph == phases[0] else ""))
        cv2.imwrite(str(out / "overlays" / "_summary" / f"{patient}_p{page}.png"), grid(tiles, len(phases)))
    tiles = []
    for z, gz, O, final, ch, st, er in sheet:
        gray = cv2.imread(str(DS / gz.iloc[-1].image_file), cv2.IMREAD_GRAYSCALE)
        tiles.append(tile(gray, [(O, RED), (final, GREEN)], f"s{z} {ch}", "" if ch in ("kept", "empty") else "CHANGED"))
    cv2.imwrite(str(out / "qc" / "before_after" / f"{patient}.png"), grid(tiles, 8))


def write_readme(out, ann, ch, cfg):
    per = ch.groupby("patient").change.value_counts().unstack(fill_value=0)
    pos = ann.groupby("patient").mask_positive.sum()
    v1pos = ch.assign(p=ch.v1_area > 0).groupby("patient").p.sum()
    newpos = ch.assign(p=ch.provisional_area > 0).groupby("patient").p.sum()
    t = "| patient | slices | v1 positive slices | provisional positive slices | images with a mask | " + " | ".join(per.columns) + " |\n"
    t += "|---|---|---|---|---|" + "---|" * len(per.columns) + "\n"
    for p in per.index:
        t += f"| {p} | {per.loc[p].sum()} | {v1pos[p]} | {newpos[p]} | {pos[p]} | " + " | ".join(str(per.loc[p, c]) for c in per.columns) + " |\n"
    t += f"| all | {len(ch)} | {v1pos.sum()} | {newpos.sum()} | {pos.sum()} | " + " | ".join(str(per[c].sum()) for c in per.columns) + " |\n"
    (out / "README.md").write_text(f"""# PROVISIONAL ACR5 lesion annotations

**PROVISIONAL, NOT INDEPENDENTLY VALIDATED.** These are automatic MedSAM pseudo-labels, generated
2026-12-29 at the user's request before the MAMA-MIA whole-volume and held-out validation of the
tracking step finished. No expert has checked them (`expert_validated` = False). Do not use them as
ground truth.

**Confidential medical data.** Do not publish, redistribute or commit these files.

## What changed against the current dataset (`../annotated_dataset`, unchanged)

The current (v1) masks are kept where they are satisfactory. Lesions are added on slices that v1
left empty only where a lesion track supports them. The track runs through the neighbouring slices,
with candidates persistent across the DCE phases and MedSAM–CV agreement >= {cfg['variant']['min_agreement']}.
v1 masks with an audit problem flag ({', '.join(cfg['merge']['high_flags'])}) are replaced by the
tracked mask, or removed if no track supports them. A tracked mask is used only while it stays
consistent with the previous slice of its track: the masks overlap, the centroid shift is <= 0.15 x
the image width, and the area ratio is <= 4 (the audit's definitions). A track stops at the first
break; the slices beyond it are left empty (`track_inconsistent`, review). The same mask is used for
every phase, as in v1.

{t}
Changes:
- `kept`: the v1 mask is unchanged;
- `added`: a tracked lesion on a slice v1 left empty;
- `added_region`: a second, tracked region next to an unflagged v1 mask (review);
- `replaced`: a flagged v1 mask replaced by the tracked mask;
- `removed`: a flagged v1 mask with no track support;
- `empty`: empty in both.

An empty mask means that no lesion was found, never a confirmed absence (`uncertain_empty`, with
the reason in `empty_reason`).

## Review flags (`review`, `review_priority` in annotations.csv and changes.csv)

- **high**:
  - `second_region_beside_track`: a v1 region kept beside the tracked lesion. It can be a second
    lesion, or a persistent non-lesion structure such as skin or the nipple.
  - `track_continuation_rejected`: the track continued with a jump or an area jump, so the slice was
    left empty.
  - `on_track_low_agreement_possible_miss`: the track passes the slice, but MedSAM and CV disagree
    (agreement < 0.5). It may be a missed lesion slice.
- **medium**:
  - `v1_mask_not_on_a_track`: a v1 mask kept because it was not flagged, but no lesion track
    supports it.
  - `added_by_track` / `replaced_by_track`: new masks.
- **low**: v1 masks confirmed by the track, and empty slices off any track.

On the summary sheets, the first tile of a slice shows its change, its status or empty reason, and
any MEDIUM or HIGH priority.

## Evidence and its limits

The tracking setting (`{cfg['method_label']}`) was chosen on MAMA-MIA dev cases only, from
the sampled-slice results of 38 of 54 dev cases, against expert masks. These are dev results: they
were used for the choice, so they overestimate. The merge rule with v1 has not been evaluated on
MAMA-MIA at all.
- v1: Dice 0.148, recall 0.32, lesion touched 82 %, lesion-free slices marked 46 %, lesion slices
  marked only elsewhere 22 %.
- tracking: Dice 0.272, recall 0.44, lesion touched 76 %, lesion-free slices marked 23 %, wrong place
  10 %.

These numbers do not transfer to ACR5 as such; ACR5 has no expert masks.

## Content

- `masks/<patient>/<stem>.png`: binary 0/255.
- `overlays/<patient>/*_overlay.png`: images with a provisional mask.
- `overlays/_summary/<patient>_p<k>.png`: every slice x every phase, with the change and the status.
- `qc/before_after/<patient>.png`: v1 in red, provisional in green.
- `changes.csv`: one row per slice, with the decision, its reason and the mask hashes. To undo a
  change, take the v1 mask of the same name from `../annotated_dataset/masks`.
- `annotations.csv`: one row per image. `image_file` points into `../annotated_dataset/images`.
""")


DS = ROOT.parent / "annotated_dataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--run", type=Path, default=ROOT / "outputs" / "acr5_provisional")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "annotated_dataset_provisional")
    args = ap.parse_args()
    args.run = inside_annotation(args.run)
    args.out = inside_annotation(args.out)
    cfg = json.loads((ROOT / "configs" / "provisional.json").read_text())
    variant = cfg["variant"]
    v1 = pd.read_csv(DS / "annotations.csv")
    sa = pd.read_csv(ROOT / "results" / "audit" / "before" / "slice_audit.csv")
    ia = pd.read_csv(ROOT / "results" / "audit" / "before" / "image_audit.csv")
    flags = {}
    for _, r in sa.iterrows():
        flags[(r.patient, int(r.slice))] = [f for f in SLICE_FLAGS + ["gap", "suspicious_empty"] if str(r[f]) == "True"]
    for (p, z), g in ia.groupby(["patient", "slice"]):
        flags.setdefault((p, int(z)), []).extend(f for f in IMAGE_FLAGS if (g[f] == True).any())  # noqa: E712
    phases = sorted(v1.phase.unique())
    patients = args.patients or sorted(f.stem for f in args.run.glob("ACR5_*.npz"))
    args.out.mkdir(parents=True, exist_ok=True)
    prev_a = args.out / "annotations.csv"
    ann = pd.read_csv(prev_a) if prev_a.exists() else pd.DataFrame()
    chg = pd.read_csv(args.out / "changes.csv") if (args.out / "changes.csv").exists() else pd.DataFrame()
    for patient in patients:
        rows, changes, sheet = patient_run(patient, v1, flags, args.run, variant, args.out)
        write_sheets(patient, sheet, args.out, phases)
        if len(ann):
            ann, chg = ann[ann.patient != patient], chg[chg.patient != patient]
        ann = pd.concat([ann, pd.DataFrame(rows)], ignore_index=True)
        chg = pd.concat([chg, pd.DataFrame(changes)], ignore_index=True)
        c = pd.DataFrame(changes).change.value_counts().to_dict()
        print(f"{patient}: {len(changes)} slices, {c}", flush=True)
    ann.sort_values(["patient", "slice", "phase"]).to_csv(prev_a, index=False)
    chg.sort_values(["patient", "slice"]).to_csv(args.out / "changes.csv", index=False)
    write_readme(args.out, ann, chg, cfg)


if __name__ == "__main__":
    main()
