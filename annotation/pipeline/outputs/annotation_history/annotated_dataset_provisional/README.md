# PROVISIONAL ACR5 lesion annotations

**PROVISIONAL, NOT INDEPENDENTLY VALIDATED.** These are automatic MedSAM pseudo-labels, generated
2026-12-29 at the user's request before the MAMA-MIA whole-volume and held-out validation of the
tracking step finished. No expert has checked them (`expert_validated` = False). Do not use them as
ground truth.

**Confidential medical data.** Do not publish, redistribute or commit these files.

## What changed against the current dataset (`../annotated_dataset`, unchanged)

The current (v1) masks are kept where they are satisfactory. Lesions are added on slices that v1
left empty only where a lesion track supports them. The track runs through the neighbouring slices,
with candidates persistent across the DCE phases and MedSAM–CV agreement >= 0.5.
v1 masks with an audit problem flag (isolated, jump, area_jump, fragmented, skin_edge, low_contrast) are replaced by the
tracked mask, or removed if no track supports them. A tracked mask is used only while it stays
consistent with the previous slice of its track: the masks overlap, the centroid shift is <= 0.15 x
the image width, and the area ratio is <= 4 (the audit's definitions). A track stops at the first
break; the slices beyond it are left empty (`track_inconsistent`, review). The same mask is used for
every phase, as in v1.

| patient | slices | v1 positive slices | provisional positive slices | images with a mask | added | added_region | empty | kept | removed | replaced |
|---|---|---|---|---|---|---|---|---|---|---|
| ACR5_1 | 13 | 8 | 6 | 48 | 0 | 0 | 5 | 6 | 2 | 0 |
| ACR5_19 | 30 | 17 | 20 | 160 | 6 | 0 | 7 | 12 | 3 | 2 |
| ACR5_23 | 47 | 19 | 24 | 192 | 9 | 0 | 19 | 15 | 4 | 0 |
| ACR5_24 | 33 | 18 | 15 | 120 | 1 | 0 | 14 | 14 | 4 | 0 |
| ACR5_25 | 20 | 10 | 10 | 80 | 1 | 0 | 9 | 9 | 1 | 0 |
| ACR5_3 | 23 | 17 | 18 | 143 | 2 | 3 | 4 | 11 | 1 | 2 |
| ACR5_4 | 36 | 9 | 12 | 96 | 5 | 0 | 22 | 7 | 2 | 0 |
| ACR5_5 | 15 | 14 | 14 | 112 | 0 | 0 | 1 | 13 | 0 | 1 |
| ACR5_9 | 39 | 7 | 5 | 40 | 1 | 1 | 31 | 2 | 3 | 1 |
| all | 256 | 119 | 124 | 991 | 25 | 4 | 112 | 89 | 20 | 6 |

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

The tracking setting (`provisional_v1_merge_track_last_k3_chain-score_enh_o0.4_s0.5_hybrid_t0.5`) was chosen on MAMA-MIA dev cases only, from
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
