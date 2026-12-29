# ACR5 provisional contour review

**Confidential educational material. Keep local.** These are automatic MedSAM proposals. No expert has validated the boundaries. This correction procedure has no held-out accuracy result. Do not report these labels as ground truth or interpret an empty mask as a confirmed negative.

Open [review.html](review.html) in a local browser. Select a patient, slice and phase. Green marks the current contour and amber shows optional review candidates excluded from the main mask. [Patient overviews](qc/overview) show the last available phase. [All-phase sheets](overlays/_summary) identify missing images.

This folder contains the original images, reference volumes, current masks, optional review layers and quality records. All file paths in annotations.csv are relative to this folder. Keep the folder together.

## Start here

| Patient | What to inspect |
|---|---|
| [ACR5_3](qc/overview/ACR5_3.png) | Slices 15–19 have competing regions. The revised track follows the region continuous with slice 14. The previous peripheral target remains available in amber. Check the ends at 2–4 and 20–23. |
| [ACR5_4](qc/overview/ACR5_4.png) | Revised 9–31 after the original detector clipped candidate boxes at row 109. Check the upper rim, inclusion of the darker centre, large area changes, the ends at 9 and 31, and the low-contrast flag on slice 29 W6. |
| [ACR5_24](qc/overview/ACR5_24.png) | No primary changes. Three gaps have editable alternatives. At 9 the prompts disagreed, at 14 the result did not adequately overlap both neighbours, and at 19 the normalized signal was weak. Also inspect isolated slices 13 and 32. |
| [ACR5_23](qc/overview/ACR5_23.png) | Moved isolated slice 10 to the alternative layer. Added 17 and 30. Check 26 for two components and 30–31 for an abrupt increase in area. |
| [ACR5_9](qc/overview/ACR5_9.png) | Two competing regions on 32 and a centroid jump at 33. Retained both since each has adjacent support. Review 28–39. |
| [ACR5_1](qc/overview/ACR5_1.png) | Added 3–4. The change in shape at 11–13 remains unresolved. |
| [ACR5_5](qc/overview/ACR5_5.png) | Added 4. Check the edge flag on slice 1 W1. |
| [ACR5_25](qc/overview/ACR5_25.png) | Unchanged. Check 5 and the extent of the broad region on 6–15. |
| [ACR5_19](qc/overview/ACR5_19.png) | Unchanged. Review the previous removals at 22, 28 and 30. |

## Using 3D Slicer

Open the original image volume and the **new** matching segmentation. For example, pair [ACR5_4 W5 volume](slicer_annotations/ACR5_4/ACR5_4_W5.nrrd) with [ACR5_4 W5 revised segmentation](slicer_annotations/ACR5_4/ACR5_4_W5.seg.nrrd). Optional amber segmentations under [qc/alternatives](qc/alternatives) load separately against the same volume. Use [annotations.csv](annotations.csv) to match the files and zero-based slice indices. Save manual edits separately. These are stacks of exported JPGs with inherited display geometry, without a validated physical scale. Missing phases have blank planes and no labels.

## What changed

Comparison is against the first provisional export. Of 256 positions, 205 primary masks stayed the same, 20 were added, 26 had revised boundaries, two relocated, and three moved entirely to the alternative layer. The 51 changed positions correspond to 407 images across phases. There are 1,127 nonempty PNGs and 914 uncertain empty ones. The same mask is shared across available phases, so apparent temporal agreement does not establish alignment.

| Automatic screening measure | Previous | Revised |
|---|---:|---:|
| Empty positions between overlapping neighbours | 6 | 3 |
| Consecutive masks disjoint or centroid shift over 15% of width | 3 | 1 |
| Consecutive area ratio over 4 | 2 | 1 |
| Isolated positions | 2 | 2 |
| Fragmented images | 40 | 16 |
| Low-contrast images | 2 | 4 |

These are consistency checks. Removing a component or filling a gap can change these counts without increasing accuracy. The numbers are not a substitute for comparing against expert masks. [Review queue](qc/review_queue.csv) includes all newly changed positions, prior high priorities, previous removals, and added risk flags. Its 108 entries represent a broader review policy than the earlier 30 flags. Fourteen of the original 30 positions changed. Sixteen were left unchanged.

## Method and traceability

The correction pass uses the existing CV tracks, the local MedSAM ViT-B checkpoint and the original MRI exports. It retries constrained prompts at repeated detector cutoffs, supported track ends and gaps between overlapping masks. For each box, at least 75% of the available phase predictions must include a pixel. A strict majority of boxes then vote. A candidate must also meet the applicable spatial and signal checks and connect to existing labels. No training was performed.

The default median pairwise prompt Dice threshold is 0.65. Cases with conflicting boxes can receive a second check using a persistent CV core and two local prompts, or two adjacent prompts for clipped boxes. These choices are exploratory and were made while inspecting this dataset. The [decision table](changes.csv) records exceptions in the confirmation column. Prompt Dice and previous-mask overlap measure prediction agreement only. They do not measure accuracy. Suspect peripheral competitors, unsupported fragments and rejected alternatives can be edited separately. A secondary candidate may be genuine.

The [manifest](annotations.csv) links images, masks, hashes, splits, review reasons and volumes. Primary PNG masks use 0 and 255. The [integrity report](validation_report.json) verifies files against the previous export, which supplies the source images. The [extra checks](qc/review_checks.json) cover overlays, alternatives and previous hashes. Compare [before](qc/audit_before/summary.json) and [after](qc/audit_after/summary.json) for the full automatic screen.

## Maintenance

Superseded working exports were removed after verification. The project keeps compact recovery and audit records separately. The audit tables retain measurements and hashes for traceability. The original generation scripts document the method and require historical inputs to reproduce it. The primary masks remain provisional.

From the project_work folder in the project environment, run the following to check the current files and rebuild the viewer.

```text
python -B scripts/validate_dataset.py ../annotated_dataset
python -B scripts/review_index.py ../annotated_dataset
```
