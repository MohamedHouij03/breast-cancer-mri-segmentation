"""Select provisional changes for a separate review copy. No training or test data access."""
import itertools
import numpy as np
import cv2
import review_prompts as rp
from medsam_annotation.candidates import breast_roi
from medsam_annotation.consensus import required_votes


def dice(a, b):
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def coverage(a, b):
    return float((a & b).sum() / max(1, a.sum()))


def relative_signal(images, mask):
    """Same relative intensity descriptor as the tracker. This is a QC proxy."""
    roi = breast_roi(images[-1])
    if not roi.any() or not mask.any() or len(images) < 2:
        return 0.
    signal = images[:, mask].mean(1) / np.maximum(1, np.median(images[:, roi], 1))
    return float(signal[1:].mean() / max(signal[0], .001))


def jumps(m):
    return [z for z in m if z-1 in m and m[z].any() and m[z-1].any()
            and not (m[z] & m[z-1]).any()]


def read_vote(name, z, stack, job):
    f = rp.cache_file(name, z, stack, job)
    if not f.exists():
        raise FileNotFoundError(f"Missing {f.name}. Run review_prompts.py first")
    with np.load(f) as cache:
        if not np.array_equal(cache["boxes"], job[1]):
            raise ValueError("Prompt cache mismatch")
        return cache["votes"] >= required_votes(len(stack))


def retry(name, z, job, masks, stack, tracks):
    mode, boxes = job
    votes = read_vote(name, z, stack, job)
    if mode == "gap":
        extra = rp.verify_gap(masks, {z: stack}, z)
        if extra:
            votes = np.concatenate([votes, read_vote(name, z, stack, extra)])
            boxes = boxes + extra[1]
    # Never select by best-looking phase. Strict majority of prompt masks,
    # each already supported in at least 75% of the actual phases.
    m = votes.sum(0) > len(votes)//2
    agreement = float(np.median([dice(a, b) for a, b in itertools.combinations(votes, 2)]))
    ratio = relative_signal(stack, m)
    record = dict(prompt_mode=mode, prompt_dice=round(agreement, 4),
                  relative_signal=round(ratio, 3), candidate_area=int(m.sum()),
                  boxes=" | ".join(",".join(map(str, b)) for b in boxes))
    if m.any() and agreement < .65 and ratio > 1.1 and mode in ("end", "side_clip", "gap"):
        # A spatial box may cover two structures or miss a small track tip.
        # Check the two intensity-based prompts and a phase-persistent CV core.
        pair = votes[-2:] if mode == "gap" else votes[[0, 2]]
        window = rp.region(m.shape, rp.bounded(m.shape, boxes[0], 6))
        cv = rp.local_signal(stack, window, m, 75)
        local = max(coverage(m, cv), coverage(m, tracks[z]) if z in tracks else 0)
        record.update(local_support=round(local, 4), local_prompt_dice=round(dice(*pair), 4))
        if dice(*pair) >= .80 and local >= .80 and min(coverage(m, p) for p in pair) >= .8:
            record["confirmation"] = "local_cv_and_two_prompts"
    if not m.any() or (agreement < .65 and not record.get("confirmation")):
        return m, record, "prompt_disagreement"
    if mode == "gap":
        a, b = masks[z-1], masks[z+1]
        if min(dice(a, m), dice(b, m)) < .25:
            return m, record, "weak_neighbour_overlap"
        if ratio < 1.05:
            return m, record, "weak_relative_signal"
        if not .25 <= m.sum()/np.sqrt(a.sum()*b.sum()) <= 4:
            return m, record, "area_change"
    if mode == "top_clip":
        if ratio < 1.1:
            return m, record, "weak_relative_signal"
        boundary = round(.34*m.shape[0])+3
        if m[:boundary].sum() < .10*m.sum():
            return m, record, "little_support_above_cutoff"
        anchor = tracks.get(z, masks[z])
        if anchor.any() and coverage(anchor, m) < .45:
            return m, record, "weak_track_overlap"
    if mode == "side_clip" and dice(tracks[z], m) < .45:
        return m, record, "weak_track_overlap"
    if mode in ("side_clip", "end"):
        # Reject box-driven contours with little contrast against nearby tissue.
        rim = cv2.dilate(m.astype("uint8"), np.ones((11, 11), np.uint8)).astype(bool) & ~m
        contrasts = []
        for im in stack:
            valid = rim & (im > 12)
            if valid.any():
                contrasts.append(float(im[m].mean()-im[valid].mean()))
        record["rim_contrast"] = round(float(np.median(contrasts)), 2) if contrasts else 0
        if record["rim_contrast"] < 10:
            return m, record, "low_local_contrast"
    return m, record, ""


def peripheral_rival(part, stack, main):
    """A competing peripheral contour needs multiple independent warning signs."""
    if not main.any() or (part & main).any():
        return False
    c = lambda a: np.array(np.nonzero(a)).mean(1)
    if np.linalg.norm(c(main)-c(part)) < .30*part.shape[1]:
        return False
    air = cv2.GaussianBlur(stack[-1], (0, 0), 1.3) <= 12
    y, x = np.nonzero(part)
    h, w = part.shape
    outer = max(air[np.clip(y+dy, 0, h-1), np.clip(x+dx, 0, w-1)].mean()
                for dx, dy in itertools.product((-12, 0, 12), repeat=2))
    return outer >= .30 and relative_signal(stack, part) < 1


def correct(name, groups, partial=False):
    old, images, tracks, records = rp.patient_data(name, groups)
    jobs = rp.plan(old, images, tracks, records)
    result = dict(old)
    proposals, pending, info = {}, {}, {z: {} for z in old}
    flags = {z: [] for z in old}
    for z, job in jobs.items():
        if partial and not rp.cache_file(name, z, images[z], job).exists():
            continue
        if partial and job[0] == "gap":
            extra = rp.verify_gap(old, images, z)
            if extra and not rp.cache_file(name, z, images[z], extra).exists():
                continue
        m, info[z], why = retry(name, z, job, old, images[z], tracks)
        if info[z].get("confirmation"):
            flags[z].append("check_prompt_disagreement")
        if why and job[0] == "top_clip" and not partial:
            bridge = rp.bridge(name, z, images, jobs)
            if bridge:
                ab = read_vote(name, z, images[z], bridge)
                both = ab[0] & ab[1]
                neighbours = [retry(name, j, jobs[j], old, images[j], tracks)
                              for j in (z-1, z+1)]
                similarity = min(dice(both, a) for a, _, _ in neighbours)
                ratio = relative_signal(images[z], both)
                info[z].update(bridge_dice=round(dice(*ab), 4),
                               bridge_neighbour_dice=round(similarity, 4),
                               bridge_relative_signal=round(ratio, 3),
                               bridge_boxes=str(bridge[1]))
                if (not any(w for _, _, w in neighbours) and dice(*ab) >= .80
                        and similarity >= .70 and ratio > 1 and
                        both[:round(.34*both.shape[0])+3].sum() >= .1*both.sum()):
                    flags[z].append("check_bridge_" + why)
                    m, why = both, ""
                    info[z]["confirmation"] = "both_adjacent_prompts"
        if why:
            flags[z].append(why)
            if m.any():
                pending[z] = m
        else:
            proposals[z] = m

    # Each changed run must connect to an existing mask, never bootstrap from
    # two empty slices. Use spatial neighbours without propagating a new box.
    connected = {z for z, m in proposals.items() if dice(old[z], m) >= .20}
    for z, m in proposals.items():
        if any(j in old and dice(old[j], m) >= .30 for j in (z-1, z+1)):
            connected.add(z)
    changed = True
    while changed:
        added = {z for z in proposals if z not in connected and any(
            j in connected and dice(proposals[z], proposals[j]) >= .40 for j in (z-1, z+1))}
        connected.update(added)
        changed = bool(added)
    for z, m in proposals.items():
        mode = jobs[z][0]
        if z not in connected or (mode != "gap" and not any(
                j in old and dice(m, proposals.get(j, old[j])) >= .30 for j in (z-1, z+1))):
            flags[z].append("no_connected_support")
            pending[z] = m
            continue
        result[z] = m
        for part in rp.components(old[z]):
            if not (part & m).any():
                support = any((part & proposals.get(j, old[j])).any()
                              for j in (z-1, z+1) if j in old)
                if mode == "side_clip" and peripheral_rival(part, images[z], m):
                    pending[z] = pending.get(z, np.zeros_like(m)) | part
                    flags[z].append("separate_peripheral_candidate")
                elif part.sum() < .05*old[z].sum() and not support:
                    pending[z] = pending.get(z, np.zeros_like(m)) | part
                    flags[z].append("separate_detached_fragment")
                else:
                    result[z] = result[z] | part
                    flags[z].append("preserved_disjoint_region")
        flags[z].append("new_prompt_" + mode)
    # At either end of a competing track the proposed target can disappear.
    # Keep a separate review copy only for a continuation of the same rival.
    rivals = [z for z in pending if "separate_peripheral_candidate" in flags[z]]
    if len(rivals) >= 2:
        for z, m in old.items():
            if z in jobs or not m.any() or groups[z][0]["review"] != "v1_mask_not_on_a_track":
                continue
            if any(abs(z-j) <= 4 and dice(m, pending[j]) >= .35 and
                   peripheral_rival(m, images[z], result[j]) for j in rivals):
                flags[z].append("peripheral_continuation_review")
                pending[z] = m
                result[z] = np.zeros_like(m)
    # Isolated retained v1 target, with weak phase signal, immediately beside
    # a disjoint tracked target. Offer it only in the alternative layer.
    for z in jumps(old):
        for j, k in [(z-1, z), (z, z-1)]:
            m = old[j]
            if (j not in jobs and j not in tracks and k in tracks and
                    groups[j][0]["review"] == "v1_mask_not_on_a_track" and
                    not any((m & old[q]).any() for q in (j-1,j+1) if q in old)
                    and relative_signal(images[j], m) < 1
                    and relative_signal(images[k], tracks[k]) > 1.2):
                pending[j] = m
                result[j] = np.zeros_like(m)
                flags[j].append("isolated_competing_target")
    for z in rp.gaps(result):
        flags[z].append("unresolved_gap")
    for z in jumps(result):
        flags[z-1].append("disjoint_next_slice")
        flags[z].append("disjoint_previous_slice")
    for z, m in result.items():
        if not m.any():
            continue
        if all(j not in result or not (result[j] & m).any() for j in (z-1, z+1)):
            flags[z].append("isolated")
        if z in tracks and not (m & tracks[z]).any():
            flags[z].append("off_track")
        if groups[z][0]["review"] == "v1_mask_not_on_a_track" and z not in proposals:
            if relative_signal(images[z], m) < 1:
                flags[z].append("off_track_weak_signal")
    return old, result, images, info, flags, pending
