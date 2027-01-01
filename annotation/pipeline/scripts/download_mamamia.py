"""Download the MAMA-MIA cases listed in configs/mamamia_cases.json (DCE phases + expert mask).

The script needs a Synapse personal access token in ~/.synapseConfig. It never prints the token.

    python scripts/download_mamamia.py                      # every listed case
    python scripts/download_mamamia.py --new-untouched 60   # first pick and record new untouched test cases

With --new-untouched N, the script picks N cases that are not yet in the config file:
- N/4 from each collection, chosen with a fixed seed;
- the list is written to the config file as "test_untouched" before anything is downloaded.

No pipeline choice may use those cases. They are scored once, at the end.

Files go to data/mamamia/images/<CASE>_000<k>.nii.gz and data/mamamia/masks/<CASE>.nii.gz.
"""
import argparse
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import synapseclient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medsam_annotation.paths import inside_annotation  # noqa: E402

IMAGE_FOLDER_OF_A_KNOWN_CASE = "syn64881010"   # one MAMA-MIA case folder; its parent is the images root
COLLECTIONS = ("DUKE", "ISPY1", "ISPY2", "NACT")


def children(syn, parent, types):
    return list(syn.getChildren(parent, includeTypes=list(types)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mamamia_cases.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "mamamia")
    ap.add_argument("--new-untouched", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--shard", type=int, default=0, help="download only every --shards-th case, from this offset")
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    args.config = inside_annotation(args.config)
    args.out = inside_annotation(args.out)
    cfg = json.loads(args.config.read_text())

    syn = synapseclient.Synapse(skip_checks=True)
    syn.login(silent=True)
    images_root = syn.get(syn.get(IMAGE_FOLDER_OF_A_KNOWN_CASE, downloadFile=False).parentId, downloadFile=False)
    root = images_root.parentId
    seg = next(c for c in children(syn, root, ("folder",)) if re.fullmatch(r"segmentations?", c["name"], re.I))
    expert = next(c for c in children(syn, seg["id"], ("folder",)) if c["name"].lower() == "expert")
    case_folders = {c["name"]: c["id"] for c in children(syn, images_root.id, ("folder",))}
    masks = {re.sub(r"\.nii(\.gz)?$", "", c["name"]): c["id"] for c in children(syn, expert["id"], ("file",))}
    available = sorted(set(case_folders) & set(masks))
    print(f"{len(available)} MAMA-MIA cases with images and an expert mask")

    listed = {c for k, v in cfg.items() if isinstance(v, list) for c in v}
    if args.new_untouched:
        if cfg.get("test_untouched"):
            raise SystemExit("test_untouched already exists: it must not be redrawn")
        rng = random.Random(args.seed)
        picked = []
        for col in COLLECTIONS:
            pool = sorted(c for c in available if c.upper().startswith(col) and c not in listed)
            rng.shuffle(pool)
            picked += sorted(pool[: args.new_untouched // len(COLLECTIONS)])
        cfg["test_untouched"] = picked
        cfg["test_untouched_note"] = (f"Drawn {time.strftime('%Y-%m-%d %H:%M')} (seed {args.seed}), "
                                      "never seen by any pipeline or analysis before; scored once, at the end of the "
                                      "2026-12-29 audit round.")
        args.config.write_text(json.dumps(cfg, indent=1))
        print(f"recorded {len(picked)} untouched test cases in {args.config.name}")
        listed |= set(picked)

    img_dir, msk_dir = args.out / "images", args.out / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)
    order = [c for k in ("dev", "test", "test_untouched") for c in cfg.get(k, [])]
    todo = [c for c in dict.fromkeys(order) if not (msk_dir / f"{c}.nii.gz").exists()][args.shard::args.shards]
    print(f"{len(listed)} listed cases, {len(todo)} to download")
    for i, cid in enumerate(todo, 1):
        t0 = time.time()
        for f in children(syn, case_folders[cid], ("file",)):
            if re.search(r"_\d{4}\.nii(\.gz)?$", f["name"]) and not (img_dir / f["name"]).exists():
                syn.get(f["id"], downloadLocation=str(img_dir), ifcollision="overwrite.local")
        ent = syn.get(masks[cid], downloadLocation=str(msk_dir), ifcollision="overwrite.local")
        if Path(ent.path).name != f"{cid}.nii.gz":
            shutil.move(ent.path, msk_dir / f"{cid}.nii.gz")
        print(f"[{i}/{len(todo)}] {cid} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
