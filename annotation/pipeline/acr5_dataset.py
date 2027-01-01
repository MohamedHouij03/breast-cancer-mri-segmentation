"""PyTorch dataset for the annotated ACR5 deliverable (../annotated_dataset/, next to pipeline/).

    from acr5_dataset import ACR5Segmentation   # from annotation/pipeline
    train = ACR5Segmentation("../annotated_dataset", split="train", size=(320, 224))
    image, mask, info = train[0]   # image: float32 1xHxW in [0, 1]; mask: float32 1xHxW in {0, 1}

The resizing matches the training notebooks: area interpolation for images, nearest neighbour for
masks, so that the masks stay binary.

The masks are automatic MedSAM pseudo-labels that no expert has validated. An empty mask is
"not found", never a confirmed negative (`status` = `uncertain_empty` in annotations.csv).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ACR5Segmentation(Dataset):
    """One item per image (patient, slice, phase).

    split: "train", "val" or "test" of the default split; with fold=k (0, 1 or 2), "train" or "test"
    of the 3-fold patient cross-validation. phases: e.g. ["W3", "W7"] (default: all).
    positive_only: keep only images whose mask has a lesion. size: (height, width), or one number
    for a square; None keeps the native size (use batch_size=1 or your own collate).
    transform: optional callable(image, mask) -> (image, mask) applied to the tensors.
    priorities: keep only rows with these review priorities, e.g. ("low", "medium") to leave out the
    annotations the automatic QC flags as most doubtful (default: all rows).
    """

    def __init__(self, root, split="train", fold=None, phases=None, positive_only=False, size=None, transform=None,
                 priorities=None):
        self.root = Path(root)
        ann = pd.read_csv(self.root / "annotations.csv")
        splits = json.loads((self.root / "splits.json").read_text())
        if fold is None:
            patients = set(splits["default"][split])
        else:
            held_out = set(splits["cv_3fold"][fold]["test"])
            if split not in ("train", "test"):
                raise ValueError("cross-validation splits are 'train' and 'test'")
            patients = held_out if split == "test" else set(ann.patient) - held_out
        keep = ann.patient.isin(patients)
        if phases is not None:
            keep &= ann.phase.isin(phases)
        if positive_only:
            keep &= ann.mask_positive
        if priorities is not None:
            keep &= ann.review_priority.isin(priorities)
        self.items = ann[keep].reset_index(drop=True)
        self.size = (size, size) if isinstance(size, int) else size
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row = self.items.iloc[i]
        img = cv2.imread(str(self.root / row.image_file), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(self.root / row.mask_file), cv2.IMREAD_GRAYSCALE) > 0
        if self.size is not None:
            height, width = self.size
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            msk = cv2.resize(msk.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        image = torch.from_numpy(img.astype(np.float32) / 255.0)[None]
        mask = torch.from_numpy(msk.astype(np.float32))[None]
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        info = {"patient": row.patient, "slice": int(row.slice), "phase": row.phase, "image_file": row.image_file,
                "status": row.get("status", ""), "review_priority": row.get("review_priority", "")}
        return image, mask, info
