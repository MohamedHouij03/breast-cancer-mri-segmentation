"""Checks folders and files given on the command line.

The scripts only read and write inside the annotation folder: pipeline/ (code, configs, outputs, results)
and the datasets next to it (annotated_dataset/, annotated_dataset_provisional/). A path that leads
elsewhere, for example through ../ or another drive, is refused before anything is read or written.
"""
import os
from pathlib import Path

ANNOTATION_DIR = os.path.realpath(Path(__file__).resolve().parents[2])


def inside_annotation(path) -> Path:
    """The resolved path, or exit with an error if it lies outside the annotation folder."""
    resolved = os.path.realpath(path)
    if resolved != ANNOTATION_DIR and not resolved.startswith(ANNOTATION_DIR + os.sep):
        raise SystemExit(f"{path}: refused, the path must lie inside {ANNOTATION_DIR}")
    return Path(resolved)
