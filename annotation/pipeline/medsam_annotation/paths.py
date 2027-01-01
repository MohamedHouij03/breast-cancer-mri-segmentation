"""Checks folders, files and file-name parts given on the command line.

The scripts only read and write inside the annotation folder: pipeline/ (code, configs, outputs, results)
and the datasets next to it (annotated_dataset/, annotated_dataset_provisional/). A path that leads
elsewhere, for example through ../ or another drive, is refused before anything is read or written.
"""
import argparse
import os
import re
from pathlib import Path

ANNOTATION_DIR = os.path.realpath(Path(__file__).resolve().parents[2])


def inside_annotation(path) -> Path:
    """The resolved path, or exit with an error if it lies outside the annotation folder."""
    resolved = os.path.realpath(path)
    if resolved != ANNOTATION_DIR and not resolved.startswith(ANNOTATION_DIR + os.sep):
        raise SystemExit(f"{path}: refused, the path must lie inside {ANNOTATION_DIR}")
    return Path(resolved)


def name_part(text: str) -> str:
    """argparse type for text that becomes part of a file name (a run tag): letters, digits, '_' and '-' only."""
    if not re.fullmatch(r"[A-Za-z0-9_-]*", text):
        raise argparse.ArgumentTypeError(f"{text!r}: use only letters, digits, '_' and '-'")
    return text
