"""The study's saved matrices, handed out only when their checksums match."""

import hashlib
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

CHECKSUMS = "SHA256SUMS"


class StudyDataError(ValueError):
    """Study files that are missing, changed, or end on another day."""


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified(folder: Path, names: Sequence[str]) -> list[Path]:
    """The named files of the round2 folder, each checked against the list beside that folder."""
    folder = folder.resolve()
    try:
        lines = (folder.parent / CHECKSUMS).read_text().splitlines()
        parts = [line.partition("  ") for line in lines]
        listed = {name: digest for digest, _, name in parts}
        paths = [folder / name for name in names]
        changed = [
            name
            for name, path in zip(names, paths, strict=True)
            if _digest(path) != listed.get(f"{folder.name}/{name}")
        ]
    except FileNotFoundError as error:
        raise StudyDataError(f"{error.filename} is missing") from error
    if changed:
        raise StudyDataError(f"{', '.join(changed)} do not match {CHECKSUMS}")
    return paths


def ending(days: pd.DatetimeIndex, end: date) -> pd.DatetimeIndex:
    """The matrices' days, refused unless the last one is end."""
    if days[-1].date() != end:
        raise StudyDataError(f"the matrices end on {days[-1].date()}, not on {end}")
    return days
