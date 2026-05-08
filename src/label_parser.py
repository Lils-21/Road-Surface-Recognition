"""Parser for challenge grid label text files."""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np

from .config import CLASS_NAMES, GRID_COLS, GRID_ROWS, NUM_CLASSES

LOGGER = logging.getLogger(__name__)

POSITION_CLASS_IDS = {
    "Bad_CrackBlockPos": 1,
    "Bad_RepairBlockPos": 2,
    "MarklineBlockPos": 3,
}

CLASS_PRIORITY = {
    0: 0,
    2: 1,
    1: 2,
    3: 3,
}


def count_labels(label_matrix: np.ndarray) -> Dict[str, int]:
    """Return class counts keyed by class name."""
    counts = Counter(label_matrix.reshape(-1).tolist())
    return {CLASS_NAMES[class_id]: int(counts.get(class_id, 0)) for class_id in range(NUM_CLASSES)}


def parse_label_file(label_path: str | Path) -> np.ndarray:
    """Parse one challenge label file into a ``(20, 35)`` integer matrix.

    The text file stores cell positions as 1-based ``x,y`` pairs, where
    ``x`` is the column and ``y`` is the row. Internally labels are stored as
    ``label_matrix[row, col]`` with 0-based coordinates.
    """
    label_path = Path(label_path)
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    label_matrix = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int64)

    with label_path.open("r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or ":" not in line:
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            if key.endswith("Count"):
                continue
            if key not in POSITION_CLASS_IDS:
                continue

            if not value or value.lower() == "x,y":
                LOGGER.warning(
                    "Skip placeholder position in %s:%d: %s",
                    label_path,
                    line_number,
                    line,
                )
                continue

            parts = [part.strip() for part in value.split(",")]
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid position format in {label_path}:{line_number}: "
                    f"expected 'x,y', got {value!r}"
                )

            try:
                x = int(parts[0])
                y = int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid non-integer position in {label_path}:{line_number}: {value!r}"
                ) from exc

            if not (1 <= x <= GRID_COLS):
                raise ValueError(
                    f"Column out of range in {label_path}:{line_number}: "
                    f"x={x}, expected 1-{GRID_COLS}"
                )
            if not (1 <= y <= GRID_ROWS):
                raise ValueError(
                    f"Row out of range in {label_path}:{line_number}: "
                    f"y={y}, expected 1-{GRID_ROWS}"
                )

            row = y - 1
            col = x - 1
            new_class_id = POSITION_CLASS_IDS[key]
            old_class_id = int(label_matrix[row, col])

            if old_class_id != 0 and old_class_id != new_class_id:
                LOGGER.warning(
                    "Label conflict in %s:%d at row=%d col=%d: %s(%d) vs %s(%d); "
                    "using priority markline > crack > repair",
                    label_path,
                    line_number,
                    row,
                    col,
                    CLASS_NAMES[old_class_id],
                    old_class_id,
                    CLASS_NAMES[new_class_id],
                    new_class_id,
                )

            if CLASS_PRIORITY[new_class_id] >= CLASS_PRIORITY[old_class_id]:
                label_matrix[row, col] = new_class_id

    LOGGER.info("Parsed %s label counts: %s", label_path, count_labels(label_matrix))
    return label_matrix
