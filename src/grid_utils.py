"""Grid coordinate and image crop helpers."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image

from .config import GRID_COLS, GRID_ROWS, IMG_HEIGHT, IMG_WIDTH


def get_cell_box(
    row: int,
    col: int,
    width: int = IMG_WIDTH,
    height: int = IMG_HEIGHT,
    grid_rows: int = GRID_ROWS,
    grid_cols: int = GRID_COLS,
) -> Tuple[int, int, int, int]:
    """Return the pixel box ``(x1, y1, x2, y2)`` for one 0-based grid cell."""
    if not (0 <= row < grid_rows):
        raise ValueError(f"row out of range: row={row}, expected 0-{grid_rows - 1}")
    if not (0 <= col < grid_cols):
        raise ValueError(f"col out of range: col={col}, expected 0-{grid_cols - 1}")
    if width <= 0 or height <= 0:
        raise ValueError(f"image width/height must be positive, got width={width}, height={height}")
    if grid_rows <= 0 or grid_cols <= 0:
        raise ValueError(
            f"grid_rows/grid_cols must be positive, got grid_rows={grid_rows}, grid_cols={grid_cols}"
        )

    x1 = round(col * width / grid_cols)
    y1 = round(row * height / grid_rows)
    x2 = round((col + 1) * width / grid_cols)
    y2 = round((row + 1) * height / grid_rows)
    return x1, y1, x2, y2


def _image_size(image: Image.Image | np.ndarray) -> Tuple[int, int]:
    if isinstance(image, Image.Image):
        return image.size
    if isinstance(image, np.ndarray):
        if image.ndim < 2:
            raise ValueError(f"Expected image array with at least 2 dimensions, got shape={image.shape}")
        height, width = image.shape[:2]
        return int(width), int(height)
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def crop_cell(
    image: Image.Image | np.ndarray,
    row: int,
    col: int,
    expand: float = 0.0,
) -> Image.Image | np.ndarray:
    """Crop one grid cell from a PIL image or numpy array.

    ``expand=0.2`` expands the crop by 20% of the cell width/height on each
    side, clipped to the image bounds.
    """
    if expand < 0:
        raise ValueError(f"expand must be non-negative, got {expand}")

    width, height = _image_size(image)
    x1, y1, x2, y2 = get_cell_box(row=row, col=col, width=width, height=height)

    if expand:
        cell_width = x2 - x1
        cell_height = y2 - y1
        dx = round(cell_width * expand)
        dy = round(cell_height * expand)
        x1 = max(0, x1 - dx)
        y1 = max(0, y1 - dy)
        x2 = min(width, x2 + dx)
        y2 = min(height, y2 + dy)

    if isinstance(image, Image.Image):
        return image.crop((x1, y1, x2, y2))
    return image[y1:y2, x1:x2].copy()
