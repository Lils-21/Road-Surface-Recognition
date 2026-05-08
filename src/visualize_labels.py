"""Visualize challenge labels over a road image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import CLASS_NAMES, GRID_COLS, GRID_ROWS
from .grid_utils import get_cell_box
from .label_parser import count_labels, parse_label_file

OVERLAY_COLORS_BGR = {
    1: (40, 40, 230),
    2: (30, 180, 30),
    3: (230, 160, 30),
}


def draw_label_visualization(
    image: np.ndarray,
    label_matrix: np.ndarray,
    show_text: bool = False,
    text_mode: str = "class",
    alpha: float = 0.35,
) -> np.ndarray:
    """Draw grid lines and class overlays on a BGR image."""
    if label_matrix.shape != (GRID_ROWS, GRID_COLS):
        raise ValueError(f"Expected label shape {(GRID_ROWS, GRID_COLS)}, got {label_matrix.shape}")

    height, width = image.shape[:2]
    output = image.copy()
    overlay = output.copy()

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            class_id = int(label_matrix[row, col])
            if class_id in OVERLAY_COLORS_BGR:
                x1, y1, x2, y2 = get_cell_box(row, col, width=width, height=height)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), OVERLAY_COLORS_BGR[class_id], thickness=-1)

    output = cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0)

    grid_color = (235, 235, 235)
    for col in range(GRID_COLS + 1):
        x = round(col * width / GRID_COLS)
        cv2.line(output, (x, 0), (x, height), grid_color, 1, lineType=cv2.LINE_AA)
    for row in range(GRID_ROWS + 1):
        y = round(row * height / GRID_ROWS)
        cv2.line(output, (0, y), (width, y), grid_color, 1, lineType=cv2.LINE_AA)

    if show_text:
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                class_id = int(label_matrix[row, col])
                if class_id == 0:
                    continue
                x1, y1, _, _ = get_cell_box(row, col, width=width, height=height)
                text = f"{row + 1}_{col + 1}" if text_mode == "row_col" else str(class_id)
                cv2.putText(
                    output,
                    text,
                    (x1 + 4, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    lineType=cv2.LINE_AA,
                )

    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize grid labels over one road image.")
    parser.add_argument("--image", required=True, help="Path to the input image, e.g. train/images/train_0001.jpg")
    parser.add_argument("--label", required=True, help="Path to the label txt, e.g. train/labels/train_0001.txt")
    parser.add_argument("--out", required=True, help="Path to save visualization image.")
    parser.add_argument("--show-text", action="store_true", help="Draw text on non-normal cells.")
    parser.add_argument(
        "--text-mode",
        choices=["class", "row_col"],
        default="class",
        help="Text to draw when --show-text is enabled.",
    )
    parser.add_argument("--alpha", type=float, default=0.35, help="Overlay alpha for abnormal classes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    label_path = Path(args.label)
    out_path = Path(args.out)

    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0, 1], got {args.alpha}")

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    label_matrix = parse_label_file(label_path)
    vis = draw_label_visualization(
        image=image,
        label_matrix=label_matrix,
        show_text=args.show_text,
        text_mode=args.text_mode,
        alpha=args.alpha,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), vis)
    if not ok:
        raise ValueError(f"Failed to write visualization: {out_path}")

    counts = count_labels(label_matrix)
    print("Class counts:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {counts[class_name]}")
    print(f"Saved visualization: {out_path}")


if __name__ == "__main__":
    main()
