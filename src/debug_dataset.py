"""Quick sanity checks for labels, grid crops, and visualization outputs."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import CLASS_NAMES, GRID_COLS, GRID_ROWS
from .grid_utils import crop_cell
from .label_parser import count_labels, parse_label_file
from .visualize_labels import draw_label_visualization

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug one training image, label matrix, and non-normal patches.")
    parser.add_argument("--images", required=True, help="Path to train/images")
    parser.add_argument("--labels", required=True, help="Path to train/labels")
    parser.add_argument("--index", type=int, default=0, help="Image index after sorting image file names.")
    parser.add_argument("--out-dir", default="outputs", help="Output directory for debug artifacts.")
    parser.add_argument("--num-patches", type=int, default=12, help="Number of non-normal patches to save.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patch sampling.")
    parser.add_argument("--expand", type=float, default=0.0, help="Optional crop expansion ratio.")
    return parser.parse_args()


def _find_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    image_paths = sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No image files found in: {images_dir}")
    return image_paths


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    out_dir = Path(args.out_dir)

    if args.num_patches < 0:
        raise ValueError(f"--num-patches must be non-negative, got {args.num_patches}")
    if args.expand < 0:
        raise ValueError(f"--expand must be non-negative, got {args.expand}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    image_paths = _find_images(images_dir)
    if not (0 <= args.index < len(image_paths)):
        raise IndexError(f"--index out of range: got {args.index}, expected 0-{len(image_paths) - 1}")

    image_path = image_paths[args.index]
    label_path = labels_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        raise FileNotFoundError(f"Missing label file for {image_path.name}: {label_path}")

    label_matrix = parse_label_file(label_path)
    counts = count_labels(label_matrix)

    print(f"Image name: {image_path.name}")
    print(f"Label matrix shape: {label_matrix.shape}")
    print("Class counts:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {counts[class_name]}")

    bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    vis = draw_label_visualization(bgr_image, label_matrix)
    vis_path = out_dir / f"{image_path.stem}_labels_vis.jpg"
    ok = cv2.imwrite(str(vis_path), vis)
    if not ok:
        raise ValueError(f"Failed to write visualization: {vis_path}")
    print(f"Saved full-image visualization: {vis_path}")

    abnormal_positions = np.argwhere(label_matrix != 0)
    patch_dir = out_dir / "debug_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)

    if len(abnormal_positions) == 0:
        print("No non-normal patches found; skipped patch export.")
        return

    rng = random.Random(args.seed)
    positions = abnormal_positions.tolist()
    rng.shuffle(positions)
    selected_positions = positions[: args.num_patches]

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        for row, col in selected_positions:
            row = int(row)
            col = int(col)
            class_id = int(label_matrix[row, col])
            patch = crop_cell(image, row=row, col=col, expand=args.expand)
            patch_name = (
                f"{image_path.stem}_row_{row + 1}_col_{col + 1}_"
                f"class_{class_id}_{CLASS_NAMES[class_id]}.jpg"
            )
            patch.save(patch_dir / patch_name)

    print(f"Saved {len(selected_positions)} non-normal patches to: {patch_dir}")


if __name__ == "__main__":
    main()
