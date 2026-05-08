"""Create image-level train/validation splits and report grid label counts."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from .config import CLASS_NAMES, NUM_CLASSES
from .dataset import IMAGE_EXTENSIONS
from .label_parser import parse_label_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split training images into image-level train/val lists.")
    parser.add_argument("--images", required=True, help="Path to train/images")
    parser.add_argument("--labels", required=True, help="Path to train/labels")
    parser.add_argument("--out-dir", default="outputs/splits", help="Directory to write train_images.txt and val_images.txt")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation image ratio")
    parser.add_argument("--seed", type=int, default=20260410, help="Random seed")
    return parser.parse_args()


def find_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    image_paths = sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No image files found in: {images_dir}")
    return image_paths


def validate_labels(image_paths: list[Path], labels_dir: Path) -> None:
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    missing = [str(labels_dir / f"{image_path.stem}.txt") for image_path in image_paths if not (labels_dir / f"{image_path.stem}.txt").exists()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} label files. First missing files:\n{preview}")


def split_images(image_paths: list[Path], val_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"--val-ratio must be in (0, 1), got {val_ratio}")
    paths = image_paths[:]
    random.Random(seed).shuffle(paths)

    val_count = int(round(len(paths) * val_ratio))
    if len(paths) > 1:
        val_count = min(max(val_count, 1), len(paths) - 1)
    train_paths = sorted(paths[val_count:])
    val_paths = sorted(paths[:val_count])
    return train_paths, val_paths


def write_image_list(paths: list[Path], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for path in paths:
            f.write(f"{path.name}\n")


def count_split_labels(paths: list[Path], labels_dir: Path) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for image_path in paths:
        label_matrix = parse_label_file(labels_dir / f"{image_path.stem}.txt")
        counts += np.bincount(label_matrix.reshape(-1), minlength=NUM_CLASSES)
    return counts


def print_counts(name: str, image_count: int, counts: np.ndarray) -> None:
    print(f"{name} images: {image_count}")
    print(f"{name} grid counts:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {int(counts[class_id])}")


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    out_dir = Path(args.out_dir)

    image_paths = find_images(images_dir)
    validate_labels(image_paths, labels_dir)
    train_paths, val_paths = split_images(image_paths, args.val_ratio, args.seed)

    train_list_path = out_dir / "train_images.txt"
    val_list_path = out_dir / "val_images.txt"
    write_image_list(train_paths, train_list_path)
    write_image_list(val_paths, val_list_path)

    train_counts = count_split_labels(train_paths, labels_dir)
    val_counts = count_split_labels(val_paths, labels_dir)

    print(f"Wrote train list: {train_list_path}")
    print(f"Wrote val list: {val_list_path}")
    print_counts("train", len(train_paths), train_counts)
    print_counts("val", len(val_paths), val_counts)


if __name__ == "__main__":
    main()
