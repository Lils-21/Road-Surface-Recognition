"""PyTorch dataset that expands each road image into 700 grid-cell patches."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import GRID_COLS, GRID_ROWS, NUM_CLASSES
from .grid_utils import crop_cell
from .label_parser import parse_label_file

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
Sample = Tuple[Path, Optional[Path], int, int, str]


def default_transform(patch_size: int = 160) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def read_image_list_file(image_list_file: str | Path) -> list[str]:
    path = Path(image_list_file)
    if not path.exists():
        raise FileNotFoundError(f"Image list file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        image_names = [line.strip() for line in f if line.strip()]
    if not image_names:
        raise ValueError(f"Image list file is empty: {path}")
    return image_names


class GridPatchDataset(Dataset):
    """Dataset returning one resized grid-cell patch per sample.

    In ``train`` mode, ``__getitem__`` returns ``(image_tensor, label, meta)``.
    In ``test`` mode, ``__getitem__`` returns ``(image_tensor, meta)``.
    """

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path | None = None,
        transform: Optional[Callable] = None,
        expand: float = 0.15,
        mode: str = "train",
        image_list_file: str | Path | None = None,
        image_names: Sequence[str] | None = None,
        patch_size: int = 160,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir) if labels_dir is not None else None
        self.transform = transform or default_transform(patch_size=patch_size)
        self.expand = expand
        self.mode = mode
        self.patch_size = patch_size

        if self.mode not in {"train", "test"}:
            raise ValueError(f"mode must be 'train' or 'test', got {self.mode!r}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if self.mode == "train":
            if self.labels_dir is None:
                raise ValueError("labels_dir is required when mode='train'")
            if not self.labels_dir.exists():
                raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")
        if self.expand < 0:
            raise ValueError(f"expand must be non-negative, got {self.expand}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {self.patch_size}")
        if image_list_file is not None and image_names is not None:
            raise ValueError("Provide either image_list_file or image_names, not both")

        if image_list_file is not None:
            requested_names = read_image_list_file(image_list_file)
            self.image_paths = self._resolve_image_names(requested_names)
        elif image_names is not None:
            self.image_paths = self._resolve_image_names(image_names)
        else:
            self.image_paths = self._discover_images()

        # 关键点：Dataset 不是直接返回一整张路面图，而是把每张图展开成
        # 20 行 x 35 列 = 700 个网格样本；训练时每个网格样本都有一个类别标签。
        self.samples: List[Sample] = []
        for image_path in self.image_paths:
            label_path = self.labels_dir / f"{image_path.stem}.txt" if self.labels_dir is not None else None
            if self.mode == "train" and label_path is not None and not label_path.exists():
                raise FileNotFoundError(f"Missing label for image {image_path.name}: {label_path}")
            for row in range(GRID_ROWS):
                for col in range(GRID_COLS):
                    column_name = f"row_{row + 1}_col_{col + 1}"
                    self.samples.append((image_path, label_path, row, col, column_name))

        self._label_cache: Dict[Path, torch.Tensor] = {}

    def _discover_images(self) -> list[Path]:
        image_paths = sorted(
            path for path in self.images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No image files found in: {self.images_dir}")
        return image_paths

    def _resolve_image_names(self, image_names: Sequence[str]) -> list[Path]:
        image_paths: list[Path] = []
        for image_name in image_names:
            if not image_name:
                continue
            image_path = self.images_dir / image_name
            if not image_path.exists():
                raise FileNotFoundError(f"Image listed but not found: {image_path}")
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image extension in list: {image_path}")
            image_paths.append(image_path)
        if not image_paths:
            raise ValueError("No valid images were resolved from the provided image list")
        return image_paths

    def __len__(self) -> int:
        return len(self.samples)

    def _get_label_matrix(self, label_path: Path) -> torch.Tensor:
        # 标签文件会被反复访问，缓存成 20x35 矩阵可以避免每取一个 patch 都重新解析 txt。
        if label_path not in self._label_cache:
            self._label_cache[label_path] = torch.from_numpy(parse_label_file(label_path)).long()
        return self._label_cache[label_path]

    def get_sample_labels(self) -> np.ndarray:
        """Return one label per expanded patch sample."""
        if self.mode != "train":
            raise RuntimeError("get_sample_labels is only available when mode='train'")

        labels = np.empty(len(self.samples), dtype=np.int64)
        for index, (_, label_path, row, col, _) in enumerate(self.samples):
            if label_path is None:
                raise RuntimeError("Internal error: train sample has no label_path")
            label_matrix = self._get_label_matrix(label_path)
            labels[index] = int(label_matrix[row, col].item())
        return labels

    def class_counts(self) -> np.ndarray:
        labels = self.get_sample_labels()
        return np.bincount(labels, minlength=NUM_CLASSES).astype(np.int64)

    def __getitem__(self, index: int):
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index out of range: index={index}, length={len(self)}")

        image_path, label_path, row, col, column_name = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            # 根据 row/col 裁出当前网格小图，再交给 transform resize、转 tensor、归一化。
            patch = crop_cell(image, row=row, col=col, expand=self.expand)

        image_tensor = self.transform(patch) if self.transform is not None else patch
        meta = {
            "image_name": image_path.name,
            "row": row,
            "col": col,
            "column_name": column_name,
        }

        if self.mode == "test":
            return image_tensor, meta

        if label_path is None:
            raise RuntimeError("Internal error: train sample has no label_path")
        label_matrix = self._get_label_matrix(label_path)
        label = int(label_matrix[row, col].item())
        return image_tensor, label, meta
