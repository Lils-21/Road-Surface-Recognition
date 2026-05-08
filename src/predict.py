"""Predict Phase A test images and create a submission CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from .check_submission_template import expected_grid_columns
from .config import CLASS_NAMES, NUM_CLASSES
from .dataset import GridPatchDataset
from .model import build_model
from .train import select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase A submission from a trained checkpoint.")
    parser.add_argument("--images", required=True, help="Path to test_phase1/images")
    parser.add_argument("--template", required=True, help="Path to phase_a_submission_template.csv")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    parser.add_argument("--out", default="outputs/submission_phase_a.csv", help="Output submission CSV path")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--patch-size", type=int, default=160, help="Patch resize size")
    parser.add_argument("--expand", type=float, default=0.15, help="Grid crop expansion ratio")
    parser.add_argument("--model-name", default="resnet18", help="Fallback model name if checkpoint has no metadata")
    return parser.parse_args()


def make_predict_transform(patch_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_template(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Submission template not found: {path}")
    template = pd.read_csv(path, dtype={"image_name": str})
    if template.columns[0] != "image_name":
        raise ValueError(f"Template first column must be 'image_name', got {template.columns[0]!r}")
    expected_columns = expected_grid_columns()
    if template.columns[1:].tolist() != expected_columns:
        raise ValueError("Template grid columns do not match row_1_col_1 ... row_20_col_35 order")
    if template["image_name"].isna().any():
        raise ValueError("Template image_name contains NaN")
    if template["image_name"].duplicated().any():
        duplicated = template.loc[template["image_name"].duplicated(), "image_name"].head(5).tolist()
        raise ValueError(f"Template image_name contains duplicates, examples: {duplicated}")
    return template


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device, fallback_model_name: str) -> torch.nn.Module:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    checkpoint: Any = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        model_name = checkpoint.get("model_name", fallback_model_name)
    else:
        state_dict = checkpoint
        model_name = fallback_model_name

    model = build_model(num_classes=NUM_CLASSES, pretrained=False, model_name=model_name)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _meta_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if torch.is_tensor(value):
        return value.cpu().tolist()
    return list(value)


@torch.no_grad()
def predict_values(
    model: torch.nn.Module,
    loader: DataLoader,
    image_to_idx: dict[str, int],
    column_to_idx: dict[str, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.full((len(image_to_idx), len(column_to_idx)), fill_value=-1, dtype=np.int64)
    filled = np.zeros_like(values, dtype=bool)

    for images, metas in tqdm(loader, desc="predict"):
        images = images.to(device)
        logits = model(images)
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy().astype(np.int64)

        image_names = _meta_list(metas["image_name"])
        column_names = _meta_list(metas["column_name"])
        for image_name, column_name, pred in zip(image_names, column_names, preds):
            row_idx = image_to_idx[str(image_name)]
            col_idx = column_to_idx[str(column_name)]
            values[row_idx, col_idx] = int(pred)
            filled[row_idx, col_idx] = True

    return values, filled


def validate_submission(template: pd.DataFrame, submission: pd.DataFrame, filled: np.ndarray) -> None:
    if submission.shape != template.shape:
        raise ValueError(f"Submission shape mismatch: got {submission.shape}, expected {template.shape}")
    if submission.columns.tolist() != template.columns.tolist():
        raise ValueError("Submission columns do not exactly match template columns")
    if not submission["image_name"].equals(template["image_name"]):
        raise ValueError("Submission image_name column does not exactly match template order")
    if submission.isna().any().any():
        raise ValueError("Submission contains NaN")
    if not filled.all():
        missing_per_image = (~filled).sum(axis=1)
        bad_indices = np.where(missing_per_image > 0)[0][:5]
        examples = [
            f"{submission.loc[int(idx), 'image_name']}: missing {int(missing_per_image[int(idx)])}"
            for idx in bad_indices
        ]
        raise ValueError(f"Some images do not have 700 predictions. Examples: {examples}")

    prediction_values = submission.iloc[:, 1:].to_numpy()
    valid_mask = np.isin(prediction_values, np.arange(NUM_CLASSES))
    if not valid_mask.all():
        raise ValueError("Submission contains labels outside {0, 1, 2, 3}")


def print_distribution(values: np.ndarray) -> None:
    counts = np.bincount(values.reshape(-1), minlength=NUM_CLASSES)
    total = int(counts.sum())
    print("Prediction class distribution:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {int(counts[class_id])}")
    if total > 0 and counts[0] / total >= 0.98:
        print("WARNING: More than 98% predictions are class 0. Macro-F1 may be very poor.")


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")

    template = load_template(Path(args.template))
    grid_columns = expected_grid_columns()
    image_names = template["image_name"].astype(str).tolist()

    dataset = GridPatchDataset(
        images_dir=args.images,
        labels_dir=None,
        mode="test",
        image_names=image_names,
        transform=make_predict_transform(args.patch_size),
        patch_size=args.patch_size,
        expand=args.expand,
    )
    # 预测时也用 DataLoader 批量读取 700 个网格 patch，但 test 模式没有真实标签。
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    device = select_device()
    print(f"Device: {device}")
    model = load_model_from_checkpoint(Path(args.checkpoint), device, args.model_name)

    image_to_idx = {image_name: idx for idx, image_name in enumerate(image_names)}
    column_to_idx = {column_name: idx for idx, column_name in enumerate(grid_columns)}
    # values 的形状是 [测试图片数, 700 个网格列]，会按提交模板顺序填入预测类别。
    values, filled = predict_values(model, loader, image_to_idx, column_to_idx, device)

    submission = pd.DataFrame(values, columns=grid_columns)
    submission.insert(0, "image_name", template["image_name"])
    validate_submission(template, submission, filled)
    print_distribution(values)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    print(f"Saved submission: {out_path}")


if __name__ == "__main__":
    main()
