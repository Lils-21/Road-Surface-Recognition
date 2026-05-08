"""Evaluate a trained checkpoint on the validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import CLASS_NAMES, NUM_CLASSES
from .dataset import GridPatchDataset
from .predict import load_model_from_checkpoint
from .train import make_eval_transform, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best_model.pth on the validation image list.")
    parser.add_argument("--images", required=True, help="Path to train/images")
    parser.add_argument("--labels", required=True, help="Path to train/labels")
    parser.add_argument("--val-list", required=True, help="Path to outputs/splits/val_images.txt")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pth")
    parser.add_argument("--out-dir", default="outputs/exp_resnet18", help="Directory for evaluation outputs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--patch-size", type=int, default=160, help="Patch resize size")
    parser.add_argument("--expand", type=float, default=0.15, help="Grid crop expansion ratio")
    parser.add_argument("--model-name", default="resnet18", help="Fallback model name if checkpoint has no metadata")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, labels, _ in tqdm(loader, desc="evaluate"):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        preds = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size
        all_labels.append(labels.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    return {
        "val_loss": running_loss / max(total, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion_matrix": matrix,
    }


def metrics_to_jsonable(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "val_loss": float(metrics["val_loss"]),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "per_class": {
            CLASS_NAMES[class_id]: {
                "class_id": class_id,
                "precision": float(metrics["precision"][class_id]),
                "recall": float(metrics["recall"][class_id]),
                "f1": float(metrics["f1"][class_id]),
                "support": int(metrics["support"][class_id]),
            }
            for class_id in range(NUM_CLASSES)
        },
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    print(
        f"val_loss={metrics['val_loss']:.6f} "
        f"accuracy={metrics['accuracy']:.6f} "
        f"macro_f1={metrics['macro_f1']:.6f}"
    )
    print("Per-class metrics:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_id} {class_name}: "
            f"precision={metrics['precision'][class_id]:.6f} "
            f"recall={metrics['recall'][class_id]:.6f} "
            f"f1={metrics['f1'][class_id]:.6f} "
            f"support={int(metrics['support'][class_id])}"
        )


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = GridPatchDataset(
        images_dir=args.images,
        labels_dir=args.labels,
        mode="train",
        image_list_file=args.val_list,
        transform=make_eval_transform(args.patch_size),
        patch_size=args.patch_size,
        expand=args.expand,
    )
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
    criterion = nn.CrossEntropyLoss()

    metrics = evaluate(model, loader, criterion, device)
    print_metrics(metrics)

    metrics_path = out_dir / "val_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_to_jsonable(metrics), f, indent=2)

    labels = [f"true_{class_id}_{CLASS_NAMES[class_id]}" for class_id in range(NUM_CLASSES)]
    columns = [f"pred_{class_id}_{CLASS_NAMES[class_id]}" for class_id in range(NUM_CLASSES)]
    matrix_df = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=columns)
    matrix_path = out_dir / "val_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved confusion matrix: {matrix_path}")


if __name__ == "__main__":
    main()
