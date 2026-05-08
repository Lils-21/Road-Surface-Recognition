"""Train a ResNet18 baseline for grid patch classification."""

from __future__ import annotations

import argparse
import json
import random
from itertools import islice
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from .config import CLASS_NAMES, NUM_CLASSES
from .dataset import GridPatchDataset
from .losses import FocalLoss
from .model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet18 grid patch classifier.")
    parser.add_argument("--images", required=True, help="Path to train/images")
    parser.add_argument("--labels", required=True, help="Path to train/labels")
    parser.add_argument("--train-list", required=True, help="Path to outputs/splits/train_images.txt")
    parser.add_argument("--val-list", required=True, help="Path to outputs/splits/val_images.txt")
    parser.add_argument("--out-dir", default="outputs/exp_resnet18", help="Experiment output directory")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers")
    parser.add_argument("--patch-size", type=int, default=160, help="Patch resize size")
    parser.add_argument("--expand", type=float, default=0.15, help="Grid crop expansion ratio")
    parser.add_argument("--model-name", default="resnet18", help="Model name, currently only resnet18")
    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Training device. auto prefers cuda, then mps, then cpu.",
    )
    parser.add_argument("--seed", type=int, default=20260410, help="Random seed")
    parser.add_argument(
        "--weight-mode",
        choices=["none", "balanced", "sqrt", "log"],
        default="balanced",
        help="Class weight strategy for the loss",
    )
    parser.add_argument(
        "--weight-power",
        type=float,
        default=1.0,
        help="Power applied when --weight-mode balanced, e.g. 0.5 gives sqrt-balanced weights",
    )
    parser.add_argument(
        "--sampler-mode",
        choices=["none", "weighted", "class_balanced_lite"],
        default="weighted",
        help="Training sampler strategy",
    )
    parser.add_argument(
        "--sampler-power",
        type=float,
        default=1.0,
        help="Power used by --sampler-mode class_balanced_lite",
    )
    parser.add_argument(
        "--loss-type",
        choices=["ce", "focal"],
        default="ce",
        help="Loss function type",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Gamma for focal loss")
    parser.add_argument("--resume", default=None, help="Optional checkpoint path to resume training")
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=None,
        help="Optional maximum number of training batches per epoch for local debugging",
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=None,
        help="Optional maximum number of validation batches for local debugging",
    )
    parser.add_argument(
        "--weighted-sampler",
        dest="legacy_weighted_sampler",
        action="store_true",
        default=None,
        help="Deprecated alias for --sampler-mode weighted",
    )
    parser.add_argument(
        "--no-weighted-sampler",
        dest="legacy_weighted_sampler",
        action="store_false",
        help="Deprecated alias for --sampler-mode none",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mps_is_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return mps_backend is not None and mps_backend.is_available()


def select_device(requested_device: str = "auto") -> torch.device:
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available in this PyTorch environment.")
        return torch.device("cuda")

    if requested_device == "mps":
        if not _mps_is_available():
            raise RuntimeError("--device mps was requested, but MPS is not available in this PyTorch environment.")
        return torch.device("mps")

    if requested_device == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unsupported device: {requested_device}")


def print_device_info(device: torch.device) -> None:
    print(f"Device: {device}")
    if device.type == "cuda":
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        print(f"GPU name: {torch.cuda.get_device_name(device_index)}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
    elif device.type == "mps":
        print("GPU name: Apple MPS")


def make_train_transform(patch_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((patch_size, patch_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def make_eval_transform(patch_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def compute_class_weights(
    class_counts: np.ndarray,
    mode: str = "balanced",
    power: float = 1.0,
) -> np.ndarray | None:
    """Compute loss class weights from class counts."""
    if mode not in {"none", "balanced", "sqrt", "log"}:
        raise ValueError(f"Unsupported weight mode: {mode}")
    if power <= 0:
        raise ValueError(f"weight power must be positive, got {power}")
    if mode == "none":
        return None

    counts = class_counts.astype(np.float64)
    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    positive = counts > 0
    if not np.any(positive):
        raise ValueError("No training labels found when computing class weights")
    total = counts[positive].sum()
    weights[positive] = total / (positive.sum() * counts[positive])

    if mode == "balanced":
        weights[positive] = weights[positive] ** power
    elif mode == "sqrt":
        weights[positive] = np.sqrt(weights[positive])
    elif mode == "log":
        weights[positive] = np.log1p(weights[positive])
    return weights


def build_sampler(
    sample_labels: np.ndarray,
    class_counts: np.ndarray,
    sampler_mode: str = "weighted",
    sampler_power: float = 1.0,
) -> WeightedRandomSampler | None:
    """Build an optional sampler using balanced weights independent from loss weights."""
    if sampler_mode not in {"none", "weighted", "class_balanced_lite"}:
        raise ValueError(f"Unsupported sampler mode: {sampler_mode}")
    if sampler_power <= 0:
        raise ValueError(f"sampler power must be positive, got {sampler_power}")
    if sampler_mode == "none":
        return None

    sampler_class_weights = compute_class_weights(class_counts, mode="balanced", power=1.0)
    if sampler_class_weights is None:
        raise RuntimeError("Internal error: sampler class weights should not be None")

    if sampler_mode == "weighted":
        sample_weights = sampler_class_weights[sample_labels].astype(np.float64)
    else:
        sample_weights = (sampler_class_weights[sample_labels] ** sampler_power).astype(np.float64)

    if np.any(sample_weights <= 0):
        raise ValueError("WeightedRandomSampler received non-positive sample weights")
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def make_criterion(
    loss_type: str,
    class_weights: np.ndarray | None,
    focal_gamma: float,
    device: torch.device,
) -> nn.Module:
    if focal_gamma < 0:
        raise ValueError(f"--focal-gamma must be non-negative, got {focal_gamma}")

    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    if loss_type == "ce":
        return nn.CrossEntropyLoss(weight=weight_tensor)
    if loss_type == "focal":
        return FocalLoss(alpha=weight_tensor, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss type: {loss_type}")


def load_resume_checkpoint(
    resume_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float]:
    path = Path(resume_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu")
    start_epoch = 1
    best_macro_f1 = -1.0

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            move_optimizer_state_to_device(optimizer, device)
        else:
            print("WARNING: Resume checkpoint has no optimizer_state_dict; optimizer starts fresh.")
        previous_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = previous_epoch + 1
        best_macro_f1 = float(checkpoint.get("best_macro_f1", -1.0))
        print(f"Resumed checkpoint: {path} (previous_epoch={previous_epoch}, best_macro_f1={best_macro_f1:.6f})")
        return start_epoch, best_macro_f1

    if isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
        print("WARNING: Loaded legacy model_state_dict checkpoint; optimizer, epoch, and best_macro_f1 were not restored.")
        return start_epoch, best_macro_f1

    raise ValueError(f"Unsupported checkpoint format: {path}")


def move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _meta_values(metas: dict[str, Any], key: str) -> list[Any]:
    value = metas[key]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value
    return list(value)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_steps: int | None = None,
) -> float:
    # 一个 epoch 表示模型完整看过一轮训练 DataLoader 中的 batch。
    model.train()
    running_loss = 0.0
    total = 0

    total_steps = len(loader) if max_steps is None else min(max_steps, len(loader))
    iterable = loader if max_steps is None else islice(loader, max_steps)
    progress = tqdm(iterable, desc="train", leave=False, total=total_steps)
    for images, labels, _ in progress:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        # Model 前向传播：输入一批 patch 图片，输出每个 patch 属于 4 类的分数 logits。
        logits = model(images)
        # Loss 衡量预测 logits 和真实标签 labels 的差距。
        loss = criterion(logits, labels)
        # 反向传播计算梯度，Optimizer 再用梯度更新模型参数。
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size
        progress.set_postfix(loss=running_loss / max(total, 1))

    return running_loss / max(total, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_steps: int | None = None,
    collect_predictions: bool = False,
) -> Dict[str, Any]:
    # 验证阶段只评估效果，不更新参数；Metric 在这里由预测值和真实标签计算。
    model.eval()
    running_loss = 0.0
    total = 0
    all_labels: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    prediction_rows: list[dict[str, Any]] = []

    total_steps = len(loader) if max_steps is None else min(max_steps, len(loader))
    iterable = loader if max_steps is None else islice(loader, max_steps)
    progress = tqdm(iterable, desc="val", leave=False, total=total_steps)
    for images, labels, metas in progress:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)
        preds = torch.argmax(logits, dim=1)
        probs = torch.softmax(logits, dim=1) if collect_predictions else None

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        total += batch_size
        labels_np = labels.detach().cpu().numpy()
        preds_np = preds.detach().cpu().numpy()
        all_labels.append(labels_np)
        all_preds.append(preds_np)

        if collect_predictions:
            if probs is None:
                raise RuntimeError("Internal error: probs should be available when collect_predictions=True")
            probs_np = probs.detach().cpu().numpy()
            image_names = _meta_values(metas, "image_name")
            rows = _meta_values(metas, "row")
            cols = _meta_values(metas, "col")
            column_names = _meta_values(metas, "column_name")
            for idx in range(batch_size):
                prediction_rows.append(
                    {
                        "image_name": str(image_names[idx]),
                        "row": int(rows[idx]),
                        "col": int(cols[idx]),
                        "column_name": str(column_names[idx]),
                        "y_true": int(labels_np[idx]),
                        "y_pred": int(preds_np[idx]),
                        "prob_0": float(probs_np[idx, 0]),
                        "prob_1": float(probs_np[idx, 1]),
                        "prob_2": float(probs_np[idx, 2]),
                        "prob_3": float(probs_np[idx, 3]),
                    }
                )

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        zero_division=0,
    )

    return {
        "val_loss": running_loss / max(total, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))),
        "prediction_rows": prediction_rows,
    }


def print_class_counts(class_counts: np.ndarray) -> None:
    print("Train class counts:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {int(class_counts[class_id])}")


def print_metrics(epoch: int, train_loss: float, metrics: Dict[str, Any]) -> None:
    print(
        f"Epoch {epoch}: "
        f"train_loss={train_loss:.6f} "
        f"val_loss={metrics['val_loss']:.6f} "
        f"val_acc={metrics['accuracy']:.6f} "
        f"val_macro_f1={metrics['macro_f1']:.6f}"
    )
    print("Per-class validation metrics:")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_id} {class_name}: "
            f"precision={metrics['precision'][class_id]:.6f} "
            f"recall={metrics['recall'][class_id]:.6f} "
            f"f1={metrics['f1'][class_id]:.6f} "
            f"support={int(metrics['support'][class_id])}"
        )


def make_history_row(epoch: int, train_loss: float, metrics: Dict[str, Any]) -> dict[str, float | int]:
    row: dict[str, float | int] = {
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_loss": float(metrics["val_loss"]),
        "val_acc": float(metrics["accuracy"]),
        "val_accuracy": float(metrics["accuracy"]),
        "val_macro_f1": float(metrics["macro_f1"]),
    }
    for class_id, class_name in enumerate(CLASS_NAMES):
        row[f"precision_{class_name}"] = float(metrics["precision"][class_id])
        row[f"recall_{class_name}"] = float(metrics["recall"][class_id])
        row[f"f1_{class_name}"] = float(metrics["f1"][class_id])
        row[f"support_{class_name}"] = int(metrics["support"][class_id])
    return row


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_macro_f1: float,
    config: dict[str, Any],
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_macro_f1": best_macro_f1,
            "model_name": config["model_name"],
            "num_classes": NUM_CLASSES,
            "config": config,
        },
        path,
    )


def save_best_val_outputs(out_dir: Path, metrics: Dict[str, Any]) -> None:
    prediction_rows = metrics.get("prediction_rows", [])
    if not prediction_rows:
        print("WARNING: No validation prediction rows collected; skipped best_val_predictions.csv.")
        return

    predictions_path = out_dir / "best_val_predictions.csv"
    pd.DataFrame(prediction_rows).to_csv(predictions_path, index=False)

    matrix = metrics["confusion_matrix"]
    index = [f"true_{class_id}_{CLASS_NAMES[class_id]}" for class_id in range(NUM_CLASSES)]
    columns = [f"pred_{class_id}_{CLASS_NAMES[class_id]}" for class_id in range(NUM_CLASSES)]
    matrix_path = out_dir / "best_val_confusion_matrix.csv"
    pd.DataFrame(matrix, index=index, columns=columns).to_csv(matrix_path)

    print(f"Saved best validation predictions: {predictions_path}")
    print(f"Saved best validation confusion matrix: {matrix_path}")


def main() -> None:
    args = parse_args()
    if args.legacy_weighted_sampler is not None:
        args.sampler_mode = "weighted" if args.legacy_weighted_sampler else "none"
        print(f"WARNING: --weighted-sampler/--no-weighted-sampler is deprecated; using sampler_mode={args.sampler_mode!r}.")

    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.lr <= 0:
        raise ValueError(f"--lr must be positive, got {args.lr}")
    if args.weight_power <= 0:
        raise ValueError(f"--weight-power must be positive, got {args.weight_power}")
    if args.sampler_power <= 0:
        raise ValueError(f"--sampler-power must be positive, got {args.sampler_power}")
    if args.focal_gamma < 0:
        raise ValueError(f"--focal-gamma must be non-negative, got {args.focal_gamma}")
    if args.max_steps_per_epoch is not None and args.max_steps_per_epoch <= 0:
        raise ValueError(f"--max-steps-per-epoch must be positive, got {args.max_steps_per_epoch}")
    if args.max_val_steps is not None and args.max_val_steps <= 0:
        raise ValueError(f"--max-val-steps must be positive, got {args.max_val_steps}")

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    print_device_info(device)

    train_dataset = GridPatchDataset(
        images_dir=args.images,
        labels_dir=args.labels,
        mode="train",
        image_list_file=args.train_list,
        transform=make_train_transform(args.patch_size),
        patch_size=args.patch_size,
        expand=args.expand,
    )
    val_dataset = GridPatchDataset(
        images_dir=args.images,
        labels_dir=args.labels,
        mode="train",
        image_list_file=args.val_list,
        transform=make_eval_transform(args.patch_size),
        patch_size=args.patch_size,
        expand=args.expand,
    )

    train_labels = train_dataset.get_sample_labels()
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.int64)
    class_weights = compute_class_weights(class_counts, mode=args.weight_mode, power=args.weight_power)
    print_class_counts(class_counts)
    if class_weights is None:
        print("Class weights: disabled")
    else:
        print(f"Class weights for loss (mode={args.weight_mode}, power={args.weight_power}):")
        for class_id, class_name in enumerate(CLASS_NAMES):
            print(f"  {class_id} {class_name}: {float(class_weights[class_id]):.6f}")

    sampler = build_sampler(
        train_labels,
        class_counts,
        sampler_mode=args.sampler_mode,
        sampler_power=args.sampler_power,
    )
    if sampler is None:
        print("Sampler: none (DataLoader shuffle=True)")
    else:
        print(f"Sampler: {args.sampler_mode} (sampler_power={args.sampler_power})")

    # DataLoader 负责把 Dataset 中的单个 patch 样本打包成 batch，供模型批量训练。
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Model：这里构建 ResNet18，并把最后分类层改成输出 4 个路面类别。
    model = build_model(num_classes=NUM_CLASSES, pretrained=args.pretrained, model_name=args.model_name)
    model.to(device)

    # Loss：支持普通 CE 和 focal loss；class_weights/alpha 可单独开关。
    criterion = make_criterion(args.loss_type, class_weights, args.focal_gamma, device)
    print(f"Loss: {args.loss_type}")
    # Optimizer：AdamW 根据 loss 的梯度更新模型参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_macro_f1 = -1.0
    if args.resume is not None:
        start_epoch, best_macro_f1 = load_resume_checkpoint(args.resume, model, optimizer, device)
        if start_epoch > args.epochs:
            print(
                f"WARNING: resume start epoch ({start_epoch}) is greater than --epochs ({args.epochs}); "
                "no training epochs will run."
            )

    config: dict[str, Any] = {
        **vars(args),
        "device": str(device),
        "requested_device": args.device,
        "num_train_images": len(train_dataset.image_paths),
        "num_val_images": len(val_dataset.image_paths),
        "num_train_samples": len(train_dataset),
        "num_val_samples": len(val_dataset),
        "class_counts": [int(x) for x in class_counts.tolist()],
        "class_weights": None if class_weights is None else [float(x) for x in class_weights.tolist()],
        "resume_start_epoch": start_epoch,
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    history: list[dict[str, float | int]] = []

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_steps=args.max_steps_per_epoch,
        )
        metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            max_steps=args.max_val_steps,
            collect_predictions=True,
        )
        print_metrics(epoch, train_loss, metrics)

        history.append(make_history_row(epoch, train_loss, metrics))
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = float(metrics["macro_f1"])
            # Checkpoint：保存当前验证 macro-F1 最好的模型，预测提交时会读取它。
            save_checkpoint(out_dir / "best_model.pth", model, optimizer, epoch, best_macro_f1, config)
            save_best_val_outputs(out_dir, metrics)
            print(f"Saved new best model: {out_dir / 'best_model.pth'}")
        # 同时保存最后一个 epoch 的模型，方便继续训练或排查问题。
        save_checkpoint(out_dir / "last_model.pth", model, optimizer, epoch, best_macro_f1, config)

    print(f"Best val macro F1: {best_macro_f1:.6f}")
    print(f"Saved history: {out_dir / 'history.csv'}")


if __name__ == "__main__":
    main()
