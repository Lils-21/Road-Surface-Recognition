"""Print recommended training commands for imbalance strategy experiments."""

from __future__ import annotations

import argparse
import shlex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print suggested ResNet18 experiment commands.")
    parser.add_argument("--images", default="train/images")
    parser.add_argument("--labels", default="train/labels")
    parser.add_argument("--train-list", default="outputs/splits/train_images.txt")
    parser.add_argument("--val-list", default="outputs/splits/val_images.txt")
    parser.add_argument("--out-root", default="outputs")
    parser.add_argument("--lr", default="1e-4")
    return parser.parse_args()


def shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def format_command(args: argparse.Namespace, out_name: str, extra: list[str]) -> str:
    parts = [
        "python3",
        "-m",
        "src.train",
        "--images",
        args.images,
        "--labels",
        args.labels,
        "--train-list",
        args.train_list,
        "--val-list",
        args.val_list,
        "--out-dir",
        f"{args.out_root}/{out_name}",
        "--epochs",
        "5",
        "--batch-size",
        "64",
        "--lr",
        args.lr,
        "--num-workers",
        "0",
        "--patch-size",
        "128",
        "--expand",
        "0.1",
        "--max-steps-per-epoch",
        "2000",
        "--max-val-steps",
        "1000",
    ]
    parts.extend(extra)
    return shell_join(parts)


def main() -> None:
    args = parse_args()
    experiments = [
        (
            "实验 A：当前基线的温和版",
            "exp_resnet18_a_lite",
            [
                "--loss-type",
                "ce",
                "--weight-mode",
                "balanced",
                "--weight-power",
                "0.5",
                "--sampler-mode",
                "class_balanced_lite",
                "--sampler-power",
                "0.5",
            ],
        ),
        (
            "实验 B：关闭 sampler，只保留 sqrt class weights",
            "exp_resnet18_b_sqrt_weight",
            [
                "--loss-type",
                "ce",
                "--weight-mode",
                "balanced",
                "--weight-power",
                "0.5",
                "--sampler-mode",
                "none",
            ],
        ),
        (
            "实验 C：Focal Loss 温和权重",
            "exp_resnet18_c_focal_lite",
            [
                "--loss-type",
                "focal",
                "--focal-gamma",
                "2.0",
                "--weight-mode",
                "balanced",
                "--weight-power",
                "0.5",
                "--sampler-mode",
                "class_balanced_lite",
                "--sampler-power",
                "0.5",
            ],
        ),
        (
            "实验 D：不使用 class weights，只用温和 sampler",
            "exp_resnet18_d_sampler_only",
            [
                "--loss-type",
                "ce",
                "--weight-mode",
                "none",
                "--sampler-mode",
                "class_balanced_lite",
                "--sampler-power",
                "0.5",
            ],
        ),
    ]

    for title, out_name, extra in experiments:
        print(f"\n{title}")
        print(format_command(args, out_name, extra))


if __name__ == "__main__":
    main()
