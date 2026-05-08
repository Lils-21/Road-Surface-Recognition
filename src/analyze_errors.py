"""Analyze validation prediction errors for grid classification."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import CLASS_NAMES, NUM_CLASSES

REQUIRED_COLUMNS = {"image_name", "row", "col", "column_name", "y_true", "y_pred"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze best_val_predictions.csv errors.")
    parser.add_argument("--predictions", required=True, help="Path to best_val_predictions.csv")
    parser.add_argument("--out-dir", required=True, help="Directory to save error_summary.csv")
    return parser.parse_args()


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Predictions CSV missing required columns: {sorted(missing)}")
    if df[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("Predictions CSV contains NaN in y_true/y_pred")
    if not df["y_true"].isin(range(NUM_CLASSES)).all() or not df["y_pred"].isin(range(NUM_CLASSES)).all():
        raise ValueError("y_true/y_pred must be in {0, 1, 2, 3}")
    return df


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for true_id in range(NUM_CLASSES):
        true_df = df[df["y_true"] == true_id]
        total = len(true_df)
        for pred_id in range(NUM_CLASSES):
            count = int((true_df["y_pred"] == pred_id).sum())
            ratio = count / total if total else 0.0
            rows.append(
                {
                    "true_class_id": true_id,
                    "true_class_name": CLASS_NAMES[true_id],
                    "pred_class_id": pred_id,
                    "pred_class_name": CLASS_NAMES[pred_id],
                    "count": count,
                    "ratio_within_true": ratio,
                    "is_error": pred_id != true_id,
                }
            )
    return pd.DataFrame(rows)


def print_report(summary: pd.DataFrame) -> None:
    print("Prediction distribution under each true class:")
    for true_id, true_name in enumerate(CLASS_NAMES):
        subset = summary[summary["true_class_id"] == true_id]
        total = int(subset["count"].sum())
        print(f"\nTrue {true_id} {true_name} (total={total}):")
        for _, row in subset.iterrows():
            print(
                f"  pred {int(row['pred_class_id'])} {row['pred_class_name']}: "
                f"{int(row['count'])} ({row['ratio_within_true']:.4f})"
            )

    for focus_id in [1, 2]:
        focus_name = CLASS_NAMES[focus_id]
        errors = summary[(summary["true_class_id"] == focus_id) & (summary["is_error"])]
        errors = errors.sort_values("count", ascending=False)
        print(f"\nMost common {focus_name} errors:")
        if int(errors["count"].sum()) == 0:
            print("  No errors found.")
            continue
        for _, row in errors.iterrows():
            print(
                f"  {focus_name} -> {row['pred_class_name']}: "
                f"{int(row['count'])} ({row['ratio_within_true']:.4f})"
            )


def main() -> None:
    args = parse_args()
    predictions_path = Path(args.predictions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_predictions(predictions_path)
    summary = build_summary(df)
    summary_path = out_dir / "error_summary.csv"
    summary.to_csv(summary_path, index=False)

    print_report(summary)
    print(f"\nSaved error summary: {summary_path}")


if __name__ == "__main__":
    main()
