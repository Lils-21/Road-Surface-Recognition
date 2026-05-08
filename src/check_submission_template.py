"""Validate the phase A submission template column layout."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import GRID_COLS, GRID_ROWS

EXPECTED_ROWS = 200
EXPECTED_COLS = 1 + GRID_ROWS * GRID_COLS


def expected_grid_columns() -> list[str]:
    return [f"row_{row}_col_{col}" for row in range(1, GRID_ROWS + 1) for col in range(1, GRID_COLS + 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check submission template shape and column order.")
    parser.add_argument("--template", required=True, help="Path to phase_a_submission_template.csv")
    parser.add_argument("--column-reference", required=True, help="Path to column_reference.csv")
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path)


def main() -> None:
    args = parse_args()
    template_path = Path(args.template)
    column_reference_path = Path(args.column_reference)

    template = _read_csv(template_path)
    column_reference = _read_csv(column_reference_path)

    if template.shape != (EXPECTED_ROWS, EXPECTED_COLS):
        raise ValueError(
            f"Template shape mismatch: got {template.shape}, "
            f"expected {(EXPECTED_ROWS, EXPECTED_COLS)}"
        )
    if template.columns[0] != "image_name":
        raise ValueError(f"First template column must be 'image_name', got {template.columns[0]!r}")

    expected_columns = expected_grid_columns()
    template_grid_columns = template.columns[1:].tolist()
    if template_grid_columns != expected_columns:
        for idx, (actual, expected) in enumerate(zip(template_grid_columns, expected_columns), start=1):
            if actual != expected:
                raise ValueError(
                    f"Template column mismatch at grid column {idx}: got {actual!r}, expected {expected!r}"
                )
        raise ValueError("Template grid columns mismatch: length differs from expected 700 columns")

    reference_columns = column_reference.iloc[:, 0].astype(str).tolist()
    if reference_columns and reference_columns[0] == "image_name":
        reference_columns = reference_columns[1:]
    if len(reference_columns) == GRID_ROWS * GRID_COLS and reference_columns != expected_columns:
        raise ValueError("column_reference first column values do not match expected row/col order")

    print(f"Template shape OK: {template.shape}")
    print("First 5 image_name:")
    print(template["image_name"].head(5).to_string(index=False))
    print("Last 5 columns:")
    for column_name in template.columns[-5:]:
        print(f"  {column_name}")


if __name__ == "__main__":
    main()
