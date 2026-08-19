#!/usr/bin/env python3
"""
prepare_cross_solver_patches.py

Prepare a deterministic 3-patch CSV for cross-solver Meep <-> FDTDX validation.

Goal
----
Create ONE canonical patch file that both solvers read, so geometry mismatch
cannot silently occur.

Default classes:
    smooth
    typical
    high_gradient

Selection strategy
------------------
If the input CSV already contains a label column such as:
    validation_type / class / category / patch_type
and includes the requested labels, those rows are used directly.

Otherwise the script selects patches from local-variation statistics:
    smooth         -> minimum local std
    typical        -> closest to the median local std
    high_gradient  -> maximum local std

The selected rows are exported with a standardized set of 3x3 diameter columns:

    d_m1_m1_nm  d_m1_0_nm  d_m1_p1_nm
    d_0_m1_nm   d_0_0_nm   d_0_p1_nm
    d_p1_m1_nm  d_p1_0_nm  d_p1_p1_nm

and also:
    validation_type
    source_row_index
    center_diameter_nm
    local_mean_nm
    local_std_nm
    local_range_nm
    patch_signature

This file should then be passed unchanged to BOTH:
    validate_3x3_meep*.py
    validate_3x3_fdtdx*.py

Example
-------
python scripts/prepare_cross_solver_patches.py \
    --input-csv analysis_3x3/representative_3x3.csv \
    --output-csv analysis_3x3/cross_solver_patches.csv

If selecting from the full dataset:
python scripts/prepare_cross_solver_patches.py \
    --input-csv dataset_3x3/supercells_3x3.csv \
    --output-csv analysis_3x3/cross_solver_patches.csv

Optional custom quantile for "typical":
    --typical-quantile 0.50

Verification
------------
After generation, use exactly the same file:

Meep:
    --patch-csv analysis_3x3/cross_solver_patches.csv

FDTDX:
    --patch-csv analysis_3x3/cross_solver_patches.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


STANDARD_COLS = [
    "d_m1_m1_nm", "d_m1_0_nm", "d_m1_p1_nm",
    "d_0_m1_nm",  "d_0_0_nm",  "d_0_p1_nm",
    "d_p1_m1_nm", "d_p1_0_nm", "d_p1_p1_nm",
]

PATCH_COLUMN_GROUPS = [
    STANDARD_COLS,
    ["d00", "d01", "d02", "d10", "d11", "d12", "d20", "d21", "d22"],
    ["D00", "D01", "D02", "D10", "D11", "D12", "D20", "D21", "D22"],
    [
        "diameter_00", "diameter_01", "diameter_02",
        "diameter_10", "diameter_11", "diameter_12",
        "diameter_20", "diameter_21", "diameter_22",
    ],
    [
        "diameter_nm_00", "diameter_nm_01", "diameter_nm_02",
        "diameter_nm_10", "diameter_nm_11", "diameter_nm_12",
        "diameter_nm_20", "diameter_nm_21", "diameter_nm_22",
    ],
    ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"],
    [
        "diameter_0", "diameter_1", "diameter_2",
        "diameter_3", "diameter_4", "diameter_5",
        "diameter_6", "diameter_7", "diameter_8",
    ],
]

LABEL_CANDIDATES = [
    "validation_type",
    "class",
    "category",
    "patch_type",
    "type",
]


def find_first_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def detect_patch_columns(df: pd.DataFrame) -> list[str]:
    cols = set(df.columns)

    for group in PATCH_COLUMN_GROUPS:
        if all(c in cols for c in group):
            return list(group)

    # Last-resort heuristic: preserve CSV order.
    numeric_candidates = []
    for c in df.columns:
        lc = str(c).lower()
        if (
            ("diam" in lc or lc.startswith("d"))
            and pd.api.types.is_numeric_dtype(df[c])
        ):
            numeric_candidates.append(c)

    if len(numeric_candidates) >= 9:
        print(
            "[WARNING] Patch columns inferred heuristically from the first "
            "9 numeric diameter-like columns:"
        )
        print("          " + ", ".join(map(str, numeric_candidates[:9])))
        return numeric_candidates[:9]

    raise ValueError(
        "Could not identify 9 patch-diameter columns.\n"
        f"Available columns:\n{list(df.columns)}"
    )


def normalize_label(x: object) -> str:
    return str(x).strip().lower().replace("-", "_").replace(" ", "_")


def patch_signature(values: np.ndarray, decimals: int = 3) -> str:
    fmt = f"{{:.{decimals}f}}"
    return "|".join(fmt.format(float(v)) for v in values)


def compute_stats(values: np.ndarray):
    return {
        "center_diameter_nm": float(values[4]),
        "local_mean_nm": float(np.mean(values)),
        "local_std_nm": float(np.std(values)),
        "local_range_nm": float(np.max(values) - np.min(values)),
    }


def nearest_available_index(
    metric: np.ndarray,
    target: float,
    forbidden: set[int],
) -> int:
    order = np.argsort(np.abs(metric - target))
    for idx in order:
        i = int(idx)
        if i not in forbidden:
            return i
    raise RuntimeError("Could not select a unique patch.")


def select_by_existing_labels(
    df: pd.DataFrame,
    label_col: str,
    wanted: list[str],
) -> dict[str, int] | None:
    normalized = df[label_col].map(normalize_label)

    aliases = {
        "smooth": {"smooth", "uniform", "low_gradient", "low_variation"},
        "typical": {"typical", "median", "representative", "normal"},
        "high_gradient": {
            "high_gradient",
            "highgradient",
            "strong_gradient",
            "high_variation",
            "extreme",
        },
    }

    selected = {}
    for label in wanted:
        allowed = aliases.get(label, {label})
        matches = np.flatnonzero(normalized.isin(allowed).to_numpy())
        if len(matches) == 0:
            return None
        selected[label] = int(matches[0])

    return selected


def select_by_statistics(
    patch_values: np.ndarray,
    wanted: list[str],
    typical_quantile: float,
) -> dict[str, int]:
    stds = np.std(patch_values, axis=1)
    selected: dict[str, int] = {}
    used: set[int] = set()

    for label in wanted:
        if label == "smooth":
            order = np.argsort(stds)
            idx = next(int(i) for i in order if int(i) not in used)

        elif label == "high_gradient":
            order = np.argsort(stds)[::-1]
            idx = next(int(i) for i in order if int(i) not in used)

        elif label == "typical":
            target = float(np.quantile(stds, typical_quantile))
            idx = nearest_available_index(stds, target, used)

        else:
            raise ValueError(
                f"Unknown automatic class '{label}'. "
                "Supported: smooth, typical, high_gradient."
            )

        selected[label] = idx
        used.add(idx)

    return selected


def verify_unique_geometry(rows: pd.DataFrame):
    if rows["patch_signature"].duplicated().any():
        dup = rows.loc[rows["patch_signature"].duplicated(False)]
        raise RuntimeError(
            "Selected classes contain duplicate 3x3 geometries:\n"
            + dup[["validation_type", "patch_signature"]].to_string(index=False)
        )


def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare canonical 3x3 patches for Meep/FDTDX cross-solver validation."
    )

    p.add_argument("--input-csv", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, required=True)

    p.add_argument(
        "--classes",
        type=str,
        default="smooth,typical,high_gradient",
        help="Comma-separated output classes.",
    )
    p.add_argument(
        "--typical-quantile",
        type=float,
        default=0.50,
        help="Quantile of local std used for automatic typical selection.",
    )
    p.add_argument(
        "--force-statistical-selection",
        action="store_true",
        help="Ignore existing validation_type/class labels and select from local std.",
    )
    p.add_argument(
        "--metadata-json",
        type=Path,
        default=None,
        help="Optional metadata JSON path. Default: next to output CSV.",
    )

    return p.parse_args()


def main():
    args = parse_args()

    if not args.input_csv.exists():
        raise FileNotFoundError(args.input_csv)

    if not (0.0 <= args.typical_quantile <= 1.0):
        raise ValueError("--typical-quantile must be in [0,1].")

    wanted = [
        normalize_label(x)
        for x in args.classes.split(",")
        if x.strip()
    ]
    if not wanted:
        raise ValueError("--classes is empty.")

    df = pd.read_csv(args.input_csv)
    if len(df) == 0:
        raise ValueError(f"Input CSV is empty: {args.input_csv}")

    patch_cols = detect_patch_columns(df)
    patch_values = df[patch_cols].to_numpy(float)

    if patch_values.shape[1] != 9:
        raise RuntimeError(f"Expected 9 diameter columns, got {patch_values.shape[1]}.")

    if not np.all(np.isfinite(patch_values)):
        raise ValueError("Patch diameters contain NaN/Inf.")

    label_col = find_first_column(df, LABEL_CANDIDATES)

    selected = None
    selection_method = None

    if label_col is not None and not args.force_statistical_selection:
        selected = select_by_existing_labels(df, label_col, wanted)
        if selected is not None:
            selection_method = f"existing labels from '{label_col}'"

    if selected is None:
        selected = select_by_statistics(
            patch_values,
            wanted,
            typical_quantile=args.typical_quantile,
        )
        selection_method = "automatic local-std selection"

    output_rows = []

    for label in wanted:
        idx = selected[label]
        src_row = df.iloc[idx]
        vals = patch_values[idx]

        stats = compute_stats(vals)

        out = {
            "validation_type": label,
            "source_row_index": int(idx),
            **stats,
            "patch_signature": patch_signature(vals),
        }

        # Standardized row-major 3x3 columns.
        for dst_col, value in zip(STANDARD_COLS, vals):
            out[dst_col] = float(value)

        # Preserve IDs that are useful for tracing back to the original dataset.
        for optional in [
            "sample_id",
            "patch_index",
            "center_i",
            "center_j",
            "center_x_um",
            "center_y_um",
        ]:
            if optional in df.columns:
                value = src_row[optional]
                if pd.notna(value):
                    out[optional] = value

        output_rows.append(out)

    out_df = pd.DataFrame(output_rows)

    # Put important columns first.
    ordered = [
        "validation_type",
        "source_row_index",
        "sample_id",
        "patch_index",
        "center_diameter_nm",
        "local_mean_nm",
        "local_std_nm",
        "local_range_nm",
        "patch_signature",
        *STANDARD_COLS,
        "center_i",
        "center_j",
        "center_x_um",
        "center_y_um",
    ]
    ordered = [c for c in ordered if c in out_df.columns]
    extras = [c for c in out_df.columns if c not in ordered]
    out_df = out_df[ordered + extras]

    verify_unique_geometry(out_df)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)

    metadata_path = args.metadata_json
    if metadata_path is None:
        metadata_path = args.output_csv.with_suffix(".metadata.json")

    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "input_csv": str(args.input_csv),
        "output_csv": str(args.output_csv),
        "selection_method": selection_method,
        "input_patch_columns": patch_cols,
        "standardized_patch_columns": STANDARD_COLS,
        "classes": wanted,
        "typical_quantile": args.typical_quantile,
        "selected": {
            row["validation_type"]: {
                "source_row_index": int(row["source_row_index"]),
                "center_diameter_nm": float(row["center_diameter_nm"]),
                "local_std_nm": float(row["local_std_nm"]),
                "local_range_nm": float(row["local_range_nm"]),
                "patch_signature": row["patch_signature"],
            }
            for _, row in out_df.iterrows()
        },
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=" * 88)
    print("CROSS-SOLVER PATCH PREPARATION")
    print("=" * 88)
    print(f"[input]             {args.input_csv}")
    print(f"[detected columns]  {patch_cols}")
    print(f"[selection]         {selection_method}")
    print()

    show_cols = [
        "validation_type",
        "source_row_index",
        "center_diameter_nm",
        "local_std_nm",
        "local_range_nm",
    ]
    print(out_df[show_cols].to_string(index=False))

    print("\nSelected geometries:")
    for _, row in out_df.iterrows():
        vals = row[STANDARD_COLS].to_numpy(float).reshape(3, 3)
        print("\n" + "-" * 72)
        print(f"[{row['validation_type']}]")
        print(np.array2string(vals, precision=3, suppress_small=True))
        print(f"signature: {row['patch_signature']}")

    print("\n" + "=" * 88)
    print("IMPORTANT")
    print("=" * 88)
    print("Use THIS SAME CSV for both solvers:")
    print()
    print(f"  Meep : --patch-csv {args.output_csv}")
    print(f"  FDTDX: --patch-csv {args.output_csv}")
    print()
    print("Do not regenerate or independently reselect representative patches")
    print("between the two solvers.")

    print("\n[saved]")
    print(f"  {args.output_csv}")
    print(f"  {metadata_path}")


if __name__ == "__main__":
    main()
