#!/usr/bin/env python3
"""
compare_meep_fdtdx_converged.py

Compare the SAME 3x3 metalens patches across:
  1) Meep
  2) FDTDX coarse/practical grid (e.g. 20 nm)
  3) FDTDX fine/reference grid (e.g. 12.5 nm)

Main outputs:
  comparison_per_patch.csv
  comparison_summary.csv
  matched_patches.csv
  amplitude_by_patch.png
  phase_by_patch.png
  complex_error_vs_fine.png
  cross_solver_complex_plane.png
  comparison_metadata.json

Recommended observable: FDTDX supercell, because it is the full-supercell
kx=ky=0 spatial-average transmission and is the cleaner quantity to compare
against periodic LUT/RCWA transmission.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EPS = 1e-12


def wrap_phase_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def phase_deg(z: complex) -> float:
    return float(np.degrees(np.angle(z)))


def find_first_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def rel_complex_error(value: complex, reference: complex) -> float:
    return abs(value - reference) / max(abs(reference), EPS)


def rel_amp_error(value: complex, reference: complex) -> float:
    return abs(abs(value) - abs(reference)) / max(abs(reference), EPS)


# -----------------------------------------------------------------------------
# Geometry matching
# -----------------------------------------------------------------------------

FDTDX_DCOLS = [f"d{iy}{ix}_nm" for iy in range(3) for ix in range(3)]

PATCH_COLUMN_GROUPS = [
    [
        "d_m1_m1_nm", "d_m1_0_nm", "d_m1_p1_nm",
        "d_0_m1_nm", "d_0_0_nm", "d_0_p1_nm",
        "d_p1_m1_nm", "d_p1_0_nm", "d_p1_p1_nm",
    ],
    FDTDX_DCOLS,
    ["d00", "d01", "d02", "d10", "d11", "d12", "d20", "d21", "d22"],
    [
        "diameter_00", "diameter_01", "diameter_02",
        "diameter_10", "diameter_11", "diameter_12",
        "diameter_20", "diameter_21", "diameter_22",
    ],
]


def detect_patch_columns(df: pd.DataFrame) -> list[str] | None:
    cols = set(df.columns)
    for group in PATCH_COLUMN_GROUPS:
        if all(c in cols for c in group):
            return list(group)
    return None


def make_signature(df: pd.DataFrame, cols: list[str], decimals: int = 3) -> pd.Series:
    vals = df[cols].to_numpy(float)
    fmt = f"{{:.{decimals}f}}"
    return pd.Series(
        ["|".join(fmt.format(v) for v in row) for row in vals],
        index=df.index,
        name="patch_signature",
    )


def attach_signature(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = df.copy()
    cols = detect_patch_columns(out)
    if cols is not None:
        out["patch_signature"] = make_signature(out, cols)
        out["geometry_signature_available"] = True
        return out

    id_col = find_first_column(out, ["patch_index", "sample_id", "patch_id", "index"])
    if id_col is None:
        raise ValueError(
            f"{source_name}: cannot match patches. Need 3x3 diameter columns "
            "or patch_index/sample_id.\n"
            f"Columns: {list(out.columns)}"
        )

    print(
        f"[WARNING] {source_name}: full 3x3 geometry columns were not found; "
        f"matching by {id_col}. Geometry matching is safer."
    )
    out["patch_signature"] = out[id_col].map(lambda x: f"ID:{x}")
    out["geometry_signature_available"] = False
    return out


# -----------------------------------------------------------------------------
# LUT helper for older Meep summary format
# -----------------------------------------------------------------------------

def prepare_lut(path: Path, wavelength_nm: float):
    df = pd.read_csv(path)

    dcol = find_first_column(df, ["diameter_nm", "diameter", "d_nm", "D_nm", "diam_nm"])
    if dcol is None:
        raise ValueError(f"LUT diameter column not found. Columns: {list(df.columns)}")

    wcol = find_first_column(df, ["wavelength_nm", "wavelength", "lambda_nm", "lambda"])
    if wcol is not None:
        w = df[wcol].to_numpy(float)
        if np.nanmedian(np.abs(w)) < 1e-3:
            w *= 1e9
        nearest = np.nanmin(np.abs(w - wavelength_nm))
        keep = np.isclose(w, wavelength_nm, atol=max(1e-6, nearest + 1e-12), rtol=0)
        df = df.loc[keep].copy()

    re_col = find_first_column(df, ["tx_real", "t_real", "real_t", "transmission_real"])
    im_col = find_first_column(df, ["tx_imag", "t_imag", "imag_t", "transmission_imag"])
    amp_col = find_first_column(df, ["amplitude", "amp", "|t|", "abs_t", "t_abs"])
    pdeg_col = find_first_column(df, ["phase_wrapped_deg", "phase_deg", "phase_unwrapped_deg"])
    prad_col = find_first_column(df, ["phase_wrapped_rad", "phase_rad", "phase_unwrapped_rad"])

    if re_col and im_col:
        t = df[re_col].to_numpy(float) + 1j * df[im_col].to_numpy(float)
    elif amp_col and pdeg_col:
        t = df[amp_col].to_numpy(float) * np.exp(1j * np.deg2rad(df[pdeg_col].to_numpy(float)))
    elif amp_col and prad_col:
        t = df[amp_col].to_numpy(float) * np.exp(1j * df[prad_col].to_numpy(float))
    else:
        raise ValueError("Could not reconstruct complex t from LUT.")

    d = df[dcol].to_numpy(float)
    order = np.argsort(d)
    d = d[order]
    t = np.asarray(t)[order]

    def interp_t(diameter_nm: float) -> complex:
        if diameter_nm < d.min() or diameter_nm > d.max():
            raise ValueError(
                f"Diameter {diameter_nm:.3f} nm outside LUT range "
                f"{d.min():.3f}..{d.max():.3f} nm."
            )
        return complex(
            np.interp(diameter_nm, d, np.real(t)),
            np.interp(diameter_nm, d, np.imag(t)),
        )

    return interp_t


# -----------------------------------------------------------------------------
# Complex transmission parsing
# -----------------------------------------------------------------------------

def extract_fdtdx_complex(df: pd.DataFrame, observable: str) -> np.ndarray:
    rcol = f"fdtdx_{observable}_real"
    icol = f"fdtdx_{observable}_imag"
    if rcol not in df.columns or icol not in df.columns:
        raise ValueError(
            f"FDTDX CSV missing {rcol}/{icol}. Columns: {list(df.columns)}"
        )
    return df[rcol].to_numpy(float) + 1j * df[icol].to_numpy(float)


def extract_meep_complex(df: pd.DataFrame, lut_interp=None) -> np.ndarray:
    real_imag_pairs = [
        ("meep_coupled_real", "meep_coupled_imag"),
        ("coupled_real", "coupled_imag"),
        ("t_coupled_real", "t_coupled_imag"),
        ("coupled_t_real", "coupled_t_imag"),
        ("meep_real", "meep_imag"),
    ]
    for rcol, icol in real_imag_pairs:
        if rcol in df.columns and icol in df.columns:
            print(f"[Meep] using {rcol} + i*{icol}")
            return df[rcol].to_numpy(float) + 1j * df[icol].to_numpy(float)

    amp_phase_pairs = [
        ("amp_cpl", "phase_cpl_deg"),
        ("amp_cpl", "coupled_phase_deg"),
        ("coupled_amp", "coupled_phase_deg"),
        ("meep_amp", "meep_phase_deg"),
        ("amplitude_coupled", "phase_coupled_deg"),
    ]
    for acol, pcol in amp_phase_pairs:
        if acol in df.columns and pcol in df.columns:
            print(f"[Meep] using {acol}, {pcol}")
            return df[acol].to_numpy(float) * np.exp(
                1j * np.deg2rad(df[pcol].to_numpy(float))
            )

    amp_col = find_first_column(df, ["amp_cpl", "coupled_amp", "amplitude_coupled"])
    dphi_col = find_first_column(df, ["phase_diff_deg", "coupled_minus_lut_phase_deg"])

    if amp_col is not None and dphi_col is not None:
        base_phase_col = find_first_column(
            df,
            ["phase_ind_deg", "independent_phase_deg", "lut_phase_deg", "phase_lut_deg"],
        )
        if base_phase_col is not None:
            print(f"[Meep] reconstructing phase = {base_phase_col} + {dphi_col}")
            ph = df[base_phase_col].to_numpy(float) + df[dphi_col].to_numpy(float)
            return df[amp_col].to_numpy(float) * np.exp(1j * np.deg2rad(ph))

        if lut_interp is None:
            raise ValueError(
                "Meep CSV has coupled amplitude + phase difference but no absolute "
                "coupled phase. Provide --lut-csv."
            )

        center_col = find_first_column(
            df, ["center_diameter_nm", "d_0_0_nm", "d11_nm", "d11", "center_d_nm"]
        )
        if center_col is None:
            raise ValueError("Need center diameter to reconstruct Meep phase from LUT.")

        print(f"[Meep] reconstructing coupled t from LUT phase + {dphi_col}")
        values = []
        for _, row in df.iterrows():
            tlut = lut_interp(float(row[center_col]))
            ph = phase_deg(tlut) + float(row[dphi_col])
            values.append(float(row[amp_col]) * np.exp(1j * np.deg2rad(ph)))
        return np.asarray(values, dtype=complex)

    raise ValueError(
        "Could not identify Meep coupled complex transmission. Supported examples:\n"
        "  coupled_real + coupled_imag\n"
        "  meep_coupled_real + meep_coupled_imag\n"
        "  amp_cpl + phase_cpl_deg\n"
        "  amp_cpl + phase_diff_deg (+ --lut-csv)\n"
        f"Columns: {list(df.columns)}"
    )


def prepare_source(path: Path, source_name: str, kind: str, observable: str, lut_interp=None):
    df = attach_signature(pd.read_csv(path), source_name)
    if kind == "fdtdx":
        t = extract_fdtdx_complex(df, observable)
    else:
        t = extract_meep_complex(df, lut_interp=lut_interp)

    out = pd.DataFrame({
        "patch_signature": df["patch_signature"],
        "t_real": np.real(t),
        "t_imag": np.imag(t),
        "t_amp": np.abs(t),
        "t_phase_deg": np.degrees(np.angle(t)),
        "geometry_signature_available": df["geometry_signature_available"],
    })

    # Preserve useful identifiers from Meep / representative patch file.
    preserve = [
        "patch_index", "sample_id", "validation_type", "center_diameter_nm",
        *FDTDX_DCOLS,
        "d_m1_m1_nm", "d_m1_0_nm", "d_m1_p1_nm",
        "d_0_m1_nm", "d_0_0_nm", "d_0_p1_nm",
        "d_p1_m1_nm", "d_p1_0_nm", "d_p1_p1_nm",
    ]
    for col in preserve:
        if col in df.columns:
            out[col] = df[col].values
    return out


def rename_source(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return df.rename(columns={
        "t_real": f"{prefix}_real",
        "t_imag": f"{prefix}_imag",
        "t_amp": f"{prefix}_amp",
        "t_phase_deg": f"{prefix}_phase_deg",
        "geometry_signature_available": f"{prefix}_geometry_signature_available",
    })


def merge_sources(meep, coarse, fine):
    m = rename_source(meep, "meep")
    c = rename_source(coarse, "fdtdx_coarse")
    f = rename_source(fine, "fdtdx_fine")

    ckeep = [
        "patch_signature", "fdtdx_coarse_real", "fdtdx_coarse_imag",
        "fdtdx_coarse_amp", "fdtdx_coarse_phase_deg",
        "fdtdx_coarse_geometry_signature_available",
    ]
    fkeep = [
        "patch_signature", "fdtdx_fine_real", "fdtdx_fine_imag",
        "fdtdx_fine_amp", "fdtdx_fine_phase_deg",
        "fdtdx_fine_geometry_signature_available",
    ]

    merged = m.merge(c[ckeep], on="patch_signature", how="inner", validate="one_to_one")
    merged = merged.merge(f[fkeep], on="patch_signature", how="inner", validate="one_to_one")
    if merged.empty:
        raise RuntimeError("No matched patches across Meep/FDTDX files.")
    return merged


def cplx(row, prefix):
    return complex(float(row[f"{prefix}_real"]), float(row[f"{prefix}_imag"]))


def build_comparison_table(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, (_, r) in enumerate(merged.iterrows()):
        tm = cplx(r, "meep")
        tc = cplx(r, "fdtdx_coarse")
        tf = cplx(r, "fdtdx_fine")

        out = {"match_index": k, "patch_signature": r["patch_signature"]}
        for col in ["patch_index", "sample_id", "validation_type", "center_diameter_nm"]:
            if col in r.index and pd.notna(r[col]):
                out[col] = r[col]

        for name, t in [("meep", tm), ("fdtdx_coarse", tc), ("fdtdx_fine", tf)]:
            out[f"{name}_real"] = t.real
            out[f"{name}_imag"] = t.imag
            out[f"{name}_amp"] = abs(t)
            out[f"{name}_phase_deg"] = phase_deg(t)

        # Numerical FDTDX convergence.
        out["coarse_vs_fine_amp_rel_error_pct"] = 100 * rel_amp_error(tc, tf)
        out["coarse_vs_fine_phase_error_deg"] = abs(float(wrap_phase_deg(phase_deg(tc) - phase_deg(tf))))
        out["coarse_vs_fine_complex_rel_error_pct"] = 100 * rel_complex_error(tc, tf)

        # Meep vs fine FDTDX.
        out["meep_vs_fine_amp_rel_error_pct"] = 100 * rel_amp_error(tm, tf)
        out["meep_vs_fine_phase_error_deg"] = abs(float(wrap_phase_deg(phase_deg(tm) - phase_deg(tf))))
        out["meep_vs_fine_complex_rel_error_pct"] = 100 * rel_complex_error(tm, tf)

        # Meep vs coarse FDTDX.
        out["meep_vs_coarse_amp_rel_error_pct"] = 100 * rel_amp_error(tm, tc)
        out["meep_vs_coarse_phase_error_deg"] = abs(float(wrap_phase_deg(phase_deg(tm) - phase_deg(tc))))
        out["meep_vs_coarse_complex_rel_error_pct"] = 100 * rel_complex_error(tm, tc)

        coarse_dist = abs(tc - tm)
        fine_dist = abs(tf - tm)
        out["fine_closer_to_meep"] = bool(fine_dist < coarse_dist)
        out["distance_to_meep_improvement_pct"] = 100 * (coarse_dist - fine_dist) / max(coarse_dist, EPS)
        rows.append(out)
    return pd.DataFrame(rows)


def build_summary(comp: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("FDTDX coarse vs fine", "coarse_vs_fine"),
        ("Meep vs FDTDX fine", "meep_vs_fine"),
        ("Meep vs FDTDX coarse", "meep_vs_coarse"),
    ]
    rows = []
    for label, p in specs:
        rows.append({
            "comparison": label,
            "mean_amp_rel_error_pct": comp[f"{p}_amp_rel_error_pct"].mean(),
            "max_amp_rel_error_pct": comp[f"{p}_amp_rel_error_pct"].max(),
            "mean_phase_error_deg": comp[f"{p}_phase_error_deg"].mean(),
            "max_phase_error_deg": comp[f"{p}_phase_error_deg"].max(),
            "mean_complex_rel_error_pct": comp[f"{p}_complex_rel_error_pct"].mean(),
            "max_complex_rel_error_pct": comp[f"{p}_complex_rel_error_pct"].max(),
        })
    return pd.DataFrame(rows)


def patch_labels(comp: pd.DataFrame):
    if "validation_type" in comp.columns:
        return [str(x) for x in comp["validation_type"]]
    if "patch_index" in comp.columns:
        return [f"patch {int(x)}" for x in comp["patch_index"]]
    if "sample_id" in comp.columns:
        return [f"sample {x}" for x in comp["sample_id"]]
    return [f"patch {i}" for i in range(len(comp))]


def plot_amplitude(comp, labels, coarse_label, fine_label, out):
    x = np.arange(len(comp))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, comp["meep_amp"], marker="o", label="Meep")
    ax.plot(x, comp["fdtdx_coarse_amp"], marker="o", label=coarse_label)
    ax.plot(x, comp["fdtdx_fine_amp"], marker="o", label=fine_label)
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("|t|")
    ax.set_title("Complex-transmission amplitude by patch")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_phase(comp, labels, coarse_label, fine_label, out):
    x = np.arange(len(comp))
    meep_rel = wrap_phase_deg(comp["meep_phase_deg"].to_numpy() - comp["fdtdx_fine_phase_deg"].to_numpy())
    coarse_rel = wrap_phase_deg(comp["fdtdx_coarse_phase_deg"].to_numpy() - comp["fdtdx_fine_phase_deg"].to_numpy())
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, meep_rel, marker="o", label="Meep - fine FDTDX")
    ax.plot(x, coarse_rel, marker="o", label=f"{coarse_label} - {fine_label}")
    ax.plot(x, np.zeros(len(comp)), marker="o", label=f"{fine_label} reference")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("Wrapped phase difference [deg]")
    ax.set_title("Phase relative to fine FDTDX")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_errors(comp, labels, coarse_label, fine_label, out):
    x = np.arange(len(comp))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, comp["coarse_vs_fine_complex_rel_error_pct"], marker="o", label=f"{coarse_label} vs {fine_label}")
    ax.plot(x, comp["meep_vs_fine_complex_rel_error_pct"], marker="o", label=f"Meep vs {fine_label}")
    ax.set_xticks(x, labels, rotation=20)
    ax.set_ylabel("Complex relative error [%]")
    ax.set_title("Numerical convergence and cross-solver error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_complex_plane(comp, coarse_label, fine_label, out):
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.scatter(comp["meep_real"], comp["meep_imag"], label="Meep", marker="o")
    ax.scatter(comp["fdtdx_coarse_real"], comp["fdtdx_coarse_imag"], label=coarse_label, marker="s")
    ax.scatter(comp["fdtdx_fine_real"], comp["fdtdx_fine_imag"], label=fine_label, marker="^")
    for _, r in comp.iterrows():
        ax.plot(
            [r["meep_real"], r["fdtdx_coarse_real"], r["fdtdx_fine_real"]],
            [r["meep_imag"], r["fdtdx_coarse_imag"], r["fdtdx_fine_imag"]],
            alpha=0.35,
        )
    ax.set_xlabel("Re(t)")
    ax.set_ylabel("Im(t)")
    ax.set_title("Complex transmission plane")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Compare Meep with coarse/fine FDTDX results.")
    p.add_argument("--meep-csv", type=Path, required=True)
    p.add_argument("--fdtdx-coarse-csv", type=Path, required=True)
    p.add_argument("--fdtdx-fine-csv", type=Path, required=True)
    p.add_argument("--lut-csv", type=Path, default=None)
    p.add_argument("--wavelength-nm", type=float, default=1310.0)
    p.add_argument("--observable", choices=["center", "supercell"], default="supercell")
    p.add_argument("--coarse-label", default="FDTDX coarse")
    p.add_argument("--fine-label", default="FDTDX fine")
    p.add_argument("--cross-solver-complex-tol-pct", type=float, default=5.0)
    p.add_argument("--cross-solver-phase-tol-deg", type=float, default=3.0)
    p.add_argument("--output-dir", type=Path, default=Path("comparison_meep_fdtdx_converged"))
    return p.parse_args()


def main():
    args = parse_args()
    for path, label in [
        (args.meep_csv, "Meep CSV"),
        (args.fdtdx_coarse_csv, "FDTDX coarse CSV"),
        (args.fdtdx_fine_csv, "FDTDX fine CSV"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    if args.lut_csv is not None and not args.lut_csv.exists():
        raise FileNotFoundError(f"LUT CSV not found: {args.lut_csv}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lut_interp = prepare_lut(args.lut_csv, args.wavelength_nm) if args.lut_csv else None

    print("=" * 88)
    print("MEEP <-> FDTDX CONVERGED CROSS-SOLVER COMPARISON")
    print("=" * 88)
    print(f"[observable]   {args.observable}")
    print(f"[Meep]         {args.meep_csv}")
    print(f"[coarse]       {args.fdtdx_coarse_csv}")
    print(f"[fine]         {args.fdtdx_fine_csv}")

    meep = prepare_source(args.meep_csv, "Meep", "meep", args.observable, lut_interp)
    coarse = prepare_source(args.fdtdx_coarse_csv, args.coarse_label, "fdtdx", args.observable)
    fine = prepare_source(args.fdtdx_fine_csv, args.fine_label, "fdtdx", args.observable)

    merged = merge_sources(meep, coarse, fine)
    merged.to_csv(args.output_dir / "matched_patches.csv", index=False)

    comp = build_comparison_table(merged)
    comp.to_csv(args.output_dir / "comparison_per_patch.csv", index=False)

    summary = build_summary(comp)
    summary.to_csv(args.output_dir / "comparison_summary.csv", index=False)

    labels = patch_labels(comp)
    plot_amplitude(comp, labels, args.coarse_label, args.fine_label, args.output_dir / "amplitude_by_patch.png")
    plot_phase(comp, labels, args.coarse_label, args.fine_label, args.output_dir / "phase_by_patch.png")
    plot_errors(comp, labels, args.coarse_label, args.fine_label, args.output_dir / "complex_error_vs_fine.png")
    plot_complex_plane(comp, args.coarse_label, args.fine_label, args.output_dir / "cross_solver_complex_plane.png")

    row = summary[summary["comparison"] == "Meep vs FDTDX fine"].iloc[0]
    passed = (
        row["mean_complex_rel_error_pct"] <= args.cross_solver_complex_tol_pct
        and row["mean_phase_error_deg"] <= args.cross_solver_phase_tol_deg
    )
    closer_fraction = float(np.mean(comp["fine_closer_to_meep"].astype(bool)))

    metadata = {
        "observable": args.observable,
        "meep_csv": str(args.meep_csv),
        "fdtdx_coarse_csv": str(args.fdtdx_coarse_csv),
        "fdtdx_fine_csv": str(args.fdtdx_fine_csv),
        "lut_csv": None if args.lut_csv is None else str(args.lut_csv),
        "wavelength_nm": args.wavelength_nm,
        "coarse_label": args.coarse_label,
        "fine_label": args.fine_label,
        "matched_patch_count": int(len(comp)),
        "cross_solver_pass": bool(passed),
        "fraction_where_fine_fdtdx_is_closer_to_meep": closer_fraction,
    }
    (args.output_dir / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print("PER-PATCH COMPARISON")
    print("=" * 88)
    cols = [c for c in [
        "match_index", "validation_type", "patch_index", "sample_id", "center_diameter_nm",
        "meep_amp", "fdtdx_coarse_amp", "fdtdx_fine_amp",
        "meep_phase_deg", "fdtdx_coarse_phase_deg", "fdtdx_fine_phase_deg",
        "coarse_vs_fine_complex_rel_error_pct", "meep_vs_fine_complex_rel_error_pct",
        "fine_closer_to_meep",
    ] if c in comp.columns]
    print(comp[cols].to_string(index=False))

    print("\n" + "=" * 88)
    print("SUMMARY")
    print("=" * 88)
    print(summary.to_string(index=False))

    print("\n" + "=" * 88)
    print("CROSS-SOLVER CHECK")
    print("=" * 88)
    print(
        f"Meep vs {args.fine_label}: mean complex error = "
        f"{row['mean_complex_rel_error_pct']:.3f} %, mean phase error = "
        f"{row['mean_phase_error_deg']:.3f} deg"
    )
    print(
        f"criterion: complex <= {args.cross_solver_complex_tol_pct:.3f} %, "
        f"phase <= {args.cross_solver_phase_tol_deg:.3f} deg"
    )
    print(f"PASS = {passed}")
    print(f"Fine FDTDX is closer to Meep in {100*closer_fraction:.1f}% of matched patches.")

    print("\nInterpretation:")
    print("  1. coarse vs fine = FDTDX discretization sensitivity.")
    print("  2. Meep vs fine = cross-solver agreement at the best affordable FDTDX grid.")
    print("  3. If fine FDTDX moves toward Meep, earlier disagreement was partly grid error.")
    print("  4. If fine FDTDX still disagrees strongly, inspect phase reference, detector plane,")
    print("     geometry discretization, periodic boundaries, and observable definitions.")


if __name__ == "__main__":
    main()
