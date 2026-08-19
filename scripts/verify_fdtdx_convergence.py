#!/usr/bin/env python3
"""
verify_fdtdx_convergence.py

Automate numerical-convergence checks for validate_3x3_fdtdx.py.

Checks
------
1. Grid convergence:
      grid = 25, 20, 15 nm
   at a fixed simulation time (default: 120 fs).

2. Simulation-time convergence:
      time = 120, 160, 200 fs
   at a fixed grid (default: 20 nm).

3. Optional cross-solver comparison:
   If a Meep result CSV is supplied, compare FDTDX and Meep complex transmission
   using matched 3x3 geometries.

The script launches the existing FDTDX validator as subprocesses, collects
validate_3x3_fdtdx_results.csv, and generates:
    convergence_all_runs.csv
    grid_convergence.csv
    time_convergence.csv
    convergence_summary.csv
    grid_convergence_amplitude.png
    grid_convergence_phase.png
    grid_convergence_complex_error.png
    time_convergence_amplitude.png
    time_convergence_phase.png
    time_convergence_complex_error.png

Reference definitions
---------------------
For grid convergence, the finest requested grid is used as the numerical reference.
For time convergence, the longest requested simulation time is used as reference.

Errors are computed for both:
    fdtdx_center
    fdtdx_supercell

Complex relative error:
    |t - t_ref| / max(|t_ref|, eps)

Wrapped phase error:
    wrap(angle(t) - angle(t_ref)) to [-180, 180).

Example
-------
python scripts/verify_fdtdx_convergence.py \
    --validator scripts/validate_3x3_fdtdx.py \
    --patch-csv analysis_3x3/representative_3x3.csv \
    --lut-csv data/meent_lut.csv \
    --num-patches 3 \
    --grid-values 25,20,15 \
    --grid-test-time-fs 120 \
    --time-values 120,160,200 \
    --time-test-grid-nm 20 \
    --wavelength-nm 1310 \
    --pitch-nm 650 \
    --height-nm 900 \
    --n-pillar 3.58 \
    --n-fill 1.5 \
    --n-substrate 1.47 \
    --output-dir verification_fdtdx_convergence

For a quick first pass:
    --grid-values 25,20
    --time-values 120,160

Optional Meep cross-solver comparison:
    --meep-results path/to/meep_results.csv
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


EPS = 1e-12


def parse_csv_floats(text: str) -> list[float]:
    vals = []
    for token in text.split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    if not vals:
        raise argparse.ArgumentTypeError("Expected comma-separated numeric values.")
    return vals


def wrap_phase_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def complex_from_columns(df: pd.DataFrame, prefix: str) -> np.ndarray:
    r = f"{prefix}_real"
    i = f"{prefix}_imag"
    if r not in df or i not in df:
        raise KeyError(f"Missing columns: {r}, {i}")
    return df[r].to_numpy(float) + 1j * df[i].to_numpy(float)


def ensure_patch_signature(df: pd.DataFrame) -> pd.Series:
    dcols = [f"d{iy}{ix}_nm" for iy in range(3) for ix in range(3)]
    if not all(c in df.columns for c in dcols):
        raise KeyError(
            "Result CSV does not contain d00_nm..d22_nm, which are required "
            "to verify that the same geometries were compared."
        )
    vals = df[dcols].to_numpy(float)
    return pd.Series(
        ["|".join(f"{v:.6f}" for v in row) for row in vals],
        index=df.index,
        name="patch_signature",
    )


def run_validator(args, *, grid_nm: float, sim_time_fs: float, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(args.validator),
        "--patch-csv", str(args.patch_csv),
        "--lut-csv", str(args.lut_csv),
        "--num-patches", str(args.num_patches),
        "--wavelength-nm", str(args.wavelength_nm),
        "--pitch-nm", str(args.pitch_nm),
        "--height-nm", str(args.height_nm),
        "--n-pillar", str(args.n_pillar),
        "--n-fill", str(args.n_fill),
        "--n-substrate", str(args.n_substrate),
        "--grid-nm", str(grid_nm),
        "--sim-time-fs", str(sim_time_fs),
        "--pml-cells", str(args.pml_cells),
        "--top-space-nm", str(args.top_space_nm),
        "--substrate-thickness-nm", str(args.substrate_thickness_nm),
        "--detector-depth-nm", str(args.detector_depth_nm),
        "--source-gap-nm", str(args.source_gap_nm),
        "--seed", str(args.seed),
        "--output-dir", str(run_dir),
    ]

    if args.no_jit:
        cmd.append("--no-jit")

    print("\n" + "=" * 88)
    print(f"[RUN] grid={grid_nm:g} nm, sim_time={sim_time_fs:g} fs")
    print("=" * 88)
    print(" ".join(cmd))

    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        print(proc.stdout)
        log.write(proc.stdout)

    if proc.returncode != 0:
        raise RuntimeError(
            f"FDTDX validator failed for grid={grid_nm} nm, "
            f"time={sim_time_fs} fs. See {log_path}"
        )

    result_csv = run_dir / "validate_3x3_fdtdx_results.csv"
    if not result_csv.exists():
        raise FileNotFoundError(f"Expected result not found: {result_csv}")

    return result_csv


def load_run(csv_path: Path, *, sweep: str, grid_nm: float, sim_time_fs: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["patch_signature"] = ensure_patch_signature(df)
    df["sweep"] = sweep
    df["grid_nm"] = float(grid_nm)
    df["sim_time_fs"] = float(sim_time_fs)
    df["result_csv"] = str(csv_path)
    return df


def compare_to_reference(group: pd.DataFrame, reference: pd.DataFrame, sweep_var: str) -> pd.DataFrame:
    ref = reference.copy()

    key = "patch_signature"
    cols = [key, "patch_index"]
    for prefix in ("fdtdx_center", "fdtdx_supercell"):
        cols += [f"{prefix}_real", f"{prefix}_imag", f"{prefix}_amp", f"{prefix}_phase_deg"]

    ref = ref[cols].copy()
    ref = ref.rename(columns={c: f"ref_{c}" for c in ref.columns if c != key})

    merged = group.merge(ref, on=key, how="left", validate="many_to_one")

    rows = []
    for _, r in merged.iterrows():
        base = {
            "patch_index": int(r["patch_index"]),
            "patch_signature": r[key],
            "grid_nm": float(r["grid_nm"]),
            "sim_time_fs": float(r["sim_time_fs"]),
            "sweep": r["sweep"],
            "sweep_value": float(r[sweep_var]),
        }

        for observable in ("center", "supercell"):
            p = f"fdtdx_{observable}"
            t = complex(float(r[f"{p}_real"]), float(r[f"{p}_imag"]))
            tref = complex(float(r[f"ref_{p}_real"]), float(r[f"ref_{p}_imag"]))

            amp = abs(t)
            amp_ref = abs(tref)
            phase = math.degrees(math.atan2(t.imag, t.real))
            phase_ref = math.degrees(math.atan2(tref.imag, tref.real))

            out = dict(base)
            out.update(
                observable=observable,
                amplitude=amp,
                reference_amplitude=amp_ref,
                amplitude_abs_error=abs(amp - amp_ref),
                amplitude_rel_error_pct=100.0 * abs(amp - amp_ref) / max(amp_ref, EPS),
                phase_deg=phase,
                reference_phase_deg=phase_ref,
                phase_error_deg=abs(float(wrap_phase_deg(phase - phase_ref))),
                complex_abs_error=abs(t - tref),
                complex_rel_error_pct=100.0 * abs(t - tref) / max(abs(tref), EPS),
            )
            rows.append(out)

    return pd.DataFrame(rows)


def aggregate_errors(err_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        err_df.groupby(["sweep", "sweep_value", "observable"], as_index=False)
        .agg(
            mean_amp_rel_error_pct=("amplitude_rel_error_pct", "mean"),
            max_amp_rel_error_pct=("amplitude_rel_error_pct", "max"),
            mean_phase_error_deg=("phase_error_deg", "mean"),
            max_phase_error_deg=("phase_error_deg", "max"),
            mean_complex_rel_error_pct=("complex_rel_error_pct", "mean"),
            max_complex_rel_error_pct=("complex_rel_error_pct", "max"),
        )
    )
    return grouped


def plot_metric(summary: pd.DataFrame, sweep: str, metric: str, ylabel: str, out_path: Path):
    sub = summary[summary["sweep"] == sweep].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for observable, g in sub.groupby("observable"):
        g = g.sort_values("sweep_value")
        ax.plot(g["sweep_value"], g[metric], marker="o", label=observable)

    if sweep == "grid":
        ax.invert_xaxis()
        ax.set_xlabel("Grid spacing [nm] (finer → right)")
    else:
        ax.set_xlabel("Simulation time [fs]")

    ax.set_ylabel(ylabel)
    ax.set_title(f"{sweep.capitalize()} convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def cross_solver_compare(fdtdx_df: pd.DataFrame, meep_csv: Path, out_dir: Path):
    """
    Best-effort Meep comparison.

    Accepted Meep representations:
      meep_real + meep_imag
      coupled_real + coupled_imag
      t_coupled_real + t_coupled_imag
      amp_cpl + phase_cpl_deg
      amp_cpl + phase_diff_deg + LUT complex columns (less preferred)

    Matching is performed by patch_signature when d00_nm..d22_nm exist in both files.
    Otherwise by patch_index if available.
    """
    mdf = pd.read_csv(meep_csv)

    def detect_complex(df):
        pairs = [
            ("meep_real", "meep_imag"),
            ("coupled_real", "coupled_imag"),
            ("t_coupled_real", "t_coupled_imag"),
            ("coupled_t_real", "coupled_t_imag"),
        ]
        for r, i in pairs:
            if r in df.columns and i in df.columns:
                return df[r].to_numpy(float) + 1j * df[i].to_numpy(float)

        if "amp_cpl" in df.columns:
            phase_candidates = ["phase_cpl_deg", "coupled_phase_deg", "phase_deg"]
            for pc in phase_candidates:
                if pc in df.columns:
                    return df["amp_cpl"].to_numpy(float) * np.exp(
                        1j * np.deg2rad(df[pc].to_numpy(float))
                    )

        raise KeyError(
            "Could not detect Meep complex transmission columns. "
            "Provide real/imag columns or amp_cpl + phase_cpl_deg."
        )

    mdf = mdf.copy()
    mdf["meep_t"] = detect_complex(mdf)

    fdf = fdtdx_df.copy()
    finest = fdf["grid_nm"].min()
    longest = fdf.loc[fdf["grid_nm"] == finest, "sim_time_fs"].max()
    fdf = fdf[(fdf["grid_nm"] == finest) & (fdf["sim_time_fs"] == longest)].copy()

    dcols = [f"d{iy}{ix}_nm" for iy in range(3) for ix in range(3)]
    if all(c in mdf.columns for c in dcols):
        mdf["patch_signature"] = ensure_patch_signature(mdf)
        merged = fdf.merge(mdf[["patch_signature", "meep_t"]], on="patch_signature", how="inner")
    elif "patch_index" in mdf.columns:
        merged = fdf.merge(mdf[["patch_index", "meep_t"]], on="patch_index", how="inner")
    else:
        raise KeyError(
            "Meep CSV needs either d00_nm..d22_nm or patch_index for geometry matching."
        )

    rows = []
    for _, r in merged.iterrows():
        tm = complex(r["meep_t"])
        for observable in ("center", "supercell"):
            tf = complex(r[f"fdtdx_{observable}_real"], r[f"fdtdx_{observable}_imag"])
            rows.append(
                {
                    "patch_index": int(r["patch_index"]),
                    "observable": observable,
                    "fdtdx_amp": abs(tf),
                    "meep_amp": abs(tm),
                    "amp_rel_diff_pct": 100.0 * (abs(tf) - abs(tm)) / max(abs(tm), EPS),
                    "fdtdx_phase_deg": math.degrees(math.atan2(tf.imag, tf.real)),
                    "meep_phase_deg": math.degrees(math.atan2(tm.imag, tm.real)),
                    "phase_diff_deg": float(
                        wrap_phase_deg(
                            math.degrees(math.atan2(tf.imag, tf.real))
                            - math.degrees(math.atan2(tm.imag, tm.real))
                        )
                    ),
                    "complex_rel_error_pct": 100.0 * abs(tf - tm) / max(abs(tm), EPS),
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "fdtdx_vs_meep.csv", index=False)
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Automate FDTDX grid/time convergence checks.")

    p.add_argument("--validator", type=Path, required=True)
    p.add_argument("--patch-csv", type=Path, required=True)
    p.add_argument("--lut-csv", type=Path, required=True)
    p.add_argument("--num-patches", type=int, default=3)

    p.add_argument("--grid-values", type=parse_csv_floats, default=[25.0, 20.0, 15.0])
    p.add_argument("--grid-test-time-fs", type=float, default=120.0)

    p.add_argument("--time-values", type=parse_csv_floats, default=[120.0, 160.0, 200.0])
    p.add_argument("--time-test-grid-nm", type=float, default=20.0)

    p.add_argument("--wavelength-nm", type=float, default=1310.0)
    p.add_argument("--pitch-nm", type=float, default=650.0)
    p.add_argument("--height-nm", type=float, default=900.0)

    p.add_argument("--n-pillar", type=float, default=3.58)
    p.add_argument("--n-fill", type=float, default=1.5)
    p.add_argument("--n-substrate", type=float, default=1.47)

    p.add_argument("--pml-cells", type=int, default=10)
    p.add_argument("--top-space-nm", type=float, default=900.0)
    p.add_argument("--substrate-thickness-nm", type=float, default=900.0)
    p.add_argument("--detector-depth-nm", type=float, default=300.0)
    p.add_argument("--source-gap-nm", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jit", action="store_true")

    p.add_argument("--reuse", action="store_true",
                   help="Reuse existing result CSVs instead of rerunning completed cases.")
    p.add_argument("--meep-results", type=Path, default=None,
                   help="Optional Meep result CSV for cross-solver comparison.")

    p.add_argument(
        "--amp-tol-pct", type=float, default=1.0,
        help="Suggested convergence tolerance for mean amplitude relative error."
    )
    p.add_argument(
        "--phase-tol-deg", type=float, default=2.0,
        help="Suggested convergence tolerance for mean wrapped phase error."
    )
    p.add_argument(
        "--complex-tol-pct", type=float, default=3.0,
        help="Suggested convergence tolerance for mean complex relative error."
    )

    p.add_argument("--output-dir", type=Path, default=Path("verification_fdtdx_convergence"))
    return p.parse_args()


def main():
    args = parse_args()

    for path, name in [
        (args.validator, "validator"),
        (args.patch_csv, "patch CSV"),
        (args.lut_csv, "LUT CSV"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_runs = []

    # ------------------------------------------------------------------
    # 1) Grid convergence sweep
    # ------------------------------------------------------------------
    print("\n" + "#" * 88)
    print("# GRID CONVERGENCE SWEEP")
    print("#" * 88)

    for grid in args.grid_values:
        run_dir = args.output_dir / f"grid_{grid:g}nm_time_{args.grid_test_time_fs:g}fs"
        result_csv = run_dir / "validate_3x3_fdtdx_results.csv"

        if args.reuse and result_csv.exists():
            print(f"[reuse] {result_csv}")
        else:
            result_csv = run_validator(
                args,
                grid_nm=grid,
                sim_time_fs=args.grid_test_time_fs,
                run_dir=run_dir,
            )

        all_runs.append(
            load_run(
                result_csv,
                sweep="grid",
                grid_nm=grid,
                sim_time_fs=args.grid_test_time_fs,
            )
        )

    # ------------------------------------------------------------------
    # 2) Time convergence sweep
    # ------------------------------------------------------------------
    print("\n" + "#" * 88)
    print("# SIMULATION-TIME CONVERGENCE SWEEP")
    print("#" * 88)

    for sim_time in args.time_values:
        # Avoid duplicating exactly the same run if it already exists from grid sweep.
        run_dir = args.output_dir / f"grid_{args.time_test_grid_nm:g}nm_time_{sim_time:g}fs"
        result_csv = run_dir / "validate_3x3_fdtdx_results.csv"

        if args.reuse and result_csv.exists():
            print(f"[reuse] {result_csv}")
        else:
            result_csv = run_validator(
                args,
                grid_nm=args.time_test_grid_nm,
                sim_time_fs=sim_time,
                run_dir=run_dir,
            )

        all_runs.append(
            load_run(
                result_csv,
                sweep="time",
                grid_nm=args.time_test_grid_nm,
                sim_time_fs=sim_time,
            )
        )

    all_df = pd.concat(all_runs, ignore_index=True)
    all_df.to_csv(args.output_dir / "convergence_all_runs.csv", index=False)

    # Verify geometry consistency within every run.
    sig_counts = all_df.groupby(["sweep", "grid_nm", "sim_time_fs"])["patch_signature"].nunique()
    if (sig_counts != args.num_patches).any():
        print("[WARNING] Some runs contain fewer unique geometries than expected.")

    # ------------------------------------------------------------------
    # Convergence relative to numerical references
    # ------------------------------------------------------------------
    grid_df = all_df[all_df["sweep"] == "grid"].copy()
    finest_grid = min(args.grid_values)
    grid_ref = grid_df[np.isclose(grid_df["grid_nm"], finest_grid)].copy()

    grid_errors = compare_to_reference(grid_df, grid_ref, "grid_nm")
    grid_errors.to_csv(args.output_dir / "grid_convergence.csv", index=False)

    time_df = all_df[all_df["sweep"] == "time"].copy()
    longest_time = max(args.time_values)
    time_ref = time_df[np.isclose(time_df["sim_time_fs"], longest_time)].copy()

    time_errors = compare_to_reference(time_df, time_ref, "sim_time_fs")
    time_errors.to_csv(args.output_dir / "time_convergence.csv", index=False)

    errors = pd.concat([grid_errors, time_errors], ignore_index=True)
    summary = aggregate_errors(errors)
    summary.to_csv(args.output_dir / "convergence_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    plot_metric(
        summary, "grid", "mean_amp_rel_error_pct",
        "Mean amplitude relative error [%]",
        args.output_dir / "grid_convergence_amplitude.png",
    )
    plot_metric(
        summary, "grid", "mean_phase_error_deg",
        "Mean wrapped phase error [deg]",
        args.output_dir / "grid_convergence_phase.png",
    )
    plot_metric(
        summary, "grid", "mean_complex_rel_error_pct",
        "Mean complex relative error [%]",
        args.output_dir / "grid_convergence_complex_error.png",
    )

    plot_metric(
        summary, "time", "mean_amp_rel_error_pct",
        "Mean amplitude relative error [%]",
        args.output_dir / "time_convergence_amplitude.png",
    )
    plot_metric(
        summary, "time", "mean_phase_error_deg",
        "Mean wrapped phase error [deg]",
        args.output_dir / "time_convergence_phase.png",
    )
    plot_metric(
        summary, "time", "mean_complex_rel_error_pct",
        "Mean complex relative error [%]",
        args.output_dir / "time_convergence_complex_error.png",
    )

    # ------------------------------------------------------------------
    # Decision table: compare the next-to-reference settings against ref.
    # ------------------------------------------------------------------
    decision_rows = []
    for sweep, values in [("grid", sorted(set(args.grid_values), reverse=True)),
                          ("time", sorted(set(args.time_values)))]:
        sub = summary[summary["sweep"] == sweep].copy()

        if sweep == "grid":
            reference_value = min(values)
            candidates = [v for v in values if not math.isclose(v, reference_value)]
            candidate = min(candidates) if candidates else reference_value
        else:
            reference_value = max(values)
            candidates = [v for v in values if not math.isclose(v, reference_value)]
            candidate = max(candidates) if candidates else reference_value

        for observable in ("center", "supercell"):
            row = sub[
                np.isclose(sub["sweep_value"], candidate)
                & (sub["observable"] == observable)
            ]
            if row.empty:
                continue
            r = row.iloc[0]

            passed = (
                r["mean_amp_rel_error_pct"] <= args.amp_tol_pct
                and r["mean_phase_error_deg"] <= args.phase_tol_deg
                and r["mean_complex_rel_error_pct"] <= args.complex_tol_pct
            )

            decision_rows.append({
                "sweep": sweep,
                "observable": observable,
                "candidate_value": candidate,
                "reference_value": reference_value,
                "mean_amp_rel_error_pct": r["mean_amp_rel_error_pct"],
                "mean_phase_error_deg": r["mean_phase_error_deg"],
                "mean_complex_rel_error_pct": r["mean_complex_rel_error_pct"],
                "pass": bool(passed),
            })

    decision = pd.DataFrame(decision_rows)
    decision.to_csv(args.output_dir / "convergence_decision.csv", index=False)

    # ------------------------------------------------------------------
    # Optional Meep comparison
    # ------------------------------------------------------------------
    cross = None
    if args.meep_results is not None:
        cross = cross_solver_compare(all_df, args.meep_results, args.output_dir)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    metadata = {
        "validator": str(args.validator),
        "patch_csv": str(args.patch_csv),
        "lut_csv": str(args.lut_csv),
        "num_patches": args.num_patches,
        "grid_values_nm": args.grid_values,
        "grid_test_time_fs": args.grid_test_time_fs,
        "time_values_fs": args.time_values,
        "time_test_grid_nm": args.time_test_grid_nm,
        "reference_grid_nm": finest_grid,
        "reference_time_fs": longest_time,
        "tolerances": {
            "mean_amplitude_relative_error_pct": args.amp_tol_pct,
            "mean_phase_error_deg": args.phase_tol_deg,
            "mean_complex_relative_error_pct": args.complex_tol_pct,
        },
    }
    (args.output_dir / "verification_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print("CONVERGENCE SUMMARY")
    print("=" * 88)
    print(summary.to_string(index=False))

    print("\n" + "=" * 88)
    print("PASS / FAIL CHECK")
    print("=" * 88)
    if len(decision):
        print(decision.to_string(index=False))
    else:
        print("No decision rows generated.")

    if cross is not None:
        print("\n" + "=" * 88)
        print("FDTDX vs MEEP")
        print("=" * 88)
        print(cross.to_string(index=False))

    print("\n[saved]")
    for name in [
        "convergence_all_runs.csv",
        "grid_convergence.csv",
        "time_convergence.csv",
        "convergence_summary.csv",
        "convergence_decision.csv",
        "verification_metadata.json",
    ]:
        print(f"  {args.output_dir / name}")

    print("\nInterpretation:")
    print("  1. First inspect SUPERCell convergence; it is the cleaner 0th-order observable.")
    print("  2. If 20 nm differs negligibly from 15 nm, 20 nm is usually adequate for dataset generation.")
    print("  3. If phase changes materially from 120 -> 160 -> 200 fs, extend simulation time.")
    print("  4. Do cross-solver comparison only after grid/time convergence is acceptable.")


if __name__ == "__main__":
    main()
