#!/usr/bin/env python3
"""
validate_3x3_fdtdx.py

GPU-FDTD validation for 3x3 metalens near-field-coupling patches using FDTDX.

Purpose
-------
For a small number of representative 3x3 diameter patches:

1. Read 3x3 pillar diameters from CSV.
2. Read the independent 1x1 LUT.
3. Run a bare-interface reference simulation.
4. Run a full 3x3 coupled Maxwell FDTD simulation with FDTDX.
5. Extract:
   - t_center       : complex transmitted Ex averaged over the central 1x1 pitch
   - t_supercell_0th: complex transmitted Ex averaged over the full 3x3 supercell
6. Normalize both by the corresponding bare-interface reference field.
7. Compare t_center against the independent LUT value of the center pillar.

Default geometry
----------------
lambda       = 1310 nm
pitch        = 650 nm
pillar H     = 900 nm
n_pillar     = 3.58
n_fill       = 1.50
n_substrate  = 1.47

Propagation is along -z:
    source (fill)
       |
       v
    3x3 pillars
    substrate
    detector

Boundary conditions:
    x/y : periodic
    z   : PML

Important physical interpretation
---------------------------------
The 3x3 pattern is periodically repeated in x/y. This is the natural finite-supercell
Maxwell validation corresponding to a periodic 3x3 supercell.

t_center is NOT a mathematically unique "single-pillar S-parameter" inside an
aperiodic metasurface. It is a useful local effective complex transmission label:
the transmitted field is spatially averaged over the central unit-cell footprint.

t_supercell_0th is the kx=ky=0 Fourier component of the entire periodic 3x3
supercell, obtained by averaging Ex over the full 3x3 detector plane.

This script targets the FDTDX 0.6.2 wheel API (legacy ``resolution=`` grid interface). Optional XY/XZ/YZ phasor near-field export is supported without enabling it in the reference run. Cross-solver geometry parsing is strict and fail-fast: canonical patch signatures and SHA-256 geometry checksums are verified before any FDTD run. Near-field NPZ files can additionally store reference-ex normalized fields using the same convention as the aligned Meep validator.

Example
-------
python scripts/validate_3x3_fdtdx.py \
    --patch-csv analysis_3x3/representative_3x3.csv \
    --lut-csv data/meent_lut.csv \
    --num-patches 3 \
    --wavelength-nm 1310 \
    --pitch-nm 650 \
    --height-nm 900 \
    --n-pillar 3.58 \
    --n-fill 1.5 \
    --n-substrate 1.47 \
    --grid-nm 20 \
    --sim-time-fs 120 \
    --output-dir validation_3x3_fdtdx

GPU check
---------
python -c "import jax; print(jax.devices())"

For NVIDIA GPU, follow the current JAX/FDTDX CUDA installation instructions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def wrap_phase_deg(x: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle in degrees to [-180, 180)."""
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def phase_deg(z: complex) -> float:
    return float(np.degrees(np.angle(z)))


def complex_from_amp_phase(amplitude, phase, phase_is_deg=True):
    phase_rad = np.deg2rad(phase) if phase_is_deg else phase
    return amplitude * np.exp(1j * phase_rad)


def find_first_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


# -----------------------------------------------------------------------------
# Patch CSV parsing
# -----------------------------------------------------------------------------

# Canonical cross-solver column order.
#
# IMPORTANT:
# Keep this group FIRST.  This is the exact order used by
# prepare_cross_solver_patches.py and by the Meep cross-solver validator.
CANONICAL_PATCH_COLUMNS = [
    "d_m1_m1_nm", "d_m1_0_nm", "d_m1_p1_nm",
    "d_0_m1_nm",  "d_0_0_nm",  "d_0_p1_nm",
    "d_p1_m1_nm", "d_p1_0_nm", "d_p1_p1_nm",
]

PATCH_COLUMN_GROUPS = [
    CANONICAL_PATCH_COLUMNS,

    # Legacy row-major alternatives.
    ["d00", "d01", "d02", "d10", "d11", "d12", "d20", "d21", "d22"],
    ["D00", "D01", "D02", "D10", "D11", "D12", "D20", "D21", "D22"],
    ["diameter_00", "diameter_01", "diameter_02",
     "diameter_10", "diameter_11", "diameter_12",
     "diameter_20", "diameter_21", "diameter_22"],
    ["diameter_nm_00", "diameter_nm_01", "diameter_nm_02",
     "diameter_nm_10", "diameter_nm_11", "diameter_nm_12",
     "diameter_nm_20", "diameter_nm_21", "diameter_nm_22"],
    ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"],
    ["diameter_0", "diameter_1", "diameter_2",
     "diameter_3", "diameter_4", "diameter_5",
     "diameter_6", "diameter_7", "diameter_8"],
]


def detect_patch_columns(df: pd.DataFrame) -> list[str]:
    """
    Strictly identify exactly one supported 3x3 diameter-column group.

    We intentionally DO NOT use a fuzzy heuristic here.

    The previous heuristic treated ``center_diameter_nm`` as a geometry column,
    which shifted all nine diameters by one position for cross_solver_patches.csv.
    In a cross-solver benchmark, silently guessing geometry columns is unsafe.
    """
    cols = set(df.columns)

    matches = [
        group
        for group in PATCH_COLUMN_GROUPS
        if all(c in cols for c in group)
    ]

    if len(matches) == 1:
        return list(matches[0])

    if len(matches) > 1:
        # If the canonical group is present, it is authoritative.
        if all(c in cols for c in CANONICAL_PATCH_COLUMNS):
            return list(CANONICAL_PATCH_COLUMNS)

        raise ValueError(
            "Ambiguous patch geometry: more than one supported 9-column "
            "diameter group is present.\n"
            f"Matched groups: {matches}\n"
            "Remove redundant geometry columns or use the canonical "
            "d_m1_m1_nm ... d_p1_p1_nm format."
        )

    raise ValueError(
        "Could not identify an explicit supported 3x3 diameter-column group.\n"
        "For cross-solver validation, fuzzy diameter-column guessing is disabled.\n"
        "Preferred canonical columns are:\n"
        + "  " + ", ".join(CANONICAL_PATCH_COLUMNS) + "\n"
        f"CSV columns are:\n{list(df.columns)}"
    )


def canonical_patch_signature(values: np.ndarray, decimals: int = 3) -> str:
    """
    Human-readable row-major 3x3 geometry signature.

    Example:
      305.000|305.000|...|220.994
    """
    vals = np.asarray(values, dtype=float).reshape(-1)
    if vals.size != 9:
        raise ValueError(f"Expected 9 geometry values, got {vals.size}.")
    fmt = f"{{:.{decimals}f}}"
    return "|".join(fmt.format(float(v)) for v in vals)


def canonical_patch_checksum(values: np.ndarray, decimals: int = 6) -> str:
    """
    Stable SHA-256 checksum of the ordered 3x3 geometry.

    We hash a canonical decimal representation rather than raw float bytes so
    that CSV parsing/platform details cannot change the checksum.
    """
    vals = np.asarray(values, dtype=float).reshape(-1)
    if vals.size != 9:
        raise ValueError(f"Expected 9 geometry values, got {vals.size}.")
    canonical = "|".join(f"{float(v):.{decimals}f}" for v in vals)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_patch_geometry_table(
    df: pd.DataFrame,
    patch_cols: Sequence[str],
) -> pd.DataFrame:
    """
    Verify geometry BEFORE any FDTD run.

    Checks:
      1. Exactly nine explicit geometry columns are used.
      2. Every diameter is finite and > 0.
      3. If input contains patch_signature, recompute and require exact
         numeric agreement (within 0.0005 nm due to 3-decimal signature).
      4. Compute a SHA-256 geometry_checksum for every row.
      5. Reject duplicate geometry checksums with conflicting labels.

    Returns a copy with:
      computed_patch_signature
      geometry_checksum
    """
    if len(patch_cols) != 9:
        raise RuntimeError(
            f"Internal error: patch column count is {len(patch_cols)}, expected 9."
        )

    work = df.copy()
    vals = work[list(patch_cols)].to_numpy(dtype=float)

    if vals.ndim != 2 or vals.shape[1] != 9:
        raise RuntimeError(f"Unexpected geometry array shape: {vals.shape}")

    if not np.all(np.isfinite(vals)):
        bad = np.argwhere(~np.isfinite(vals))
        raise ValueError(
            "Patch diameters contain NaN/Inf before simulation. "
            f"First bad index={bad[0].tolist() if len(bad) else None}"
        )

    if np.any(vals <= 0):
        bad = np.argwhere(vals <= 0)
        raise ValueError(
            "Patch diameters must be > 0 nm. "
            f"First bad index={bad[0].tolist() if len(bad) else None}"
        )

    computed_sig = [
        canonical_patch_signature(row, decimals=3)
        for row in vals
    ]
    checksums = [
        canonical_patch_checksum(row, decimals=6)
        for row in vals
    ]

    work["computed_patch_signature"] = computed_sig
    work["geometry_checksum"] = checksums

    # --------------------------------------------------------------
    # Verify an existing canonical patch_signature if present.
    # Rather than string-compare only, parse it numerically so benign
    # formatting differences do not fail.
    # --------------------------------------------------------------
    if "patch_signature" in work.columns:
        for i, row in work.iterrows():
            supplied = str(row["patch_signature"]).strip()
            tokens = supplied.split("|")

            if len(tokens) != 9:
                raise ValueError(
                    f"Row {i}: patch_signature has {len(tokens)} values, expected 9.\n"
                    f"supplied={supplied}"
                )

            try:
                supplied_vals = np.asarray([float(x) for x in tokens], dtype=float)
            except ValueError as exc:
                raise ValueError(
                    f"Row {i}: patch_signature cannot be parsed as numeric values:\n"
                    f"{supplied}"
                ) from exc

            actual_vals = row[list(patch_cols)].to_numpy(dtype=float)

            # prepare_cross_solver_patches.py writes a 3-decimal signature.
            # Half a last digit = 0.0005 nm.
            if not np.allclose(
                supplied_vals,
                actual_vals,
                rtol=0.0,
                atol=5.01e-4,
            ):
                diff = supplied_vals - actual_vals
                raise ValueError(
                    "\nGEOMETRY SIGNATURE VERIFICATION FAILED BEFORE FDTD.\n"
                    f"Row             : {i}\n"
                    f"validation_type : {row.get('validation_type', '')}\n"
                    f"patch columns   : {list(patch_cols)}\n"
                    f"supplied sig    : {supplied}\n"
                    f"computed sig    : {canonical_patch_signature(actual_vals)}\n"
                    f"max |difference|: {np.max(np.abs(diff)):.6g} nm\n"
                    "The CSV geometry and patch_signature do not describe "
                    "the same 3x3 patch. Simulation aborted."
                )

    # --------------------------------------------------------------
    # Check duplicate geometries.
    # Duplicate geometry is allowed only if the user truly intended it,
    # but it is suspicious in a 3-patch cross-solver benchmark.
    # Fail when labels differ, because that almost always means selection
    # or parsing has gone wrong.
    # --------------------------------------------------------------
    if "validation_type" in work.columns:
        grouped = work.groupby("geometry_checksum", sort=False)
        for checksum, g in grouped:
            labels = list(dict.fromkeys(g["validation_type"].astype(str).tolist()))
            if len(g) > 1 and len(labels) > 1:
                raise ValueError(
                    "\nDUPLICATE GEOMETRY WITH DIFFERENT LABELS DETECTED.\n"
                    f"checksum : {checksum}\n"
                    f"rows     : {list(g.index)}\n"
                    f"labels   : {labels}\n"
                    "This would make a cross-solver benchmark ambiguous. "
                    "Simulation aborted."
                )

    return work


def load_patches(
    path: Path,
    num_patches: int,
) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path)
    patch_cols = detect_patch_columns(df)

    if len(df) == 0:
        raise ValueError(f"No rows in patch CSV: {path}")

    n = min(num_patches, len(df))
    df = df.iloc[:n].copy()

    # CRITICAL: geometry verification happens before JAX/FDTDX simulation setup.
    df = verify_patch_geometry_table(df, patch_cols)

    return df, patch_cols


# -----------------------------------------------------------------------------
# LUT parsing/interpolation
# -----------------------------------------------------------------------------

def prepare_lut(lut_path: Path, wavelength_nm: float, wavelength_tol_nm: float = 1e-6):
    """Load a 1x1 complex-transmission LUT and return a diameter interpolator.

    FDTDX validation uses the complex electric-field transmission coefficient t.
    For Meent LUTs, prefer the directly stored tx_real + i*tx_imag representation.
    """
    df = pd.read_csv(lut_path)

    dcol = find_first_column(df, [
        "diameter_nm", "diameter", "d_nm", "D_nm", "diam_nm"
    ])
    if dcol is None:
        raise ValueError(
            f"Could not find diameter column in LUT. Columns: {list(df.columns)}"
        )

    wcol = find_first_column(df, [
        "wavelength_nm", "wavelength", "lambda_nm", "lambda"
    ])
    if wcol is not None:
        w = df[wcol].to_numpy(float)

        # If likely meters, convert to nm.
        if np.nanmedian(np.abs(w)) < 1e-3:
            w = w * 1e9

        nearest = np.nanmin(np.abs(w - wavelength_nm))
        keep = np.isclose(
            w,
            wavelength_nm,
            atol=max(wavelength_tol_nm, nearest + 1e-12),
            rtol=0,
        )
        df = df.loc[keep].copy()
        if len(df) == 0:
            raise ValueError(f"No LUT rows near wavelength {wavelength_nm} nm.")

    # Preferred direct complex representations. Meent uses tx_real/tx_imag.
    re_col = find_first_column(df, [
        "tx_real", "t_real", "real_t", "real", "re_t", "transmission_real"
    ])
    im_col = find_first_column(df, [
        "tx_imag", "t_imag", "imag_t", "imag", "im_t", "transmission_imag"
    ])

    amp_col = find_first_column(df, [
        "amplitude", "amp", "|t|", "abs_t", "t_abs",
        "transmission_amplitude"
    ])
    phase_deg_col = find_first_column(df, [
        "phase_wrapped_deg", "phase_deg", "phase_degree", "phase_degrees",
        "phase_unwrapped_deg"
    ])
    phase_rad_col = find_first_column(df, [
        "phase_wrapped_rad", "phase_rad", "phase_radian", "phase_radians",
        "phase_unwrapped_rad"
    ])

    # Some LUTs store power transmission + phase.
    power_col = find_first_column(df, [
        "transmission_power_relative", "transmission", "T", "transmittance",
        "power_transmission"
    ])

    if re_col and im_col:
        print(f"[LUT] using {re_col} + i*{im_col}")
        t = df[re_col].to_numpy(float) + 1j * df[im_col].to_numpy(float)

    elif amp_col and phase_deg_col:
        print(f"[LUT] using {amp_col} + {phase_deg_col}")
        t = complex_from_amp_phase(
            df[amp_col].to_numpy(float),
            df[phase_deg_col].to_numpy(float),
            phase_is_deg=True,
        )

    elif amp_col and phase_rad_col:
        print(f"[LUT] using {amp_col} + {phase_rad_col}")
        t = complex_from_amp_phase(
            df[amp_col].to_numpy(float),
            df[phase_rad_col].to_numpy(float),
            phase_is_deg=False,
        )

    elif power_col and phase_deg_col:
        print(f"[LUT] using sqrt({power_col}) + {phase_deg_col}")
        t = complex_from_amp_phase(
            np.sqrt(np.clip(df[power_col].to_numpy(float), 0, None)),
            df[phase_deg_col].to_numpy(float),
            phase_is_deg=True,
        )

    elif power_col and phase_rad_col:
        print(f"[LUT] using sqrt({power_col}) + {phase_rad_col}")
        t = complex_from_amp_phase(
            np.sqrt(np.clip(df[power_col].to_numpy(float), 0, None)),
            df[phase_rad_col].to_numpy(float),
            phase_is_deg=False,
        )

    else:
        raise ValueError(
            "Could not identify complex transmission in LUT.\n"
            "Supported forms:\n"
            "  tx_real + tx_imag (preferred for Meent)\n"
            "  t_real + t_imag\n"
            "  amplitude + phase_wrapped_deg/rad\n"
            "  amplitude + phase_deg/rad\n"
            "  transmission_power_relative + phase_deg/rad\n"
            f"Columns: {list(df.columns)}"
        )

    # Sanity check for the Meent representation when both forms are present.
    cols = {c.lower(): c for c in df.columns}
    required = {"tx_real", "tx_imag", "amplitude", "phase_wrapped_rad"}
    if required.issubset(cols):
        t_direct = (
            df[cols["tx_real"]].to_numpy(float)
            + 1j * df[cols["tx_imag"]].to_numpy(float)
        )
        t_amp_phase = (
            df[cols["amplitude"]].to_numpy(float)
            * np.exp(1j * df[cols["phase_wrapped_rad"]].to_numpy(float))
        )
        err = np.abs(t_direct - t_amp_phase)
        print(
            f"[LUT consistency] mean |dt|={np.mean(err):.3e}, "
            f"max |dt|={np.max(err):.3e}"
        )

    d = df[dcol].to_numpy(float)
    order = np.argsort(d)
    d = d[order]
    t = np.asarray(t)[order]

    # Remove duplicate diameters by averaging complex t.
    du, inv = np.unique(d, return_inverse=True)
    if len(du) != len(d):
        tsum = np.zeros(len(du), dtype=complex)
        count = np.zeros(len(du), dtype=float)
        for i, k in enumerate(inv):
            tsum[k] += t[i]
            count[k] += 1
        d = du
        t = tsum / count

    # Interpolate real/imag separately to avoid phase-wrap artifacts.
    def interp_t(diameter_nm: float) -> complex:
        if diameter_nm < d.min() or diameter_nm > d.max():
            raise ValueError(
                f"Diameter {diameter_nm:.3f} nm is outside LUT range "
                f"{d.min():.3f}..{d.max():.3f} nm."
            )
        re = np.interp(diameter_nm, d, np.real(t))
        im = np.interp(diameter_nm, d, np.imag(t))
        return complex(re, im)

    return interp_t, (float(d.min()), float(d.max()))


# -----------------------------------------------------------------------------
# FDTDX setup
# -----------------------------------------------------------------------------

def import_fdtdx():
    """Import JAX/FDTDX with settings appropriate for FDTDX 0.6.2 GPU runs.

    JAX reads its allocator settings during initialization, so set them before
    importing jax.  ``setdefault`` preserves any explicit user choice.
    """
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

    try:
        import jax
        import jax.numpy as jnp
        import fdtdx
    except Exception as exc:
        raise RuntimeError(
            "Failed to import FDTDX/JAX.\n"
            "Install FDTDX 0.6.2 and a suitable JAX GPU build first.\n"
            f"Original error: {exc}"
        ) from exc

    try:
        fdtdx_version = package_version("fdtdx")
    except PackageNotFoundError:
        fdtdx_version = getattr(fdtdx, "__version__", "unknown")

    # This script is intentionally pinned to the public API shipped by 0.6.2.
    if fdtdx_version not in ("unknown", "0.6.2"):
        print(
            f"[WARNING] This script targets FDTDX 0.6.2, but detected {fdtdx_version}."
        )

    required = [
        "SimulationConfig",
        "SimulationVolume",
        "Material",
        "UniformMaterialObject",
        "Cylinder",
        "BoundaryConfig",
        "boundary_objects_from_config",
        "WaveCharacter",
        "UniformPlaneSource",
        "PhasorDetector",
        "OnOffSwitch",
        "place_objects",
        "apply_params",
        "run_fdtd",
    ]
    missing = [name for name in required if not hasattr(fdtdx, name)]
    if missing:
        raise RuntimeError(
            "Installed FDTDX is missing APIs required by this script: "
            + ", ".join(missing)
        )

    return jax, jnp, fdtdx, fdtdx_version


def print_devices(jax):
    print("\n[JAX devices]")
    devices = jax.devices()
    for d in devices:
        print(f"  {d}")

    gpu = any(getattr(d, "platform", "").lower() == "gpu" for d in devices)
    if gpu:
        print("[backend] GPU detected")
    else:
        print("[WARNING] No JAX GPU device detected; FDTDX may run on CPU.")


def build_scene(
    *,
    fdtdx,
    jax,
    jnp,
    diameters_nm: np.ndarray | None,
    wavelength_nm: float,
    pitch_nm: float,
    height_nm: float,
    n_pillar: float,
    n_fill: float,
    n_substrate: float,
    grid_nm: float,
    sim_time_fs: float,
    top_space_nm: float,
    substrate_thickness_nm: float,
    detector_depth_nm: float,
    source_gap_nm: float,
    pml_cells: int,
    seed: int,
    save_nearfield: bool = False,
    nearfield_depth_nm: float = 100.0,
    nearfield_components: Sequence[str] = ("Ex",),
    nearfield_planes: Sequence[str] = ("xy",),
):
    """
    Build either:
      - structured 3x3 simulation if diameters_nm is shape (3,3)
      - bare reference if diameters_nm is None

    Returns:
        objects, arrays, params, config, key
    """
    m = 1e-9

    wavelength = wavelength_nm * m
    pitch = pitch_nm * m
    height = height_nm * m
    spacing = grid_nm * m
    top_space = top_space_nm * m
    substrate_thickness = substrate_thickness_nm * m
    detector_depth = detector_depth_nm * m
    source_gap = source_gap_nm * m

    lateral = 3.0 * pitch
    z_size = top_space + height + substrate_thickness

    key = jax.random.PRNGKey(seed=seed)

    # FDTDX 0.6.2 wheel uses the legacy uniform-grid API: ``resolution``.
    # Do not use fdtdx.UniformGrid here; it is not exported by the installed
    # 0.6.2 top-level package used by this validation environment.
    config = fdtdx.SimulationConfig(
        time=sim_time_fs * 1e-15,
        resolution=spacing,
        backend="gpu",
        dtype=jnp.float32,
        courant_factor=0.99,
    )

    fill_mat = fdtdx.Material(
        permittivity=float(n_fill**2),
        permeability=1.0,
    )
    pillar_mat = fdtdx.Material(
        permittivity=float(n_pillar**2),
        permeability=1.0,
    )
    substrate_mat = fdtdx.Material(
        permittivity=float(n_substrate**2),
        permeability=1.0,
    )

    volume = fdtdx.SimulationVolume(
        partial_real_shape=(lateral, lateral, z_size),
        material=fill_mat,
        name="volume",
    )

    object_list = [volume]
    constraints = []

    # x/y periodic; z PML.
    bound_cfg = fdtdx.BoundaryConfig.from_uniform_bound(
        thickness=pml_cells,
        boundary_type="periodic",
        override_types={
            "min_z": "pml",
            "max_z": "pml",
        },
    )
    bound_dict, c_list = fdtdx.boundary_objects_from_config(bound_cfg, volume)
    constraints.extend(c_list)
    object_list.extend(list(bound_dict.values()))

    # Full-area substrate at bottom of volume.
    substrate = fdtdx.UniformMaterialObject(
        partial_real_shape=(lateral, lateral, substrate_thickness),
        material=substrate_mat,
        name="substrate",
    )
    object_list.append(substrate)
    constraints.append(
        substrate.place_relative_to(
            volume,
            axes=(0, 1, 2),
            own_positions=(0, 0, -1),
            other_positions=(0, 0, -1),
        )
    )

    # Pillars directly above substrate.
    if diameters_nm is not None:
        diameters_nm = np.asarray(diameters_nm, dtype=float)
        if diameters_nm.shape != (3, 3):
            raise ValueError(f"Expected 3x3 diameters, got {diameters_nm.shape}")

        for iy in range(3):
            for ix in range(3):
                diameter = float(diameters_nm[iy, ix]) * m
                radius = 0.5 * diameter

                pillar = fdtdx.Cylinder(
                    radius=radius,
                    axis=2,
                    partial_real_shape=(None, None, height),
                    materials={
                        "pillar": pillar_mat,
                    },
                    material_name="pillar",
                    name=f"pillar_{iy}_{ix}",
                )
                object_list.append(pillar)

                # row/column centers are -pitch, 0, +pitch.
                xoff = (ix - 1) * pitch
                yoff = (iy - 1) * pitch

                # XY center placement relative to the volume.
                constraints.append(
                    pillar.place_relative_to(
                        volume,
                        axes=(0, 1),
                        own_positions=(0, 0),
                        other_positions=(0, 0),
                        margins=(xoff, yoff),
                    )
                )
                # Bottom of pillar touches top of substrate.
                constraints.append(
                    pillar.place_above(substrate)
                )

    wave = fdtdx.WaveCharacter(wavelength=wavelength)

    # FDTDX 0.6.2: OnOffSwitch does not infer the carrier period from
    # PhasorDetector.wave_characters.  Any period-based switch condition
    # therefore needs an explicit period.
    carrier_period = float(wave.get_period())

    # Uniform Ex plane wave propagating downward (-z).
    source = fdtdx.UniformPlaneSource(
        partial_grid_shape=(None, None, 1),
        fixed_E_polarization_vector=(1, 0, 0),
        wave_character=wave,
        direction="-",
        name="source",
    )
    object_list.append(source)
    constraints.extend([
        source.place_relative_to(
            volume,
            axes=(0, 1, 2),
            own_positions=(0, 0, 1),
            other_positions=(0, 0, 1),
            margins=(0, 0, -source_gap),
        ),
        source.same_size(volume, axes=(0, 1)),
    ])

    # Detector #1: central unit-cell footprint.
    # NOTE: PyPI fdtdx 0.6.2 wheel may not accept dft_subsample even though
    # newer online 0.6.2 docs list it. Omit it for wheel compatibility.
    center_detector = fdtdx.PhasorDetector(
        partial_real_shape=(pitch, pitch, None),
        partial_grid_shape=(None, None, 1),
        wave_characters=(wave,),
        components=("Ex",),
        reduce_volume=True,
        switch=fdtdx.OnOffSwitch(
            start_after_periods=20,
            period=carrier_period,
        ),
        name="center_phasor",
    )
    object_list.append(center_detector)
    constraints.append(
        center_detector.place_relative_to(
            substrate,
            axes=(0, 1, 2),
            own_positions=(0, 0, 0),
            other_positions=(0, 0, 1),
            margins=(0, 0, -detector_depth),
        )
    )

    # Detector #2: full 3x3 area. Spatial mean = supercell kx=ky=0 component.
    full_detector = fdtdx.PhasorDetector(
        partial_real_shape=(lateral, lateral, None),
        partial_grid_shape=(None, None, 1),
        wave_characters=(wave,),
        components=("Ex",),
        reduce_volume=True,
        switch=fdtdx.OnOffSwitch(
            start_after_periods=20,
            period=carrier_period,
        ),
        name="supercell_phasor",
    )
    object_list.append(full_detector)
    constraints.append(
        full_detector.place_relative_to(
            substrate,
            axes=(0, 1, 2),
            own_positions=(0, 0, 0),
            other_positions=(0, 0, 1),
            margins=(0, 0, -detector_depth),
        )
    )

    # Optional full-resolution frequency-domain near-field planes.
    #
    # xy:
    #   Horizontal plane in the substrate, nearfield_depth_nm below the
    #   substrate top interface. This matches the earlier FDTDX behavior.
    #
    # xz:
    #   Vertical center slice at y=0 spanning the full x width and full z
    #   simulation height.
    #
    # yz:
    #   Vertical center slice at x=0 spanning the full y width and full z
    #   simulation height.
    #
    # IMPORTANT:
    #   Near-field detectors are enabled only for structured patch simulations;
    #   the bare reference run intentionally keeps them off to save GPU memory.
    if save_nearfield:
        requested_planes = tuple(str(p).lower() for p in nearfield_planes)

        if "xy" in requested_planes:
            det_xy = fdtdx.PhasorDetector(
                partial_real_shape=(lateral, lateral, None),
                partial_grid_shape=(None, None, 1),
                wave_characters=(wave,),
                components=tuple(nearfield_components),
                reduce_volume=False,
                switch=fdtdx.OnOffSwitch(
                    start_after_periods=20,
                    end_after_periods=None,
                    period=carrier_period,
                ),
                name="nearfield_xy",
            )
            object_list.append(det_xy)
            constraints.append(
                det_xy.place_relative_to(
                    substrate,
                    axes=(0, 1, 2),
                    own_positions=(0, 0, 0),
                    other_positions=(0, 0, 1),
                    margins=(0, 0, -nearfield_depth_nm * 1e-9),
                )
            )

        if "xz" in requested_planes:
            det_xz = fdtdx.PhasorDetector(
                partial_real_shape=(lateral, None, z_size),
                partial_grid_shape=(None, 1, None),
                wave_characters=(wave,),
                components=tuple(nearfield_components),
                reduce_volume=False,
                switch=fdtdx.OnOffSwitch(
                    start_after_periods=20,
                    end_after_periods=None,
                    period=carrier_period,
                ),
                name="nearfield_xz",
            )
            object_list.append(det_xz)
            constraints.append(
                det_xz.place_relative_to(
                    volume,
                    axes=(0, 1, 2),
                    own_positions=(0, 0, 0),
                    other_positions=(0, 0, 0),
                )
            )

        if "yz" in requested_planes:
            det_yz = fdtdx.PhasorDetector(
                partial_real_shape=(None, lateral, z_size),
                partial_grid_shape=(1, None, None),
                wave_characters=(wave,),
                components=tuple(nearfield_components),
                reduce_volume=False,
                switch=fdtdx.OnOffSwitch(
                    start_after_periods=20,
                    end_after_periods=None,
                    period=carrier_period,
                ),
                name="nearfield_yz",
            )
            object_list.append(det_yz)
            constraints.append(
                det_yz.place_relative_to(
                    volume,
                    axes=(0, 1, 2),
                    own_positions=(0, 0, 0),
                    other_positions=(0, 0, 0),
                )
            )

    print(
        f"[scene] carrier period = {carrier_period * 1e15:.6f} fs; "
        f"detectors start after {20 * carrier_period * 1e15:.3f} fs"
    )

    key, subkey = jax.random.split(key)
    objects, arrays, params, config, _ = fdtdx.place_objects(
        object_list=object_list,
        config=config,
        constraints=constraints,
        key=subkey,
    )

    return objects, arrays, params, config, key


def run_scene(*, fdtdx, jax, objects, arrays, params, config, key, jit=True):
    """
    Run one scene and return complex mean Ex from the two phasor detectors.
    """
    def sim_fn(params, arrays, key):
        arrays2, objects2, _ = fdtdx.apply_params(
            arrays, objects, params, key
        )
        _, arrays_out = fdtdx.run_fdtd(
            arrays=arrays2,
            objects=objects2,
            config=config,
            key=key,
        )
        return arrays_out

    t0 = time.time()
    if jit:
        compiled = jax.jit(sim_fn).lower(params, arrays, key).compile()
        compile_s = time.time() - t0

        t1 = time.time()
        out = compiled(params, arrays, key)
        # Ensure GPU work is complete before timing.
        jax.block_until_ready(out.detector_states["center_phasor"]["phasor"])
        run_s = time.time() - t1
    else:
        compile_s = 0.0
        t1 = time.time()
        out = sim_fn(params, arrays, key)
        jax.block_until_ready(out.detector_states["center_phasor"]["phasor"])
        run_s = time.time() - t1

    def get_scalar(detector_name: str) -> complex:
        arr = np.asarray(out.detector_states[detector_name]["phasor"])
        arr = np.squeeze(arr)
        # With one frequency and one component, squeeze should give scalar.
        if arr.size != 1:
            raise RuntimeError(
                f"Unexpected phasor shape for {detector_name}: "
                f"{out.detector_states[detector_name]['phasor'].shape}"
            )
        return complex(np.ravel(arr)[0])

    result = {
        "center_raw": get_scalar("center_phasor"),
        "supercell_raw": get_scalar("supercell_phasor"),
        "compile_s": compile_s,
        "run_s": run_s,
        "time_steps": int(config.time_steps_total),
        "dt_s": float(config.time_step_duration),
    }

    for plane in ("xy", "xz", "yz"):
        det_name = f"nearfield_{plane}"
        if det_name in out.detector_states:
            result[f"nearfield_{plane}_raw"] = np.asarray(
                out.detector_states[det_name]["phasor"]
            )

    return result



# -----------------------------------------------------------------------------
# Near-field export helpers
# -----------------------------------------------------------------------------

def normalize_nearfield_shape(
    arr: np.ndarray,
    ncomp: int,
) -> np.ndarray:
    """
    Normalize a FDTDX plane phasor output to shape (ncomp, n1, n2).

    Singleton frequency and singleton plane-thickness axes are removed first.
    Component axis may appear first or last depending on the FDTDX wheel build.
    """
    a = np.asarray(arr)
    a = np.squeeze(a)

    if ncomp == 1 and a.ndim == 2:
        return a[None, ...]

    if a.ndim == 3:
        if a.shape[0] == ncomp:
            return a
        if a.shape[-1] == ncomp:
            return np.moveaxis(a, -1, 0)

    raise RuntimeError(
        f"Unexpected near-field phasor shape: original={arr.shape}, "
        f"squeezed={a.shape}, ncomp={ncomp}"
    )


def _plane_extent_um(
    plane: str,
    *,
    pitch_nm: float,
    top_space_nm: float,
    height_nm: float,
    substrate_thickness_nm: float,
):
    lateral_um = 3.0 * pitch_nm / 1000.0

    if plane == "xy":
        return (
            [-0.5 * lateral_um, +0.5 * lateral_um,
             -0.5 * lateral_um, +0.5 * lateral_um],
            "x [um]",
            "y [um]",
        )

    # Coordinate convention for z plots:
    # z=0 is the substrate top / pillar bottom interface.
    # +z points upward into the pillar/fill region.
    # -z points downward into the substrate.
    z_min_um = -substrate_thickness_nm / 1000.0
    z_max_um = (height_nm + top_space_nm) / 1000.0

    if plane == "xz":
        return (
            [-0.5 * lateral_um, +0.5 * lateral_um,
             z_min_um, z_max_um],
            "x [um]",
            "z [um]",
        )

    if plane == "yz":
        return (
            [-0.5 * lateral_um, +0.5 * lateral_um,
             z_min_um, z_max_um],
            "y [um]",
            "z [um]",
        )

    raise ValueError(f"Unsupported near-field plane: {plane}")


def save_nearfield_plane_outputs(
    nearfield_raw: np.ndarray,
    *,
    plane: str,
    components: Sequence[str],
    patch_dir: Path,
    pitch_nm: float,
    top_space_nm: float,
    height_nm: float,
    substrate_thickness_nm: float,
    reference_raw: np.ndarray | None = None,
    reference_scalar: complex | None = None,
    normalization: str = "none",
    reference_floor_frac: float = 1e-3,
):
    """
    Save one FDTDX frequency-domain near-field plane.

    Storage convention is already comparison-ready:
      XY -> [y,x]
      XZ -> [z,x]
      YZ -> [z,y]

    Raw fields are always saved.

    If normalization == "reference-ex", every structured-patch component is
    divided by the bare-stack Ex field at the same pixel:

        E_norm_component = E_component / Ex_reference

    This mirrors the Meep aligned writer. We deliberately use Ex_reference as
    the common denominator for Ex/Ey/Ez because bare-reference Ey/Ez are
    ideally near zero for normally incident Ex polarization.
    """
    patch_dir.mkdir(parents=True, exist_ok=True)

    plane = str(plane).lower()
    fields = normalize_nearfield_shape(
        nearfield_raw,
        ncomp=len(components),
    )

    extent_um, xlabel, ylabel = _plane_extent_um(
        plane,
        pitch_nm=pitch_nm,
        top_space_nm=top_space_nm,
        height_nm=height_nm,
        substrate_thickness_nm=substrate_thickness_nm,
    )

    storage_order = {"xy": "yx", "xz": "zx", "yz": "zy"}[plane]

    payload = {
        "plane": np.asarray(plane),
        "components": np.asarray(list(components)),
        "extent_um": np.asarray(extent_um, dtype=float),
        "storage_order": np.asarray(storage_order),
        "orientation_note": np.asarray(
            "comparison-ready image order; no additional transpose required"
        ),
    }

    # ------------------------------------------------------------------
    # Raw fields
    # ------------------------------------------------------------------
    for i, comp in enumerate(components):
        f = np.asarray(fields[i])

        payload[f"{comp}_complex"] = f
        payload[f"{comp}_real"] = np.real(f)
        payload[f"{comp}_imag"] = np.imag(f)
        payload[f"{comp}_abs"] = np.abs(f)
        payload[f"{comp}_phase_deg"] = np.degrees(np.angle(f))

        plots = [
            ("abs", np.abs(f), f"{plane.upper()} |{comp}|"),
            ("phase_deg", np.degrees(np.angle(f)),
             f"{plane.upper()} phase({comp}) [deg]"),
            ("real", np.real(f), f"{plane.upper()} Re({comp})"),
        ]

        for suffix, data, title in plots:
            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.imshow(
                data,
                origin="lower",
                extent=extent_um,
                aspect="auto" if plane in ("xz", "yz") else "equal",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            if plane in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                patch_dir / f"{plane}_{comp}_{suffix}.png",
                dpi=180,
            )
            plt.close(fig)

    if all(c in components for c in ("Ex", "Ey", "Ez")):
        index = {c: components.index(c) for c in components}
        eabs = np.sqrt(
            np.abs(fields[index["Ex"]]) ** 2
            + np.abs(fields[index["Ey"]]) ** 2
            + np.abs(fields[index["Ez"]]) ** 2
        )
        payload["E_total_abs"] = eabs

        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        im = ax.imshow(
            eabs,
            origin="lower",
            extent=extent_um,
            aspect="auto" if plane in ("xz", "yz") else "equal",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{plane.upper()} |E|")
        if plane in ("xz", "yz"):
            ax.axhline(0.0, linestyle="--", linewidth=1.0)
            ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(
            patch_dir / f"{plane}_E_total_abs.png",
            dpi=180,
        )
        plt.close(fig)

    # ------------------------------------------------------------------
    # Optional pointwise reference normalization
    # ------------------------------------------------------------------
    if normalization == "reference-scalar":
        if reference_scalar is None:
            raise RuntimeError(
                f"{plane}: reference-scalar normalization requested but "
                "reference_scalar is None."
            )

        reference_scalar = complex(reference_scalar)
        if abs(reference_scalar) < 1e-30:
            raise RuntimeError(f"{plane}: reference scalar magnitude is too small.")

        payload["normalization"] = np.asarray("reference-scalar")
        payload["reference_scalar_real"] = np.asarray(reference_scalar.real)
        payload["reference_scalar_imag"] = np.asarray(reference_scalar.imag)
        payload["reference_scalar_abs"] = np.asarray(abs(reference_scalar))
        payload["reference_scalar_phase_deg"] = np.asarray(
            np.angle(reference_scalar, deg=True)
        )

        normalized = {}
        for i, comp in enumerate(components):
            f = np.asarray(fields[i])
            n = f / reference_scalar
            normalized[comp] = n

            payload[f"{comp}_normalized_complex"] = n
            payload[f"{comp}_normalized_abs"] = np.abs(n)
            payload[f"{comp}_normalized_phase_deg"] = np.degrees(np.angle(n))

            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.imshow(
                np.abs(n),
                origin="lower",
                extent=extent_um,
                aspect="auto" if plane in ("xz", "yz") else "equal",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{plane.upper()} |{comp} / Ex_ref_scalar|")
            if plane in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                patch_dir / f"{plane}_{comp}_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

        if all(c in normalized for c in ("Ex", "Ey", "Ez")):
            eabsn = np.sqrt(
                np.abs(normalized["Ex"]) ** 2
                + np.abs(normalized["Ey"]) ** 2
                + np.abs(normalized["Ez"]) ** 2
            )
            payload["E_total_normalized_abs"] = eabsn

            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.imshow(
                eabsn,
                origin="lower",
                extent=extent_um,
                aspect="auto" if plane in ("xz", "yz") else "equal",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{plane.upper()} |E / Ex_ref_scalar|")
            if plane in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                patch_dir / f"{plane}_E_total_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

    elif normalization == "reference-ex":
        if reference_raw is None:
            raise RuntimeError(
                f"{plane}: reference-ex normalization requested but "
                "reference_raw is None."
            )

        ref_fields = normalize_nearfield_shape(
            reference_raw,
            ncomp=len(components),
        )
        ref_index = {c: i for i, c in enumerate(components)}
        if "Ex" not in ref_index:
            raise RuntimeError(
                "reference-ex normalization requires Ex in --nearfield-components."
            )

        ref_ex = np.asarray(ref_fields[ref_index["Ex"]])

        if ref_ex.shape != np.asarray(fields[0]).shape:
            raise RuntimeError(
                f"{plane}: reference/structured near-field shape mismatch: "
                f"reference={ref_ex.shape}, structured={np.asarray(fields[0]).shape}"
            )

        ref_peak = float(np.max(np.abs(ref_ex)))
        floor = max(reference_floor_frac * ref_peak, 1e-30)
        valid = np.abs(ref_ex) >= floor

        payload["reference_Ex_complex"] = ref_ex
        payload["reference_Ex_abs"] = np.abs(ref_ex)
        payload["reference_valid_mask"] = valid
        payload["reference_floor_abs"] = np.asarray(floor)
        payload["normalization"] = np.asarray("reference-ex")

        normalized = {}
        for i, comp in enumerate(components):
            f = np.asarray(fields[i])
            n = np.full(f.shape, np.nan + 1j * np.nan, dtype=np.complex128)
            n[valid] = f[valid] / ref_ex[valid]
            normalized[comp] = n

            payload[f"{comp}_normalized_complex"] = n
            payload[f"{comp}_normalized_abs"] = np.abs(n)
            payload[f"{comp}_normalized_phase_deg"] = np.degrees(np.angle(n))

            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.imshow(
                np.abs(n),
                origin="lower",
                extent=extent_um,
                aspect="auto" if plane in ("xz", "yz") else "equal",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{plane.upper()} |{comp} / Ex_ref|")
            if plane in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                patch_dir / f"{plane}_{comp}_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

        if all(c in normalized for c in ("Ex", "Ey", "Ez")):
            eabsn = np.sqrt(
                np.abs(normalized["Ex"]) ** 2
                + np.abs(normalized["Ey"]) ** 2
                + np.abs(normalized["Ez"]) ** 2
            )
            payload["E_total_normalized_abs"] = eabsn

            fig, ax = plt.subplots(figsize=(6.4, 5.4))
            im = ax.imshow(
                eabsn,
                origin="lower",
                extent=extent_um,
                aspect="auto" if plane in ("xz", "yz") else "equal",
            )
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{plane.upper()} |E / Ex_ref|")
            if plane in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(height_nm / 1000.0, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                patch_dir / f"{plane}_E_total_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)
    else:
        payload["normalization"] = np.asarray("none")

    np.savez_compressed(
        patch_dir / f"nearfield_{plane}.npz",
        **payload,
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Validate 3x3 near-field coupling with GPU FDTDX."
    )

    p.add_argument("--patch-csv", type=Path, required=True)
    p.add_argument("--lut-csv", type=Path, required=True)
    p.add_argument("--num-patches", type=int, default=3)

    p.add_argument("--wavelength-nm", type=float, default=1310.0)
    p.add_argument("--pitch-nm", type=float, default=650.0)
    p.add_argument("--height-nm", type=float, default=900.0)

    p.add_argument("--n-pillar", type=float, default=3.58)
    p.add_argument("--n-fill", type=float, default=1.50)
    p.add_argument("--n-substrate", type=float, default=1.47)

    p.add_argument(
        "--grid-nm",
        type=float,
        default=20.0,
        help="Uniform Yee-grid spacing. Start with 20-30 nm; converge later.",
    )
    p.add_argument(
        "--sim-time-fs",
        type=float,
        default=120.0,
        help="Total FDTD time.",
    )
    p.add_argument("--pml-cells", type=int, default=10)

    p.add_argument(
        "--top-space-nm",
        type=float,
        default=900.0,
        help="Fill-medium space above pillar top.",
    )
    p.add_argument(
        "--substrate-thickness-nm",
        type=float,
        default=900.0,
        help="Explicit substrate thickness before bottom PML.",
    )
    p.add_argument(
        "--detector-depth-nm",
        type=float,
        default=300.0,
        help="Detector distance below substrate top interface.",
    )
    p.add_argument(
        "--source-gap-nm",
        type=float,
        default=300.0,
        help="Source distance below top edge of simulation volume.",
    )

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-jit", action="store_true")

    p.add_argument(
        "--save-nearfield",
        action="store_true",
        help="Save frequency-domain XY near-field maps for structured patches.",
    )
    p.add_argument(
        "--nearfield-depth-nm",
        type=float,
        default=100.0,
        help="XY near-field plane depth below the substrate top interface.",
    )
    p.add_argument(
        "--nearfield-components",
        type=str,
        default="Ex",
        help=(
            "Comma-separated components, e.g. Ex or Ex,Ey,Ez. "
            "Start with Ex to minimize GPU memory."
        ),
    )
    p.add_argument(
        "--nearfield-planes",
        type=str,
        default="xy",
        help=(
            "Comma-separated near-field planes: xy,xz,yz. "
            "Example: --nearfield-planes xy,xz,yz"
        ),
    )
    p.add_argument(
        "--nearfield-reference-normalization",
        choices=["none", "reference-ex", "reference-scalar"],
        default="reference-scalar",
        help=(
            "Optional near-field normalization. 'reference-scalar' divides every "
            "structured-patch component by one complex bare-reference Ex scalar. "
            "'reference-ex' retains the pointwise option. Raw fields are always saved."
        ),
    )
    p.add_argument(
        "--nearfield-reference-floor-frac",
        type=float,
        default=1e-3,
        help=(
            "For reference-ex normalization, mask pixels where |Ex_ref| is below "
            "this fraction of max(|Ex_ref|) on that plane."
        ),
    )

    p.add_argument("--output-dir", type=Path, default=Path("validation_3x3_fdtdx"))

    return p.parse_args()


def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.num_patches < 1:
        raise ValueError("--num-patches must be >= 1")
    if args.detector_depth_nm <= 0 or args.detector_depth_nm >= args.substrate_thickness_nm:
        raise ValueError(
            "--detector-depth-nm must be > 0 and smaller than --substrate-thickness-nm"
        )
    if args.source_gap_nm <= 0 or args.source_gap_nm >= args.top_space_nm:
        raise ValueError(
            "--source-gap-nm must be > 0 and smaller than --top-space-nm"
        )

    nearfield_components = tuple(
        c.strip()
        for c in args.nearfield_components.split(",")
        if c.strip()
    )
    allowed_components = {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"}
    bad_components = [
        c for c in nearfield_components
        if c not in allowed_components
    ]
    if bad_components:
        raise ValueError(
            f"Unsupported near-field components: {bad_components}"
        )

    nearfield_planes = tuple(
        p.strip().lower()
        for p in args.nearfield_planes.split(",")
        if p.strip()
    )
    allowed_planes = {"xy", "xz", "yz"}
    bad_planes = [p for p in nearfield_planes if p not in allowed_planes]
    if bad_planes:
        raise ValueError(
            f"Unsupported near-field planes: {bad_planes}. "
            "Allowed: xy,xz,yz"
        )

    if args.save_nearfield:
        if not nearfield_components:
            raise ValueError("--nearfield-components cannot be empty")
        if not nearfield_planes:
            raise ValueError("--nearfield-planes cannot be empty")
        if not (0.0 <= args.nearfield_reference_floor_frac < 1.0):
            raise ValueError("--nearfield-reference-floor-frac must be in [0,1).")
        if (
            args.nearfield_reference_normalization == "reference-ex"
            and "Ex" not in nearfield_components
        ):
            raise ValueError(
                "--nearfield-reference-normalization reference-ex requires "
                "Ex in --nearfield-components."
            )
        if not (
            0.0
            < args.nearfield_depth_nm
            < args.substrate_thickness_nm
        ):
            raise ValueError(
                "--nearfield-depth-nm must be > 0 and smaller than "
                "--substrate-thickness-nm"
            )

    # Imports are intentionally delayed so --help works even before FDTDX is installed.
    jax, jnp, fdtdx, fdtdx_version = import_fdtdx()

    print("=" * 80)
    print("3x3 NEAR-FIELD COUPLING VALIDATION WITH FDTDX")
    print("=" * 80)
    print_devices(jax)
    print(f"[JAX preallocate] {os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}")
    print(f"[JAX allocator]   {os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR')}")

    print(f"\n[fdtdx version] {fdtdx_version}")
    print(f"[patch CSV]     {args.patch_csv}")
    print(f"[LUT CSV]       {args.lut_csv}")
    print(f"[wavelength]    {args.wavelength_nm:.3f} nm")
    print(f"[pitch]         {args.pitch_nm:.3f} nm")
    print(f"[pillar height] {args.height_nm:.3f} nm")
    print(f"[indices]       pillar={args.n_pillar:.5f}, fill={args.n_fill:.5f}, substrate={args.n_substrate:.5f}")
    print(f"[grid]          {args.grid_nm:.3f} nm")
    print(f"[sim time]      {args.sim_time_fs:.3f} fs")
    if args.save_nearfield:
        print(
            f"[near field]    depth={args.nearfield_depth_nm:.3f} nm, "
            f"components={','.join(nearfield_components)}, "
            f"planes={','.join(nearfield_planes)}, "
            f"normalization={args.nearfield_reference_normalization}"
        )

    patch_df, patch_cols = load_patches(args.patch_csv, args.num_patches)
    lut_interp, lut_range = prepare_lut(
        args.lut_csv,
        wavelength_nm=args.wavelength_nm,
    )
    print(f"[patch columns]  {patch_cols}")
    print(f"[LUT D range]    {lut_range[0]:.3f} .. {lut_range[1]:.3f} nm")

    print("\n" + "=" * 80)
    print("GEOMETRY VERIFICATION -- BEFORE FDTD")
    print("=" * 80)
    for k, (_, row) in enumerate(patch_df.iterrows()):
        patch_verify = row[patch_cols].to_numpy(dtype=float).reshape(3, 3)
        label = str(row.get("validation_type", f"patch_{k:03d}"))
        print(f"\n[patch {k}] {label}")
        print(np.array2string(patch_verify, precision=6, suppress_small=True))
        print(f"signature : {row['computed_patch_signature']}")
        print(f"sha256    : {row['geometry_checksum']}")

    print("\n[geometry verification] PASS")
    print("No FDTD has been launched before this point.")

    common = dict(
        fdtdx=fdtdx,
        jax=jax,
        jnp=jnp,
        wavelength_nm=args.wavelength_nm,
        pitch_nm=args.pitch_nm,
        height_nm=args.height_nm,
        n_pillar=args.n_pillar,
        n_fill=args.n_fill,
        n_substrate=args.n_substrate,
        grid_nm=args.grid_nm,
        sim_time_fs=args.sim_time_fs,
        top_space_nm=args.top_space_nm,
        substrate_thickness_nm=args.substrate_thickness_nm,
        detector_depth_nm=args.detector_depth_nm,
        source_gap_nm=args.source_gap_nm,
        pml_cells=args.pml_cells,
    )

    # -------------------------------------------------------------------------
    # Reference simulation
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("[reference] bare fill/substrate interface")
    print("-" * 80)

    ref_objects, ref_arrays, ref_params, ref_config, ref_key = build_scene(
        diameters_nm=None,
        seed=args.seed,
        save_nearfield=args.save_nearfield,
        nearfield_depth_nm=args.nearfield_depth_nm,
        nearfield_components=nearfield_components,
        nearfield_planes=nearfield_planes,
        **common,
    )

    print(f"[reference] time steps = {ref_config.time_steps_total}")
    ref = run_scene(
        fdtdx=fdtdx,
        jax=jax,
        objects=ref_objects,
        arrays=ref_arrays,
        params=ref_params,
        config=ref_config,
        key=ref_key,
        jit=not args.no_jit,
    )

    ref_center = ref["center_raw"]
    ref_super = ref["supercell_raw"]

    reference_nearfields = {}
    if args.save_nearfield:
        ref_nf_root = args.output_dir / "nearfield_reference"
        for plane in nearfield_planes:
            key_nf = f"nearfield_{plane}_raw"
            if key_nf not in ref:
                raise RuntimeError(
                    f"Reference run did not return requested near-field plane: {plane}"
                )

            reference_nearfields[plane] = ref[key_nf]

            # Bare reference is saved RAW only. It cannot normalize itself.
            save_nearfield_plane_outputs(
                ref[key_nf],
                plane=plane,
                components=nearfield_components,
                patch_dir=ref_nf_root / plane,
                pitch_nm=args.pitch_nm,
                top_space_nm=args.top_space_nm,
                height_nm=args.height_nm,
                substrate_thickness_nm=args.substrate_thickness_nm,
                reference_raw=None,
                reference_scalar=None,
                normalization="none",
                reference_floor_frac=args.nearfield_reference_floor_frac,
            )

        print(
            f"[reference near-field] saved raw planes to {ref_nf_root}; "
            "requested normalization is applied only to structured patches."
        )

    print(
        f"[reference center]    |E|={abs(ref_center):.6e}, "
        f"phase={phase_deg(ref_center):+.3f} deg"
    )
    print(
        f"[reference supercell] |E|={abs(ref_super):.6e}, "
        f"phase={phase_deg(ref_super):+.3f} deg"
    )
    print(
        f"[reference timing] compile={ref['compile_s']:.3f} s, "
        f"run={ref['run_s']:.3f} s"
    )

    if abs(ref_center) < 1e-12 or abs(ref_super) < 1e-12:
        raise RuntimeError(
            "Reference field is nearly zero. Increase simulation time or inspect source/detector placement."
        )

    # -------------------------------------------------------------------------
    # Structured patches
    # -------------------------------------------------------------------------
    rows = []

    for k, (_, row) in enumerate(patch_df.iterrows()):
        patch = row[patch_cols].to_numpy(dtype=float).reshape(3, 3)
        center_d = float(patch[1, 1])
        t_lut = lut_interp(center_d)

        print("\n" + "-" * 80)
        print(f"[patch {k}]")
        print("-" * 80)
        print(np.array2string(patch, precision=3, suppress_small=True))
        print(f"center diameter = {center_d:.3f} nm")
        print(
            f"LUT             : |t|={abs(t_lut):.6f}, "
            f"phase={phase_deg(t_lut):+.3f} deg"
        )

        objects, arrays, params, config, key = build_scene(
            diameters_nm=patch,
            seed=args.seed + 1000 + k,
            save_nearfield=args.save_nearfield,
            nearfield_depth_nm=args.nearfield_depth_nm,
            nearfield_components=nearfield_components,
            nearfield_planes=nearfield_planes,
            **common,
        )

        out = run_scene(
            fdtdx=fdtdx,
            jax=jax,
            objects=objects,
            arrays=arrays,
            params=params,
            config=config,
            key=key,
            jit=not args.no_jit,
        )

        t_center = out["center_raw"] / ref_center
        t_super = out["supercell_raw"] / ref_super

        if args.save_nearfield:
            safe_label = re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                str(row.get("validation_type", f"patch_{k:03d}")),
            )
            nf_dir = (
                args.output_dir
                / "nearfield"
                / f"patch_{k:03d}_{safe_label}"
            )

            saved_planes = []
            for plane in nearfield_planes:
                key_nf = f"nearfield_{plane}_raw"
                if key_nf not in out:
                    continue

                save_nearfield_plane_outputs(
                    out[key_nf],
                    plane=plane,
                    components=nearfield_components,
                    patch_dir=nf_dir,
                    pitch_nm=args.pitch_nm,
                    top_space_nm=args.top_space_nm,
                    height_nm=args.height_nm,
                    substrate_thickness_nm=args.substrate_thickness_nm,
                    reference_raw=reference_nearfields.get(plane),
                    reference_scalar=ref_center,
                    normalization=args.nearfield_reference_normalization,
                    reference_floor_frac=args.nearfield_reference_floor_frac,
                )
                saved_planes.append(plane)

            print(
                f"[near-field] saved: {nf_dir} "
                f"(planes={','.join(saved_planes)})"
            )

        amp_err = abs(t_center) - abs(t_lut)
        phase_err = float(wrap_phase_deg(phase_deg(t_center) - phase_deg(t_lut)))
        complex_err = abs(t_center - t_lut)

        print(
            f"FDTDX center    : |t|={abs(t_center):.6f}, "
            f"phase={phase_deg(t_center):+.3f} deg"
        )
        print(
            f"FDTDX supercell : |t|={abs(t_super):.6f}, "
            f"phase={phase_deg(t_super):+.3f} deg"
        )
        print(
            f"center - LUT    : d|t|={amp_err:+.6f}, "
            f"dphase={phase_err:+.3f} deg, "
            f"|dt_complex|={complex_err:.6e}"
        )
        print(
            f"[timing] compile={out['compile_s']:.3f} s, "
            f"run={out['run_s']:.3f} s"
        )

        result = {
            "patch_index": k,
            "validation_type": str(row.get("validation_type", f"patch_{k:03d}")),
            "center_diameter_nm": center_d,
            "computed_patch_signature": str(row["computed_patch_signature"]),
            "geometry_checksum": str(row["geometry_checksum"]),

            "lut_real": np.real(t_lut),
            "lut_imag": np.imag(t_lut),
            "lut_amp": abs(t_lut),
            "lut_phase_deg": phase_deg(t_lut),

            "fdtdx_center_real": np.real(t_center),
            "fdtdx_center_imag": np.imag(t_center),
            "fdtdx_center_amp": abs(t_center),
            "fdtdx_center_phase_deg": phase_deg(t_center),

            "fdtdx_supercell_real": np.real(t_super),
            "fdtdx_supercell_imag": np.imag(t_super),
            "fdtdx_supercell_amp": abs(t_super),
            "fdtdx_supercell_phase_deg": phase_deg(t_super),

            "center_minus_lut_amp": amp_err,
            "center_minus_lut_phase_deg": phase_err,
            "center_minus_lut_complex_abs": complex_err,

            "compile_s": out["compile_s"],
            "run_s": out["run_s"],
            "time_steps": out["time_steps"],
        }

        for iy in range(3):
            for ix in range(3):
                result[f"d{iy}{ix}_nm"] = float(patch[iy, ix])

        rows.append(result)

    result_df = pd.DataFrame(rows)
    csv_out = args.output_dir / "validate_3x3_fdtdx_results.csv"
    result_df.to_csv(csv_out, index=False)

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    amp_mae = float(np.mean(np.abs(result_df["center_minus_lut_amp"])))
    phase_mae = float(np.mean(np.abs(result_df["center_minus_lut_phase_deg"])))
    complex_mae = float(np.mean(result_df["center_minus_lut_complex_abs"]))

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"patches                         : {len(result_df)}")
    print(f"mean | amplitude error |        : {amp_mae:.6e}")
    print(f"mean | wrapped phase error |    : {phase_mae:.6f} deg")
    print(f"mean | complex t error |        : {complex_mae:.6e}")
    print(f"saved                           : {csv_out}")

    metadata = {
        "fdtdx_version": fdtdx_version,
        "jax_devices": [str(x) for x in jax.devices()],
        "patch_csv": str(args.patch_csv),
        "lut_csv": str(args.lut_csv),
        "num_patches": int(len(result_df)),
        "wavelength_nm": args.wavelength_nm,
        "pitch_nm": args.pitch_nm,
        "height_nm": args.height_nm,
        "n_pillar": args.n_pillar,
        "n_fill": args.n_fill,
        "n_substrate": args.n_substrate,
        "grid_nm": args.grid_nm,
        "sim_time_fs": args.sim_time_fs,
        "pml_cells": args.pml_cells,
        "top_space_nm": args.top_space_nm,
        "substrate_thickness_nm": args.substrate_thickness_nm,
        "detector_depth_nm": args.detector_depth_nm,
        "source_gap_nm": args.source_gap_nm,
        "save_nearfield": bool(args.save_nearfield),
        "nearfield_depth_nm": args.nearfield_depth_nm,
        "nearfield_components": list(nearfield_components),
        "nearfield_planes": list(nearfield_planes),
        "nearfield_reference_normalization": args.nearfield_reference_normalization,
        "nearfield_reference_floor_frac": args.nearfield_reference_floor_frac,
        "nearfield_reference_scalar_definition": (
            "bare-reference central one-pitch complex Ex average at the detector plane"
        ),
        "nearfield_reference_scalar_real": float(ref_center.real),
        "nearfield_reference_scalar_imag": float(ref_center.imag),
        "nearfield_storage_order": {
            "xy": "[y,x]",
            "xz": "[z,x]",
            "yz": "[z,y]",
        },
        "reference_nearfield_saved_raw_only": bool(args.save_nearfield),
        "geometry_verification": {
            "patch_columns": list(patch_cols),
            "strict_column_detection": True,
            "input_patch_signature_verified": bool(
                "patch_signature" in patch_df.columns
            ),
            "patches": [
                {
                    "patch_index": int(k),
                    "validation_type": str(
                        row.get("validation_type", f"patch_{k:03d}")
                    ),
                    "computed_patch_signature": str(
                        row["computed_patch_signature"]
                    ),
                    "geometry_checksum_sha256": str(
                        row["geometry_checksum"]
                    ),
                    "diameters_nm": row[patch_cols].to_numpy(
                        dtype=float
                    ).reshape(3, 3).tolist(),
                }
                for k, (_, row) in enumerate(patch_df.iterrows())
            ],
        },
        "reference_center_raw": {
            "real": float(np.real(ref_center)),
            "imag": float(np.imag(ref_center)),
        },
        "reference_supercell_raw": {
            "real": float(np.real(ref_super)),
            "imag": float(np.imag(ref_super)),
        },
        "summary": {
            "mean_abs_amplitude_error": amp_mae,
            "mean_abs_wrapped_phase_error_deg": phase_mae,
            "mean_abs_complex_error": complex_mae,
        },
    }

    json_out = args.output_dir / "validate_3x3_fdtdx_metadata.json"
    json_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved                           : {json_out}")

    print("\nRecommended next checks:")
    print("  0. Keep FDTDX pinned to 0.6.2 for this script (API-specific).")
    print("  1. Repeat with --grid-nm 25, 20, 15 and check convergence.")
    print("  2. Repeat with longer --sim-time-fs if phase is unstable.")
    print("  3. Compare the same patches against validate_3x3_meep.py.")
    print("  4. Only after cross-solver agreement, scale to GPU dataset generation.")


if __name__ == "__main__":
    main()
