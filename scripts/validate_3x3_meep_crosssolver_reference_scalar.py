#!/usr/bin/env python3
"""
validate_3x3_meep.py

Compare independent-pillar LUT prediction with full-wave coupled Meep
for 3-5 representative heterogeneous 3x3 patches.

Coupled-model definition
------------------------
- x/y: periodic 3x3 heterogeneous supercell
- z: PML
- source: normally incident Ex-polarized plane wave
- readout: complex Ex averaged only over the CENTRAL 1x1 unit-cell area
- normalization: identical reference stack without pillars

Independent model
-----------------
t_independent = t_LUT(D_center)

This is a controlled first benchmark. It is NOT yet a finite 3x3 patch
embedded in the full metalens.

Near-field storage convention
-----------------------------
When --save-nearfield is enabled, NPZ arrays are stored in the same image-order
convention as the FDTDX near-field writer:
    XY -> [y,x]
    XZ -> [z,x]
    YZ -> [z,y]
Each NPZ also stores plane, components, extent_um and storage_order.

Raw complex fields are always preserved. With the default
--nearfield-reference-normalization reference-ex, additional normalized fields
are stored as E_component / Ex_bare_reference at the same pixel.

Cross-solver patch policy
-------------------------
If the input patch CSV already contains a ``validation_type`` column
(e.g. ``cross_solver_patches.csv``), the script uses the first
``--num-patches`` rows EXACTLY as supplied and preserves their order.
It does not re-select representative patches. This guarantees that Meep
and FDTDX can run identical 3x3 geometries for cross-solver validation.

Example
-------
python validate_3x3_meep.py \
    --patch-csv analysis_3x3/representative_3x3.csv \
    --lut-csv data/meent_lut.csv \
    --num-patches 5 \
    --wavelength-nm 1310 \
    --resolution 40 \
    --output-dir validation_3x3_meep

MPI:
mpirun -np 8 python validate_3x3_meep.py ...
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import meep as mp
except ImportError as exc:
    raise SystemExit(
        "Meep is not installed in this Python environment. "
        "Activate your Meep environment first."
    ) from exc


PATCH_COLUMNS = [
    "d_m1_m1_nm", "d_m1_0_nm", "d_m1_p1_nm",
    "d_0_m1_nm",  "d_0_0_nm",  "d_0_p1_nm",
    "d_p1_m1_nm", "d_p1_0_nm", "d_p1_p1_nm",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Validate 3x3 near-field coupling with Meep."
    )
    p.add_argument("--patch-csv", required=True)
    p.add_argument("--lut-csv", required=True)
    p.add_argument("--output-dir", default="validation_3x3_meep")
    p.add_argument("--num-patches", type=int, default=5, choices=[3, 4, 5])

    p.add_argument("--wavelength-nm", type=float, default=1310.0)
    p.add_argument("--pitch-nm", type=float, default=650.0)
    p.add_argument("--height-nm", type=float, default=900.0)

    p.add_argument("--n-pillar", type=float, default=3.58)
    p.add_argument("--n-fill", type=float, default=1.50)
    p.add_argument("--n-substrate", type=float, default=1.47)

    p.add_argument("--resolution", type=int, default=40)
    p.add_argument("--pml-um", type=float, default=1.0)
    p.add_argument("--source-gap-um", type=float, default=0.8)
    p.add_argument("--monitor-depth-um", type=float, default=0.6)
    p.add_argument("--substrate-buffer-um", type=float, default=1.2)
    p.add_argument("--top-buffer-um", type=float, default=1.2)
    p.add_argument("--source-fwidth-frac", type=float, default=0.10)
    p.add_argument("--decay-by", type=float, default=1e-8)
    p.add_argument("--decay-time", type=float, default=50.0)

    # Near-field diagnostics
    p.add_argument(
        "--save-nearfield",
        action="store_true",
        help="Save complex DFT near-field maps (PNG + NPZ) for each selected patch.",
    )
    p.add_argument(
        "--nearfield-depth-um",
        type=float,
        default=0.10,
        help="XY near-field plane depth below the substrate top interface.",
    )
    p.add_argument(
        "--nearfield-components",
        type=str,
        default="Ex,Ey,Ez",
        help="Comma-separated field components to save: Ex,Ey,Ez,Hx,Hy,Hz.",
    )
    p.add_argument(
        "--nearfield-planes",
        type=str,
        default="xy,xz,yz",
        help="Comma-separated near-field planes to save: xy,xz,yz.",
    )
    p.add_argument(
        "--nearfield-reference-normalization",
        choices=["none", "reference-ex", "reference-scalar"],
        default="reference-scalar",
        help=(
            "Optional near-field normalization. 'reference-scalar' divides every "
            "saved component by one complex bare-reference Ex scalar. "
            "'reference-ex' retains the older pointwise normalization. "
            "Raw aligned fields are always saved as well."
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
    return p.parse_args()


def master_print(*args, **kwargs):
    if mp.am_master():
        print(*args, **kwargs)


def require_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def wrap_phase_deg(x):
    return (x + 180.0) % 360.0 - 180.0


def complex_metrics(t: complex) -> Tuple[float, float]:
    return abs(t), math.degrees(math.atan2(t.imag, t.real))


def load_lut_complex(lut_csv: str, wavelength_nm: float):
    """Load a complex-transmission LUT with robust column-name support."""
    df = pd.read_csv(lut_csv)

    master_print("[LUT columns]", list(df.columns))

    # ------------------------------------------------------------
    # Diameter column
    # ------------------------------------------------------------
    dcol = next(
        (c for c in ["diameter_nm", "diameter", "D_nm"] if c in df.columns),
        None,
    )
    if dcol is None:
        raise ValueError(
            "Cannot find LUT diameter column. "
            "Expected diameter_nm, diameter, or D_nm.\n"
            f"Available columns: {list(df.columns)}"
        )

    # ------------------------------------------------------------
    # Wavelength column
    # ------------------------------------------------------------
    wcol = next(
        (c for c in ["wavelength_nm", "wavelength", "lambda_nm"]
         if c in df.columns),
        None,
    )

    chosen_wavelength = float(wavelength_nm)
    if wcol is not None:
        waves = np.sort(df[wcol].dropna().astype(float).unique())
        if waves.size == 0:
            raise ValueError(f"LUT wavelength column '{wcol}' contains no valid values.")

        chosen_wavelength = float(
            waves[np.argmin(np.abs(waves - wavelength_nm))]
        )
        df = df[
            np.isclose(
                df[wcol].astype(float),
                chosen_wavelength,
                atol=1e-9,
                rtol=0.0,
            )
        ].copy()

    # ------------------------------------------------------------
    # Complex transmission
    # ------------------------------------------------------------
    # Primary meent / RCWA format used by this metalens project.
    if {"tx_real", "tx_imag"}.issubset(df.columns):
        t = (
            df["tx_real"].to_numpy(float)
            + 1j * df["tx_imag"].to_numpy(float)
        )
        lut_format = "tx_real + i*tx_imag"

    elif {"t_real", "t_imag"}.issubset(df.columns):
        t = (
            df["t_real"].to_numpy(float)
            + 1j * df["t_imag"].to_numpy(float)
        )
        lut_format = "t_real + i*t_imag"

    elif {"real_t", "imag_t"}.issubset(df.columns):
        t = (
            df["real_t"].to_numpy(float)
            + 1j * df["imag_t"].to_numpy(float)
        )
        lut_format = "real_t + i*imag_t"

    elif {"amplitude", "phase_deg"}.issubset(df.columns):
        amp = df["amplitude"].to_numpy(float)
        phi = np.deg2rad(df["phase_deg"].to_numpy(float))
        t = amp * np.exp(1j * phi)
        lut_format = "amplitude + phase_deg"

    elif {"amp", "phase_deg"}.issubset(df.columns):
        amp = df["amp"].to_numpy(float)
        phi = np.deg2rad(df["phase_deg"].to_numpy(float))
        t = amp * np.exp(1j * phi)
        lut_format = "amp + phase_deg"

    elif {"amplitude", "phase_rad"}.issubset(df.columns):
        amp = df["amplitude"].to_numpy(float)
        phi = df["phase_rad"].to_numpy(float)
        t = amp * np.exp(1j * phi)
        lut_format = "amplitude + phase_rad"

    elif {"amp", "phase_rad"}.issubset(df.columns):
        amp = df["amp"].to_numpy(float)
        phi = df["phase_rad"].to_numpy(float)
        t = amp * np.exp(1j * phi)
        lut_format = "amp + phase_rad"

    else:
        raise ValueError(
            "Unsupported LUT format.\n"
            f"Available columns: {list(df.columns)}\n"
            "Supported complex transmission formats include:\n"
            "  tx_real, tx_imag\n"
            "  t_real, t_imag\n"
            "  real_t, imag_t\n"
            "  amplitude, phase_deg\n"
            "  amp, phase_deg\n"
            "  amplitude, phase_rad\n"
            "  amp, phase_rad"
        )

    # ------------------------------------------------------------
    # Clean and sort
    # ------------------------------------------------------------
    d = df[dcol].to_numpy(float)
    good = np.isfinite(d) & np.isfinite(t.real) & np.isfinite(t.imag)
    d = d[good]
    t = t[good]

    if d.size == 0:
        raise ValueError(
            f"No valid LUT samples remain at wavelength "
            f"{chosen_wavelength:.3f} nm."
        )

    order = np.argsort(d)
    d = d[order]
    t = t[order]

    master_print(f"[LUT format]       {lut_format}")
    master_print(f"[LUT wavelength]   {chosen_wavelength:.3f} nm")
    master_print(
        f"[LUT diameter]     {d.min():.3f} -- {d.max():.3f} nm"
    )
    master_print(f"[LUT samples]      {len(d)}")

    return d, t, chosen_wavelength

def interpolate_lut_complex(diameter_nm, lut_d_nm, lut_t):
    if not (lut_d_nm.min() <= diameter_nm <= lut_d_nm.max()):
        raise ValueError(
            f"Center diameter {diameter_nm:.3f} nm is outside LUT range "
            f"{lut_d_nm.min():.3f}-{lut_d_nm.max():.3f} nm."
        )
    re = np.interp(diameter_nm, lut_d_nm, lut_t.real)
    im = np.interp(diameter_nm, lut_d_nm, lut_t.imag)
    return complex(re, im)


def choose_representative_rows(df, n):
    work = df.copy()

    if "gradient_score" not in work.columns:
        std = work["local_std_nm"].to_numpy(float)
        rng = work["local_range_nm"].to_numpy(float)
        s95 = max(float(np.percentile(std, 95)), 1e-12)
        r95 = max(float(np.percentile(rng, 95)), 1e-12)
        work["gradient_score"] = 0.5 * std / s95 + 0.5 * rng / r95

    chosen = []
    labels = []

    def add(idx, label):
        if idx not in chosen:
            chosen.append(idx)
            labels.append(label)

    add(work["local_std_nm"].idxmin(), "smooth")

    med_d = work["center_diameter_nm"].median()
    med_s = work["local_std_nm"].median()
    med_r = work["local_range_nm"].median()
    dscale = max(float(work["center_diameter_nm"].std()), 1e-9)
    sscale = max(float(work["local_std_nm"].std()), 1e-9)
    rscale = max(float(work["local_range_nm"].std()), 1e-9)
    dist = (
        ((work["center_diameter_nm"] - med_d) / dscale) ** 2
        + ((work["local_std_nm"] - med_s) / sscale) ** 2
        + ((work["local_range_nm"] - med_r) / rscale) ** 2
    )
    add(dist.idxmin(), "typical")

    add(work["gradient_score"].idxmax(), "high_gradient")

    if n >= 4:
        add(work["center_diameter_nm"].idxmin(), "low_center_diameter")
    if n >= 5:
        add(work["center_diameter_nm"].idxmax(), "high_center_diameter")

    if len(chosen) < n:
        for idx in work.sort_values("gradient_score", ascending=False).index:
            add(idx, "gradient_fill")
            if len(chosen) >= n:
                break

    out = work.loc[chosen[:n]].copy()
    out.insert(0, "validation_type", labels[:len(out)])
    return out


def row_to_patch(row):
    return row[PATCH_COLUMNS].to_numpy(dtype=float).reshape(3, 3)



MEEP_COMPONENTS = {
    "Ex": mp.Ex,
    "Ey": mp.Ey,
    "Ez": mp.Ez,
    "Hx": mp.Hx,
    "Hy": mp.Hy,
    "Hz": mp.Hz,
}


def parse_csv_choice(text, allowed, label):
    values = tuple(v.strip() for v in text.split(",") if v.strip())
    bad = [v for v in values if v not in allowed]
    if bad:
        raise ValueError(
            f"Unsupported {label}: {bad}. Allowed: {sorted(allowed)}"
        )
    if not values:
        raise ValueError(f"{label} cannot be empty.")
    return values


def _meep_field_to_fdtdx_image_order(arr: np.ndarray) -> np.ndarray:
    """
    Convert Meep get_dft_array() storage to FDTDX-compatible image order.

    Stored output convention:
      XY -> [y, x]
      XZ -> [z, x]
      YZ -> [z, y]

    The older Meep writer saved the raw Meep array and transposed only for
    plotting.  Here we transpose BEFORE saving, so NPZ and PNG use the same
    orientation and match the FDTDX writer convention.
    """
    a = np.squeeze(np.asarray(arr))
    if a.ndim != 2:
        raise RuntimeError(f"Expected 2D near-field array, got shape {a.shape}")
    return a.T


def save_complex_field_plane(
    plane_name,
    fields,
    outdir,
    u_extent,
    v_extent,
    *,
    reference_fields=None,
    reference_scalar=None,
    normalization="none",
    reference_floor_frac=1e-3,
):
    """
    Save one Meep frequency-domain near-field plane in FDTDX-compatible format.

    NPZ convention
    --------------
    plane
    components
    extent_um = [u_min, u_max, v_min, v_max]

    <component>_complex
    <component>_real
    <component>_imag
    <component>_abs
    <component>_phase_deg

    All stored complex arrays use image order:
      XY : [y, x]
      XZ : [z, x]
      YZ : [z, y]

    Optional reference normalization
    --------------------------------
    If normalization == "reference-ex", every component is divided by the
    bare-stack Ex reference field at the same pixel:

        E_norm_component = E_component / Ex_reference

    This is more robust than dividing Ey/Ez by their own bare-reference fields,
    which are ideally zero for an Ex-polarized normal-incidence reference.

    Raw aligned fields are ALWAYS saved.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    plane_name = str(plane_name).lower()

    extent = np.asarray(
        [u_extent[0], u_extent[1], v_extent[0], v_extent[1]],
        dtype=float,
    )

    aligned = {
        name: _meep_field_to_fdtdx_image_order(arr)
        for name, arr in fields.items()
    }

    shapes = {name: arr.shape for name, arr in aligned.items()}
    if len(set(shapes.values())) != 1:
        raise RuntimeError(
            f"{plane_name}: component shapes differ after alignment: {shapes}"
        )

    components = tuple(aligned.keys())

    save_dict = {
        "plane": np.asarray(plane_name),
        "components": np.asarray(list(components)),
        "extent_um": extent,
        "storage_order": np.asarray(
            {"xy": "yx", "xz": "zx", "yz": "zy"}[plane_name]
        ),
        "orientation_note": np.asarray(
            "FDTDX-compatible image order; no additional transpose required"
        ),
    }

    # --------------------------------------------------------------
    # Raw aligned fields
    # --------------------------------------------------------------
    for name, a in aligned.items():
        save_dict[f"{name}_complex"] = a
        save_dict[f"{name}_real"] = np.real(a)
        save_dict[f"{name}_imag"] = np.imag(a)
        save_dict[f"{name}_abs"] = np.abs(a)
        save_dict[f"{name}_phase_deg"] = np.degrees(np.angle(a))

        for suffix, plot_data, title in [
            ("abs", np.abs(a), f"|{name}|"),
            ("phase_deg", np.degrees(np.angle(a)), f"phase({name}) [deg]"),
            ("real", np.real(a), f"Re({name})"),
        ]:
            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            im = ax.imshow(
                plot_data,
                origin="lower",
                extent=extent.tolist(),
                aspect="equal" if plane_name == "xy" else "auto",
            )
            ax.set_title(f"{plane_name.upper()}  {title}")
            if plane_name == "xy":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("y [um]")
            elif plane_name == "xz":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("z [um]")
            elif plane_name == "yz":
                ax.set_xlabel("y [um]")
                ax.set_ylabel("z [um]")
            if plane_name in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(0.9, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(outdir / f"{plane_name}_{name}_{suffix}.png", dpi=180)
            plt.close(fig)

    if all(c in aligned for c in ("Ex", "Ey", "Ez")):
        eabs = np.sqrt(
            np.abs(aligned["Ex"]) ** 2
            + np.abs(aligned["Ey"]) ** 2
            + np.abs(aligned["Ez"]) ** 2
        )
        save_dict["E_total_abs"] = eabs

        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(
            eabs,
            origin="lower",
            extent=extent.tolist(),
            aspect="equal" if plane_name == "xy" else "auto",
        )
        ax.set_title(f"{plane_name.upper()}  |E|")
        if plane_name == "xy":
            ax.set_xlabel("x [um]")
            ax.set_ylabel("y [um]")
        elif plane_name == "xz":
            ax.set_xlabel("x [um]")
            ax.set_ylabel("z [um]")
        elif plane_name == "yz":
            ax.set_xlabel("y [um]")
            ax.set_ylabel("z [um]")
        if plane_name in ("xz", "yz"):
            ax.axhline(0.0, linestyle="--", linewidth=1.0)
            ax.axhline(0.9, linestyle="--", linewidth=1.0)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(outdir / f"{plane_name}_E_total_abs.png", dpi=180)
        plt.close(fig)

    # --------------------------------------------------------------
    # Optional bare-reference normalization
    # --------------------------------------------------------------
    if normalization == "reference-scalar":
        if reference_scalar is None:
            raise RuntimeError(
                f"{plane_name}: reference-scalar normalization requested, "
                "but no complex reference scalar was supplied."
            )

        reference_scalar = complex(reference_scalar)
        if abs(reference_scalar) < 1e-30:
            raise RuntimeError(
                f"{plane_name}: reference scalar magnitude is too small."
            )

        save_dict["normalization"] = np.asarray("reference-scalar")
        save_dict["reference_scalar_real"] = np.asarray(reference_scalar.real)
        save_dict["reference_scalar_imag"] = np.asarray(reference_scalar.imag)
        save_dict["reference_scalar_abs"] = np.asarray(abs(reference_scalar))
        save_dict["reference_scalar_phase_deg"] = np.asarray(
            np.angle(reference_scalar, deg=True)
        )

        normalized = {}
        for name, a in aligned.items():
            n = a / reference_scalar
            normalized[name] = n

            save_dict[f"{name}_normalized_complex"] = n
            save_dict[f"{name}_normalized_abs"] = np.abs(n)
            save_dict[f"{name}_normalized_phase_deg"] = np.degrees(np.angle(n))

            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            im = ax.imshow(
                np.abs(n),
                origin="lower",
                extent=extent.tolist(),
                aspect="equal" if plane_name == "xy" else "auto",
            )
            ax.set_title(f"{plane_name.upper()}  |{name} / Ex_ref_scalar|")
            if plane_name == "xy":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("y [um]")
            elif plane_name == "xz":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("z [um]")
            elif plane_name == "yz":
                ax.set_xlabel("y [um]")
                ax.set_ylabel("z [um]")
            if plane_name in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(0.9, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                outdir / f"{plane_name}_{name}_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

        if all(c in normalized for c in ("Ex", "Ey", "Ez")):
            eabsn = np.sqrt(
                np.abs(normalized["Ex"]) ** 2
                + np.abs(normalized["Ey"]) ** 2
                + np.abs(normalized["Ez"]) ** 2
            )
            save_dict["E_total_normalized_abs"] = eabsn

            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            im = ax.imshow(
                eabsn,
                origin="lower",
                extent=extent.tolist(),
                aspect="equal" if plane_name == "xy" else "auto",
            )
            ax.set_title(f"{plane_name.upper()}  |E / Ex_ref_scalar|")
            if plane_name == "xy":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("y [um]")
            elif plane_name == "xz":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("z [um]")
            elif plane_name == "yz":
                ax.set_xlabel("y [um]")
                ax.set_ylabel("z [um]")
            if plane_name in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(0.9, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                outdir / f"{plane_name}_E_total_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

    elif normalization == "reference-ex":
        if reference_fields is None or "Ex" not in reference_fields:
            raise RuntimeError(
                f"{plane_name}: reference-ex normalization requested, "
                "but no bare-reference Ex field was supplied."
            )

        ref_ex = _meep_field_to_fdtdx_image_order(reference_fields["Ex"])

        if ref_ex.shape != next(iter(aligned.values())).shape:
            raise RuntimeError(
                f"{plane_name}: reference/structure shape mismatch: "
                f"ref={ref_ex.shape}, structure={next(iter(aligned.values())).shape}"
            )

        ref_peak = float(np.max(np.abs(ref_ex)))
        floor = max(reference_floor_frac * ref_peak, 1e-30)
        valid = np.abs(ref_ex) >= floor

        save_dict["reference_Ex_complex"] = ref_ex
        save_dict["reference_Ex_abs"] = np.abs(ref_ex)
        save_dict["reference_valid_mask"] = valid
        save_dict["reference_floor_abs"] = np.asarray(floor)
        save_dict["normalization"] = np.asarray("reference-ex")

        for name, a in aligned.items():
            n = np.full(a.shape, np.nan + 1j * np.nan, dtype=np.complex128)
            n[valid] = a[valid] / ref_ex[valid]

            save_dict[f"{name}_normalized_complex"] = n
            save_dict[f"{name}_normalized_abs"] = np.abs(n)
            save_dict[f"{name}_normalized_phase_deg"] = np.degrees(np.angle(n))

            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            im = ax.imshow(
                np.abs(n),
                origin="lower",
                extent=extent.tolist(),
                aspect="equal" if plane_name == "xy" else "auto",
            )
            ax.set_title(
                f"{plane_name.upper()}  |{name} / Ex_ref|"
            )
            if plane_name == "xy":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("y [um]")
            elif plane_name == "xz":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("z [um]")
            elif plane_name == "yz":
                ax.set_xlabel("y [um]")
                ax.set_ylabel("z [um]")
            if plane_name in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(0.9, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                outdir / f"{plane_name}_{name}_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)

        if all(c in aligned for c in ("Ex", "Ey", "Ez")):
            exn = save_dict["Ex_normalized_complex"]
            eyn = save_dict["Ey_normalized_complex"]
            ezn = save_dict["Ez_normalized_complex"]
            eabsn = np.sqrt(
                np.abs(exn) ** 2 + np.abs(eyn) ** 2 + np.abs(ezn) ** 2
            )
            save_dict["E_total_normalized_abs"] = eabsn

            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            im = ax.imshow(
                eabsn,
                origin="lower",
                extent=extent.tolist(),
                aspect="equal" if plane_name == "xy" else "auto",
            )
            ax.set_title(f"{plane_name.upper()}  |E / Ex_ref|")
            if plane_name == "xy":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("y [um]")
            elif plane_name == "xz":
                ax.set_xlabel("x [um]")
                ax.set_ylabel("z [um]")
            elif plane_name == "yz":
                ax.set_xlabel("y [um]")
                ax.set_ylabel("z [um]")
            if plane_name in ("xz", "yz"):
                ax.axhline(0.0, linestyle="--", linewidth=1.0)
                ax.axhline(0.9, linestyle="--", linewidth=1.0)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(
                outdir / f"{plane_name}_E_total_normalized_abs.png",
                dpi=180,
            )
            plt.close(fig)
    else:
        save_dict["normalization"] = np.asarray("none")

    np.savez_compressed(
        outdir / f"nearfield_{plane_name}.npz",
        **save_dict,
    )



def build_pillars(diameters_nm, pitch_um, height_um, n_pillar, z_shift):
    medium = mp.Medium(index=n_pillar)
    geometry = []

    for r, y in enumerate((-pitch_um, 0.0, pitch_um)):
        for c, x in enumerate((-pitch_um, 0.0, pitch_um)):
            radius = 0.5 * float(diameters_nm[r, c]) / 1000.0
            geometry.append(
                mp.Cylinder(
                    radius=radius,
                    height=height_um,
                    axis=mp.Vector3(0, 0, 1),
                    center=mp.Vector3(x, y, height_um / 2.0 + z_shift),
                    material=medium,
                )
            )
    return geometry


def run_meep_case(
    diameters_nm,
    args,
    nearfield_outdir=None,
    *,
    collect_nearfield=False,
    nearfield_reference=None,
    nearfield_reference_scalar=None,
):
    wavelength_um = args.wavelength_nm / 1000.0
    pitch_um = args.pitch_nm / 1000.0
    height_um = args.height_nm / 1000.0

    fcen = 1.0 / wavelength_um
    fwidth = args.source_fwidth_frac * fcen

    sx = 3.0 * pitch_um
    sy = 3.0 * pitch_um

    upper_physical = height_um + args.top_buffer_um
    lower_physical = args.substrate_buffer_um
    sz = upper_physical + lower_physical + 2.0 * args.pml_um

    # physical interface z=0; shift to Meep cell-centered coordinates
    z_center_phys = 0.5 * (upper_physical - lower_physical)
    z_shift = -z_center_phys

    def zc(z_phys):
        return z_phys + z_shift

    z_source_phys = height_um + args.source_gap_um
    z_monitor_phys = -args.monitor_depth_um

    if z_source_phys >= upper_physical:
        raise ValueError(
            "Source enters upper PML. Increase --top-buffer-um "
            "or reduce --source-gap-um."
        )
    if abs(z_monitor_phys) >= lower_physical:
        raise ValueError(
            "Monitor enters lower PML. Increase --substrate-buffer-um "
            "or reduce --monitor-depth-um."
        )

    fill = mp.Medium(index=args.n_fill)
    substrate = mp.Medium(index=args.n_substrate)

    geometry = [
        mp.Block(
            size=mp.Vector3(mp.inf, mp.inf, lower_physical + args.pml_um),
            center=mp.Vector3(
                0,
                0,
                zc(-0.5 * (lower_physical + args.pml_um)),
            ),
            material=substrate,
        )
    ]

    if diameters_nm is not None:
        geometry += build_pillars(
            diameters_nm,
            pitch_um,
            height_um,
            args.n_pillar,
            z_shift,
        )

    sources = [
        mp.Source(
            mp.GaussianSource(frequency=fcen, fwidth=fwidth),
            component=mp.Ex,
            center=mp.Vector3(0, 0, zc(z_source_phys)),
            size=mp.Vector3(sx, sy, 0),
        )
    ]

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz),
        geometry=geometry,
        sources=sources,
        default_material=fill,
        boundary_layers=[mp.PML(args.pml_um, direction=mp.Z)],
        k_point=mp.Vector3(),
        resolution=args.resolution,
        dimensions=3,
    )

    # Complex Ex over only the center 1x1 cell.
    dft = sim.add_dft_fields(
        [mp.Ex],
        fcen,
        0,
        1,
        center=mp.Vector3(0, 0, zc(z_monitor_phys)),
        size=mp.Vector3(pitch_um, pitch_um, 0),
    )

    nearfield_monitors = {}
    nearfield_components = ()
    nearfield_planes = ()

    if args.save_nearfield and collect_nearfield:
        nearfield_components = parse_csv_choice(
            args.nearfield_components,
            set(MEEP_COMPONENTS),
            "near-field component",
        )
        nearfield_planes = parse_csv_choice(
            args.nearfield_planes,
            {"xy", "xz", "yz"},
            "near-field plane",
        )
        component_codes = [MEEP_COMPONENTS[c] for c in nearfield_components]

        z_nf_phys = -args.nearfield_depth_um
        if abs(z_nf_phys) >= lower_physical:
            raise ValueError(
                "--nearfield-depth-um places the XY plane in/through the lower PML. "
                "Increase --substrate-buffer-um or reduce --nearfield-depth-um."
            )

        # XY: transmitted near field just inside the substrate.
        if "xy" in nearfield_planes:
            nearfield_monitors["xy"] = sim.add_dft_fields(
                component_codes,
                fcen,
                0,
                1,
                center=mp.Vector3(0, 0, zc(z_nf_phys)),
                size=mp.Vector3(sx, sy, 0),
            )

        # XZ/YZ: full non-PML physical cross-section.
        physical_z_span = upper_physical + lower_physical
        physical_z_center = 0.5 * (upper_physical - lower_physical)

        if "xz" in nearfield_planes:
            nearfield_monitors["xz"] = sim.add_dft_fields(
                component_codes,
                fcen,
                0,
                1,
                center=mp.Vector3(0, 0, zc(physical_z_center)),
                size=mp.Vector3(sx, 0, physical_z_span),
            )

        if "yz" in nearfield_planes:
            nearfield_monitors["yz"] = sim.add_dft_fields(
                component_codes,
                fcen,
                0,
                1,
                center=mp.Vector3(0, 0, zc(physical_z_center)),
                size=mp.Vector3(0, sy, physical_z_span),
            )

    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            args.decay_time,
            mp.Ex,
            mp.Vector3(0, 0, zc(z_monitor_phys)),
            args.decay_by,
        )
    )

    ex = np.asarray(sim.get_dft_array(dft, mp.Ex, 0))
    if ex.size == 0:
        raise RuntimeError("Empty Ex DFT array.")

    value = complex(np.mean(ex))

    plane_fields = {}
    plane_extents = {}

    if args.save_nearfield and collect_nearfield:
        # get_dft_array is called on all MPI ranks; only master writes files.
        for plane_name, monitor in nearfield_monitors.items():
            plane_fields[plane_name] = {
                comp_name: np.asarray(
                    sim.get_dft_array(
                        monitor,
                        MEEP_COMPONENTS[comp_name],
                        0,
                    )
                )
                for comp_name in nearfield_components
            }

        plane_extents = {
            "xy": (
                (-0.5 * sx, 0.5 * sx),
                (-0.5 * sy, 0.5 * sy),
            ),
            "xz": (
                (-0.5 * sx, 0.5 * sx),
                (-lower_physical, upper_physical),
            ),
            "yz": (
                (-0.5 * sy, 0.5 * sy),
                (-lower_physical, upper_physical),
            ),
        }

        if mp.am_master() and nearfield_outdir is not None:
            nfroot = Path(nearfield_outdir)

            for plane_name, fields_this_plane in plane_fields.items():
                u_extent, v_extent = plane_extents[plane_name]
                ref_plane = None
                if nearfield_reference is not None:
                    ref_plane = nearfield_reference.get(plane_name)

                # Bare-reference run has no prior reference field and must
                # therefore be saved raw-only. Structured runs may use the
                # requested reference normalization.
                normalization_mode = (
                    args.nearfield_reference_normalization
                    if nearfield_reference is not None
                    else "none"
                )

                save_complex_field_plane(
                    plane_name,
                    fields_this_plane,
                    nfroot / plane_name,
                    u_extent,
                    v_extent,
                    reference_fields=ref_plane,
                    reference_scalar=nearfield_reference_scalar,
                    normalization=normalization_mode,
                    reference_floor_frac=args.nearfield_reference_floor_frac,
                )

            print(f"[near-field] saved: {nfroot}")

    sim.reset_meep()

    return {
        "value": value,
        "nearfield": plane_fields,
        "nearfield_extents": plane_extents,
    }


def main():
    args = parse_args()

    patch_csv = Path(args.patch_csv)
    lut_csv = Path(args.lut_csv)
    outdir = Path(args.output_dir)

    if not (0.0 <= args.nearfield_reference_floor_frac < 1.0):
        raise ValueError("--nearfield-reference-floor-frac must be in [0,1).")

    if mp.am_master():
        outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(patch_csv)

    require_columns(
        df,
        PATCH_COLUMNS + [
            "sample_id",
            "center_diameter_nm",
            "local_std_nm",
            "local_range_nm",
        ],
        "Patch CSV",
    )

    # ------------------------------------------------------------------
    # Patch selection policy
    # ------------------------------------------------------------------
    # For cross-solver validation we must preserve EXACTLY the same rows
    # and row order used by FDTDX. If validation_type already exists in
    # the input CSV (e.g. cross_solver_patches.csv), do NOT re-select
    # representative patches.
    #
    # Otherwise retain the legacy behavior for a larger candidate CSV.
    if "validation_type" in df.columns:
        if len(df) < args.num_patches:
            raise ValueError(
                f"Input CSV contains only {len(df)} rows, but "
                f"--num-patches={args.num_patches}."
            )
        selected = df.iloc[:args.num_patches].copy()

        # Keep the user's explicit labels/order exactly as supplied.
        selected["validation_type"] = (
            selected["validation_type"].astype(str).str.strip()
        )

        master_print(
            "[patch selection] Using explicit validation_type rows from input CSV; "
            "representative re-selection is DISABLED."
        )
    else:
        selected = choose_representative_rows(df, args.num_patches)
        master_print(
            "[patch selection] No validation_type column found; "
            "using legacy representative-row selection."
        )

    lut_d, lut_t, lut_wave = load_lut_complex(
        str(lut_csv), args.wavelength_nm
    )

    master_print("=" * 82)
    master_print("3x3 NEAR-FIELD COUPLING VALIDATION")
    master_print("=" * 82)
    master_print(f"[patch CSV]        {patch_csv}")
    master_print(f"[LUT CSV]          {lut_csv}")
    master_print(f"[lambda]           {args.wavelength_nm:.3f} nm")
    master_print(f"[LUT lambda]       {lut_wave:.3f} nm")
    master_print(f"[resolution]       {args.resolution} pixels/um")
    master_print(f"[num patches]      {len(selected)}")
    master_print()
    master_print("Coupled model: 3x3 heterogeneous periodic supercell")
    master_print("Boundary: x/y periodic, z PML")
    master_print("Readout: central one-pitch area average of complex Ex")
    if args.save_nearfield:
        master_print(
            f"Near-field: planes={args.nearfield_planes}, "
            f"components={args.nearfield_components}, "
            f"XY depth={args.nearfield_depth_um:.3f} um, "
            f"normalization={args.nearfield_reference_normalization}"
        )
        master_print(
            "Near-field NPZ orientation: FDTDX-compatible "
            "(XY=[y,x], XZ=[z,x], YZ=[z,y])"
        )

    if mp.am_master():
        selected.to_csv(outdir / "selected_validation_patches.csv", index=False)

    master_print()
    master_print("[reference] running empty-stack simulation ...")

    reference_nf_dir = None
    if args.save_nearfield:
        reference_nf_dir = outdir / "nearfield_reference"

    ref_run = run_meep_case(
        None,
        args,
        nearfield_outdir=reference_nf_dir,
        collect_nearfield=args.save_nearfield,
        nearfield_reference=None,
    )
    e_ref = ref_run["value"]
    reference_nearfield = ref_run["nearfield"]

    if abs(e_ref) < 1e-14:
        raise RuntimeError("Reference field magnitude is too small.")

    master_print(
        f"[reference] <Ex> = {e_ref.real:+.6e}{e_ref.imag:+.6e}j"
    )
    if args.save_nearfield:
        master_print(
            f"[reference near-field] collected planes="
            f"{','.join(reference_nearfield.keys())}"
        )
        master_print(
            "[reference near-field] saved RAW only; "
            "requested normalization is applied only to structured patches."
        )

    results = []

    for k, (_, row) in enumerate(selected.iterrows(), start=1):
        patch = row_to_patch(row)
        center_d = float(row["center_diameter_nm"])
        t_ind = interpolate_lut_complex(center_d, lut_d, lut_t)

        master_print()
        master_print("-" * 82)
        master_print(
            f"[{k}/{len(selected)}] {row['validation_type']} "
            f"(sample_id={int(row['sample_id'])})"
        )
        master_print(
            f"center D={center_d:.3f} nm, "
            f"local std={float(row['local_std_nm']):.3f} nm, "
            f"local range={float(row['local_range_nm']):.3f} nm"
        )

        if mp.am_master():
            print("3x3 diameters (nm):")
            for rr in patch:
                print("   " + " ".join(f"{v:8.3f}" for v in rr))

        nearfield_outdir = None
        if args.save_nearfield:
            nearfield_outdir = (
                outdir
                / "nearfield"
                / f"patch_{k-1:03d}_{row['validation_type']}"
            )

        patch_run = run_meep_case(
            patch,
            args,
            nearfield_outdir=nearfield_outdir,
            collect_nearfield=args.save_nearfield,
            nearfield_reference=reference_nearfield if args.save_nearfield else None,
            nearfield_reference_scalar=e_ref if args.save_nearfield else None,
        )
        e_cpl = patch_run["value"]
        t_cpl = e_cpl / e_ref

        amp_ind, ph_ind = complex_metrics(t_ind)
        amp_cpl, ph_cpl = complex_metrics(t_cpl)

        amp_diff = amp_cpl - amp_ind
        amp_rel_pct = 100.0 * amp_diff / amp_ind if amp_ind > 1e-14 else np.nan
        phase_diff = wrap_phase_deg(ph_cpl - ph_ind)
        complex_abs_error = abs(t_cpl - t_ind)
        complex_rel_pct = (
            100.0 * complex_abs_error / abs(t_ind)
            if abs(t_ind) > 1e-14 else np.nan
        )

        master_print(
            f"independent LUT : |t|={amp_ind:.6f}, "
            f"phase={ph_ind:+.3f} deg, "
            f"t={t_ind.real:+.6f}{t_ind.imag:+.6f}j"
        )
        master_print(
            f"coupled Meep    : |t|={amp_cpl:.6f}, "
            f"phase={ph_cpl:+.3f} deg, "
            f"t={t_cpl.real:+.6f}{t_cpl.imag:+.6f}j"
        )
        master_print(
            f"difference      : d|t|={amp_diff:+.6f} "
            f"({amp_rel_pct:+.2f}%), "
            f"dphase={phase_diff:+.3f} deg, "
            f"|dt|={complex_abs_error:.6f}"
        )

        r = {
            "validation_type": row["validation_type"],
            "sample_id": int(row["sample_id"]),
            "center_diameter_nm": center_d,
            "local_std_nm": float(row["local_std_nm"]),
            "local_range_nm": float(row["local_range_nm"]),
            "gradient_score": float(row.get("gradient_score", np.nan)),
            "t_ind_real": t_ind.real,
            "t_ind_imag": t_ind.imag,
            "amp_ind": amp_ind,
            "phase_ind_deg": ph_ind,
            "power_ind": abs(t_ind) ** 2,
            "t_cpl_real": t_cpl.real,
            "t_cpl_imag": t_cpl.imag,
            "amp_cpl": amp_cpl,
            "phase_cpl_deg": ph_cpl,
            "power_cpl": abs(t_cpl) ** 2,
            "amp_diff": amp_diff,
            "amp_rel_diff_pct": amp_rel_pct,
            "phase_diff_deg": phase_diff,
            "complex_abs_error": complex_abs_error,
            "complex_rel_error_pct": complex_rel_pct,
        }

        for c in ["center_i", "center_j", "x_um", "y_um"]:
            r[c] = row.get(c, np.nan)
        for c in PATCH_COLUMNS:
            r[c] = float(row[c])

        results.append(r)

    if mp.am_master():
        out = pd.DataFrame(results)
        out.to_csv(outdir / "validation_3x3_results.csv", index=False)

        cols = [
            "validation_type",
            "sample_id",
            "center_diameter_nm",
            "local_std_nm",
            "amp_ind",
            "amp_cpl",
            "amp_rel_diff_pct",
            "phase_diff_deg",
            "complex_rel_error_pct",
        ]

        lines = [
            "=" * 82,
            "3x3 COUPLING VALIDATION SUMMARY",
            "=" * 82,
            "",
            out[cols].to_string(index=False),
            "",
            "Aggregate metrics",
            "-" * 40,
            f"Mean |amplitude relative difference| : "
            f"{out['amp_rel_diff_pct'].abs().mean():.4f} %",
            f"Max  |amplitude relative difference| : "
            f"{out['amp_rel_diff_pct'].abs().max():.4f} %",
            f"Mean |phase difference|              : "
            f"{out['phase_diff_deg'].abs().mean():.4f} deg",
            f"Max  |phase difference|              : "
            f"{out['phase_diff_deg'].abs().max():.4f} deg",
            f"Mean complex relative error          : "
            f"{out['complex_rel_error_pct'].mean():.4f} %",
            f"Max  complex relative error          : "
            f"{out['complex_rel_error_pct'].max():.4f} %",
        ]

        text = "\n".join(lines)
        (outdir / "validation_3x3_summary.txt").write_text(text, encoding="utf-8")

        nearfield_metadata = {
            "format": "FDTDX-compatible Meep near-field NPZ",
            "storage_order": {
                "xy": "[y,x]",
                "xz": "[z,x]",
                "yz": "[z,y]",
            },
            "extent_um_saved_in_npz": True,
            "raw_fields_always_saved": True,
            "reference_run_saved_raw_only": True,
            "reference_normalization": args.nearfield_reference_normalization,
            "reference_normalization_definition": (
                "E_component / one complex bare-reference Ex scalar"
                if args.nearfield_reference_normalization == "reference-scalar"
                else (
                    "E_component / Ex_bare_reference at the same pixel"
                    if args.nearfield_reference_normalization == "reference-ex"
                    else "none"
                )
            ),
            "reference_floor_frac": args.nearfield_reference_floor_frac,
            "nearfield_depth_um": args.nearfield_depth_um,
            "nearfield_components": args.nearfield_components,
            "nearfield_planes": args.nearfield_planes,
        }
        import json
        (outdir / "nearfield_format_metadata.json").write_text(
            json.dumps(nearfield_metadata, indent=2),
            encoding="utf-8",
        )

        print()
        print(text)
        print()
        print("[saved]")
        print(outdir / "selected_validation_patches.csv")
        print(outdir / "validation_3x3_results.csv")
        print(outdir / "validation_3x3_summary.txt")
        if args.save_nearfield:
            print(outdir / "nearfield_format_metadata.json")
            print(outdir / "nearfield_reference")


if __name__ == "__main__":
    main()
