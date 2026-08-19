#!/usr/bin/env python3
"""
compare_meep_fdtdx_nearfield.py

Compare Meep and FDTDX frequency-domain near-field maps for matched 3x3 patches.

What this script does
---------------------
For each matched patch and each requested plane (xy/xz/yz):

1. Load Meep nearfield_<plane>.npz.
2. Load FDTDX nearfield_<plane>.npz.
3. Reconstruct physical coordinates for both solvers.
4. Restrict to the overlapping physical region.
5. Interpolate both complex fields onto one common uniform grid.
6. Optionally remove ONE global complex gain/phase difference using Ex:
       alpha = argmin ||E_meep - alpha E_fdtdx||_2
   The same alpha is then applied to all requested components on that plane.
7. Compare:
       |E|
       wrapped phase
       complex-field error
8. Save per-component error maps, vector-field summaries, CSV metrics and NPZ data.

Important interpretation
------------------------
The current Meep/FDTDX validation scripts save RAW near-field phasors.
They do not save a bare-reference near-field map for pixelwise normalization.
Therefore the default "complex_gain" alignment removes only one global
amplitude/phase convention difference per patch/plane using Ex.

This is appropriate for comparing spatial near-field structure and coupling
patterns, but it is NOT a replacement for true reference-normalized absolute
field comparison.

Expected directory layouts
---------------------------
Meep:
  <meep-root>/nearfield/
      patch_000_smooth/
          xy/nearfield_xy.npz
          xz/nearfield_xz.npz
          yz/nearfield_yz.npz
      patch_001_typical/
      patch_002_high_gradient/

FDTDX:
  <fdtdx-root>/nearfield/
      patch_000/
          nearfield_xy.npz
          nearfield_xz.npz
          nearfield_yz.npz
      patch_001/
      patch_002/

The script also supports Meep NPZ files placed directly in the patch directory.

Example
-------
python scripts/compare_meep_fdtdx_nearfield.py \
    --meep-root validation_cross_solver_meep \
    --fdtdx-root validation_cross_solver_fdtdx_12p5nm_nearfield \
    --planes xy,xz,yz \
    --components Ex,Ey,Ez \
    --pitch-nm 650 \
    --height-nm 900 \
    --meep-top-buffer-um 1.2 \
    --meep-substrate-buffer-um 1.2 \
    --alignment complex_gain \
    --align-component Ex \
    --common-grid-nm 25 \
    --phase-mask-frac 0.05 \
    --output-dir comparison_nearfield_meep_fdtdx

Outputs
-------
comparison_nearfield_meep_fdtdx/
  nearfield_metrics.csv
  nearfield_summary.csv
  comparison_metadata.json
  patch_000_smooth/
    xy/
      common_grid_fields.npz
      Ex_meep_abs.png
      Ex_fdtdx_abs_aligned.png
      Ex_amp_error.png
      Ex_phase_error_deg.png
      Ex_complex_error.png
      ...
      E_total_meep_abs.png
      E_total_fdtdx_abs_aligned.png
      E_total_amp_error.png
    xz/
    yz/
  ...
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.interpolate import RegularGridInterpolator
except ImportError as exc:
    raise SystemExit(
        "This comparison script requires scipy.\n"
        "Install it in the analysis environment, e.g.:\n"
        "    conda install scipy\n"
        "or:\n"
        "    pip install scipy"
    ) from exc


EPS = 1e-12
ALLOWED_PLANES = ("xy", "xz", "yz")
ALLOWED_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


# -----------------------------------------------------------------------------
# CLI / utility helpers
# -----------------------------------------------------------------------------

def parse_csv_choices(text: str, allowed: Iterable[str], label: str) -> tuple[str, ...]:
    vals = tuple(x.strip() for x in text.split(",") if x.strip())
    bad = [x for x in vals if x not in set(allowed)]
    if bad:
        raise ValueError(f"Unsupported {label}: {bad}. Allowed: {list(allowed)}")
    if not vals:
        raise ValueError(f"{label} cannot be empty.")
    return vals


def wrap_phase_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def rms(x) -> float:
    a = np.asarray(x)
    if a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.abs(a) ** 2)))


def nrms_complex_error(test, ref, mask=None) -> float:
    test = np.asarray(test)
    ref = np.asarray(ref)
    if mask is not None:
        test = test[mask]
        ref = ref[mask]
    if ref.size == 0:
        return float("nan")
    return 100.0 * rms(test - ref) / max(rms(ref), EPS)


def amp_nrms_error(test, ref, mask=None) -> float:
    ta = np.abs(test)
    ra = np.abs(ref)
    if mask is not None:
        ta = ta[mask]
        ra = ra[mask]
    if ra.size == 0:
        return float("nan")
    return 100.0 * rms(ta - ra) / max(rms(ra), EPS)


def mean_phase_error_deg(test, ref, mask) -> float:
    if not np.any(mask):
        return float("nan")
    d = np.abs(wrap_phase_deg(np.angle(test, deg=True) - np.angle(ref, deg=True)))
    return float(np.mean(d[mask]))


def max_phase_error_deg(test, ref, mask) -> float:
    if not np.any(mask):
        return float("nan")
    d = np.abs(wrap_phase_deg(np.angle(test, deg=True) - np.angle(ref, deg=True)))
    return float(np.max(d[mask]))


# -----------------------------------------------------------------------------
# Patch directory discovery / matching
# -----------------------------------------------------------------------------

PATCH_RE = re.compile(r"patch_(\d+)(?:_(.*))?$")


def discover_patch_dirs(root: Path, solver: str) -> dict[int, tuple[Path, str]]:
    nfroot = root / "nearfield"
    if not nfroot.exists():
        # Also accept direct nearfield root.
        nfroot = root

    found = {}
    for p in sorted(nfroot.iterdir()):
        if not p.is_dir():
            continue
        m = PATCH_RE.fullmatch(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        label = (m.group(2) or "").strip("_")
        found[idx] = (p, label)

    if not found:
        raise FileNotFoundError(
            f"No patch_XXX directories found for {solver} under {nfroot}"
        )
    return found


def resolve_npz(patch_dir: Path, plane: str, solver: str) -> Path:
    candidates = [
        patch_dir / f"nearfield_{plane}.npz",
        patch_dir / plane / f"nearfield_{plane}.npz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{solver}: cannot find nearfield_{plane}.npz under {patch_dir}"
    )


# -----------------------------------------------------------------------------
# Coordinate / orientation handling
# -----------------------------------------------------------------------------

def meep_extent_um(
    plane: str,
    *,
    pitch_nm: float,
    height_nm: float,
    top_buffer_um: float,
    substrate_buffer_um: float,
):
    lateral_um = 3.0 * pitch_nm / 1000.0
    if plane == "xy":
        return np.array(
            [-0.5 * lateral_um, +0.5 * lateral_um,
             -0.5 * lateral_um, +0.5 * lateral_um],
            dtype=float,
        )

    upper_physical_um = height_nm / 1000.0 + top_buffer_um
    lower_physical_um = substrate_buffer_um

    return np.array(
        [-0.5 * lateral_um, +0.5 * lateral_um,
         -lower_physical_um, upper_physical_um],
        dtype=float,
    )


def choose_orientation(
    arr: np.ndarray,
    extent: np.ndarray,
    *,
    solver: str,
    plane: str,
    fdtdx_transpose: str,
):
    """
    Return field as image-order [v, u].

    Meep:
      Its writer stores the raw Meep array but its own plotting uses arr.T.
      Therefore Meep is always transposed here.

    FDTDX:
      Its writer plots the saved field without transpose.
      Default "auto" therefore keeps its stored orientation, except when
      non-square dimensions strongly indicate a transpose from physical aspect.
    """
    a = np.squeeze(np.asarray(arr))
    if a.ndim != 2:
        raise ValueError(f"{solver} {plane}: expected 2D field, got {a.shape}")

    if solver == "meep":
        return a.T

    if fdtdx_transpose == "yes":
        return a.T
    if fdtdx_transpose == "no":
        return a

    # auto:
    # saved FDTDX writer assumes [v,u]. For non-square planes we can verify
    # which orientation better matches the physical aspect ratio.
    if a.shape[0] == a.shape[1]:
        return a

    u_span = abs(float(extent[1] - extent[0]))
    v_span = abs(float(extent[3] - extent[2]))
    expected_ratio = v_span / max(u_span, EPS)

    ratio_keep = a.shape[0] / max(a.shape[1], 1)
    ratio_transpose = a.shape[1] / max(a.shape[0], 1)

    err_keep = abs(math.log(max(ratio_keep, EPS) / max(expected_ratio, EPS)))
    err_trans = abs(math.log(max(ratio_transpose, EPS) / max(expected_ratio, EPS)))

    return a.T if err_trans < err_keep else a


def coords_from_extent(extent: np.ndarray, shape_vu: tuple[int, int]):
    nv, nu = shape_vu
    u = np.linspace(extent[0], extent[1], nu, endpoint=True)
    v = np.linspace(extent[2], extent[3], nv, endpoint=True)
    return u, v


def common_extent(ext_a, ext_b):
    u0 = max(float(ext_a[0]), float(ext_b[0]))
    u1 = min(float(ext_a[1]), float(ext_b[1]))
    v0 = max(float(ext_a[2]), float(ext_b[2]))
    v1 = min(float(ext_a[3]), float(ext_b[3]))

    if not (u1 > u0 and v1 > v0):
        raise ValueError(
            f"No overlapping region. ext_a={ext_a}, ext_b={ext_b}"
        )
    return np.array([u0, u1, v0, v1], dtype=float)


def make_common_grid(extent: np.ndarray, spacing_um: float):
    if spacing_um <= 0:
        raise ValueError("Common-grid spacing must be > 0.")

    u_span = extent[1] - extent[0]
    v_span = extent[3] - extent[2]

    nu = max(2, int(round(u_span / spacing_um)) + 1)
    nv = max(2, int(round(v_span / spacing_um)) + 1)

    u = np.linspace(extent[0], extent[1], nu)
    v = np.linspace(extent[2], extent[3], nv)
    return u, v


def interpolate_complex(field_vu, u_src, v_src, u_dst, v_dst):
    """
    field_vu has shape [v,u]. Interpolate real and imaginary parts separately.
    """
    f = np.asarray(field_vu)

    # Ensure increasing axes for RegularGridInterpolator.
    if u_src[0] > u_src[-1]:
        u_src = u_src[::-1]
        f = f[:, ::-1]
    if v_src[0] > v_src[-1]:
        v_src = v_src[::-1]
        f = f[::-1, :]

    interp_re = RegularGridInterpolator(
        (v_src, u_src),
        np.real(f),
        bounds_error=False,
        fill_value=np.nan,
    )
    interp_im = RegularGridInterpolator(
        (v_src, u_src),
        np.imag(f),
        bounds_error=False,
        fill_value=np.nan,
    )

    U, V = np.meshgrid(u_dst, v_dst)
    pts = np.column_stack([V.ravel(), U.ravel()])

    out = interp_re(pts) + 1j * interp_im(pts)
    return out.reshape(len(v_dst), len(u_dst))


# -----------------------------------------------------------------------------
# NPZ loaders
# -----------------------------------------------------------------------------

def load_meep_plane(
    npz_path: Path,
    plane: str,
    components: tuple[str, ...],
    extent_um: np.ndarray,
):
    data = np.load(npz_path, allow_pickle=False)
    out = {}

    for comp in components:
        key = f"{comp}_complex"
        if key not in data:
            raise KeyError(f"{npz_path}: missing {key}")
        out[comp] = choose_orientation(
            data[key],
            extent_um,
            solver="meep",
            plane=plane,
            fdtdx_transpose="auto",
        )

    return out


def load_fdtdx_plane(
    npz_path: Path,
    plane: str,
    components: tuple[str, ...],
    fdtdx_transpose: str,
):
    data = np.load(npz_path, allow_pickle=False)

    if "extent_um" not in data:
        raise KeyError(
            f"{npz_path}: missing extent_um. "
            "Use the newer FDTDX near-field-plane writer."
        )

    extent = np.asarray(data["extent_um"], dtype=float).ravel()
    if extent.size != 4:
        raise ValueError(f"{npz_path}: invalid extent_um={extent}")

    out = {}
    for comp in components:
        key = f"{comp}_complex"
        if key not in data:
            raise KeyError(f"{npz_path}: missing {key}")
        out[comp] = choose_orientation(
            data[key],
            extent,
            solver="fdtdx",
            plane=plane,
            fdtdx_transpose=fdtdx_transpose,
        )

    return out, extent


# -----------------------------------------------------------------------------
# Alignment
# -----------------------------------------------------------------------------

def valid_mask(*arrays):
    mask = np.ones(np.asarray(arrays[0]).shape, dtype=bool)
    for a in arrays:
        a = np.asarray(a)
        mask &= np.isfinite(np.real(a)) & np.isfinite(np.imag(a))
    return mask


def complex_gain_alignment(meep_field, fdtdx_field, mask):
    """
    Minimize ||M - alpha F||^2 over one complex scalar alpha.

    alpha = <F,M> / <F,F> with np.vdot convention.
    """
    m = np.asarray(meep_field)[mask]
    f = np.asarray(fdtdx_field)[mask]

    denom = np.vdot(f, f)
    if abs(denom) < EPS:
        return 1.0 + 0.0j

    return complex(np.vdot(f, m) / denom)


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def axis_labels(plane: str):
    if plane == "xy":
        return "x [um]", "y [um]"
    if plane == "xz":
        return "x [um]", "z [um]"
    if plane == "yz":
        return "y [um]", "z [um]"
    raise ValueError(plane)


def save_map(data, extent, plane, title, cbar_label, path, *, phase=False):
    fig, ax = plt.subplots(figsize=(6.5, 5.4))
    kwargs = {}
    if phase:
        kwargs["vmin"] = -180.0
        kwargs["vmax"] = +180.0

    im = ax.imshow(
        data,
        origin="lower",
        extent=extent.tolist(),
        aspect="equal" if plane == "xy" else "auto",
        **kwargs,
    )
    xlabel, ylabel = axis_labels(plane)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# -----------------------------------------------------------------------------
# One plane comparison
# -----------------------------------------------------------------------------

def compare_plane(
    *,
    meep_npz: Path,
    fdtdx_npz: Path,
    plane: str,
    components: tuple[str, ...],
    meep_extent: np.ndarray,
    common_grid_nm: float,
    alignment: str,
    align_component: str,
    phase_mask_frac: float,
    fdtdx_transpose: str,
    outdir: Path,
    patch_index: int,
    patch_label: str,
):
    outdir.mkdir(parents=True, exist_ok=True)

    meep_fields_native = load_meep_plane(
        meep_npz,
        plane,
        components,
        meep_extent,
    )
    fdtdx_fields_native, fdtdx_extent = load_fdtdx_plane(
        fdtdx_npz,
        plane,
        components,
        fdtdx_transpose,
    )

    # Coordinates can differ per solver.
    meep_shape = next(iter(meep_fields_native.values())).shape
    fdtdx_shape = next(iter(fdtdx_fields_native.values())).shape

    u_m, v_m = coords_from_extent(meep_extent, meep_shape)
    u_f, v_f = coords_from_extent(fdtdx_extent, fdtdx_shape)

    overlap = common_extent(meep_extent, fdtdx_extent)
    u_c, v_c = make_common_grid(overlap, common_grid_nm / 1000.0)

    meep_common = {}
    fdtdx_common = {}

    for comp in components:
        meep_common[comp] = interpolate_complex(
            meep_fields_native[comp], u_m, v_m, u_c, v_c
        )
        fdtdx_common[comp] = interpolate_complex(
            fdtdx_fields_native[comp], u_f, v_f, u_c, v_c
        )

    # One scalar alignment per patch/plane, derived from a single component.
    alpha = 1.0 + 0.0j
    if alignment == "complex_gain":
        if align_component not in components:
            raise ValueError(
                f"--align-component {align_component} must be included in --components."
            )

        base_mask = valid_mask(
            meep_common[align_component],
            fdtdx_common[align_component],
        )

        # Exclude extremely weak pixels from the alignment fit.
        amp = np.abs(meep_common[align_component])
        if np.any(base_mask):
            threshold = phase_mask_frac * np.nanmax(amp[base_mask])
            fit_mask = base_mask & (amp >= threshold)
        else:
            fit_mask = base_mask

        if not np.any(fit_mask):
            fit_mask = base_mask

        alpha = complex_gain_alignment(
            meep_common[align_component],
            fdtdx_common[align_component],
            fit_mask,
        )

    fdtdx_aligned = {
        c: alpha * fdtdx_common[c]
        for c in components
    }

    rows = []
    payload = {
        "u_um": u_c,
        "v_um": v_c,
        "extent_um": overlap,
        "alignment_alpha_real": np.asarray(alpha.real),
        "alignment_alpha_imag": np.asarray(alpha.imag),
        "alignment_alpha_abs": np.asarray(abs(alpha)),
        "alignment_alpha_phase_deg": np.asarray(np.angle(alpha, deg=True)),
    }

    for comp in components:
        m = meep_common[comp]
        f = fdtdx_aligned[comp]

        finite = valid_mask(m, f)
        amp_m = np.abs(m)

        if np.any(finite):
            phase_threshold = phase_mask_frac * np.nanmax(amp_m[finite])
        else:
            phase_threshold = np.inf

        p_mask = finite & (amp_m >= phase_threshold)

        amp_err = np.abs(f) - np.abs(m)
        phase_err_signed = wrap_phase_deg(
            np.angle(f, deg=True) - np.angle(m, deg=True)
        )
        phase_err_abs = np.abs(phase_err_signed)

        # Local complex error normalized by global RMS(Meep), not pointwise,
        # to avoid divergence around field zeros.
        meep_rms = rms(m[finite]) if np.any(finite) else np.nan
        complex_error_map_pct = (
            100.0 * np.abs(f - m) / max(meep_rms, EPS)
        )

        payload[f"{comp}_meep"] = m
        payload[f"{comp}_fdtdx_aligned"] = f
        payload[f"{comp}_amp_error"] = amp_err
        payload[f"{comp}_phase_error_deg"] = phase_err_signed
        payload[f"{comp}_complex_error_pct_of_meep_rms"] = complex_error_map_pct

        rows.append({
            "patch_index": patch_index,
            "patch_label": patch_label,
            "plane": plane,
            "component": comp,
            "alignment_alpha_abs": abs(alpha),
            "alignment_alpha_phase_deg": float(np.angle(alpha, deg=True)),
            "meep_rms_field": meep_rms,
            "fdtdx_rms_field_aligned": rms(f[finite]) if np.any(finite) else np.nan,
            "amplitude_nrms_error_pct": amp_nrms_error(f, m, finite),
            "mean_phase_error_deg": mean_phase_error_deg(f, m, p_mask),
            "max_phase_error_deg": max_phase_error_deg(f, m, p_mask),
            "complex_nrms_error_pct": nrms_complex_error(f, m, finite),
            "phase_mask_fraction_of_peak": phase_mask_frac,
            "phase_mask_pixel_fraction": (
                float(np.mean(p_mask[finite])) if np.any(finite) else np.nan
            ),
            "common_nu": len(u_c),
            "common_nv": len(v_c),
            "common_u_min_um": overlap[0],
            "common_u_max_um": overlap[1],
            "common_v_min_um": overlap[2],
            "common_v_max_um": overlap[3],
        })

        save_map(
            np.abs(m), overlap, plane,
            f"{patch_label} {plane.upper()} Meep |{comp}|",
            f"|{comp}|",
            outdir / f"{comp}_meep_abs.png",
        )
        save_map(
            np.abs(f), overlap, plane,
            f"{patch_label} {plane.upper()} FDTDX aligned |{comp}|",
            f"|{comp}|",
            outdir / f"{comp}_fdtdx_abs_aligned.png",
        )
        save_map(
            amp_err, overlap, plane,
            f"{patch_label} {plane.upper()} amplitude error: FDTDX - Meep",
            f"Δ|{comp}|",
            outdir / f"{comp}_amp_error.png",
        )
        save_map(
            phase_err_signed, overlap, plane,
            f"{patch_label} {plane.upper()} wrapped phase error",
            "phase error [deg]",
            outdir / f"{comp}_phase_error_deg.png",
            phase=True,
        )
        save_map(
            complex_error_map_pct, overlap, plane,
            f"{patch_label} {plane.upper()} complex-field error",
            "100|ΔE| / RMS(|E_Meep|) [%]",
            outdir / f"{comp}_complex_error.png",
        )

    # Derived electric-vector magnitude comparison.
    if all(c in components for c in ("Ex", "Ey", "Ez")):
        e_m = np.sqrt(
            np.abs(meep_common["Ex"]) ** 2
            + np.abs(meep_common["Ey"]) ** 2
            + np.abs(meep_common["Ez"]) ** 2
        )
        e_f = np.sqrt(
            np.abs(fdtdx_aligned["Ex"]) ** 2
            + np.abs(fdtdx_aligned["Ey"]) ** 2
            + np.abs(fdtdx_aligned["Ez"]) ** 2
        )
        e_err = e_f - e_m

        finite_e = np.isfinite(e_m) & np.isfinite(e_f)
        vector_amp_nrms = (
            100.0 * rms(e_err[finite_e]) / max(rms(e_m[finite_e]), EPS)
            if np.any(finite_e) else np.nan
        )

        rows.append({
            "patch_index": patch_index,
            "patch_label": patch_label,
            "plane": plane,
            "component": "E_total",
            "alignment_alpha_abs": abs(alpha),
            "alignment_alpha_phase_deg": float(np.angle(alpha, deg=True)),
            "meep_rms_field": rms(e_m[finite_e]) if np.any(finite_e) else np.nan,
            "fdtdx_rms_field_aligned": rms(e_f[finite_e]) if np.any(finite_e) else np.nan,
            "amplitude_nrms_error_pct": vector_amp_nrms,
            "mean_phase_error_deg": np.nan,
            "max_phase_error_deg": np.nan,
            "complex_nrms_error_pct": np.nan,
            "phase_mask_fraction_of_peak": np.nan,
            "phase_mask_pixel_fraction": np.nan,
            "common_nu": len(u_c),
            "common_nv": len(v_c),
            "common_u_min_um": overlap[0],
            "common_u_max_um": overlap[1],
            "common_v_min_um": overlap[2],
            "common_v_max_um": overlap[3],
        })

        payload["E_total_meep_abs"] = e_m
        payload["E_total_fdtdx_abs_aligned"] = e_f
        payload["E_total_amp_error"] = e_err

        save_map(
            e_m, overlap, plane,
            f"{patch_label} {plane.upper()} Meep |E|",
            "|E|",
            outdir / "E_total_meep_abs.png",
        )
        save_map(
            e_f, overlap, plane,
            f"{patch_label} {plane.upper()} FDTDX aligned |E|",
            "|E|",
            outdir / "E_total_fdtdx_abs_aligned.png",
        )
        save_map(
            e_err, overlap, plane,
            f"{patch_label} {plane.upper()} total-field amplitude error",
            "Δ|E|",
            outdir / "E_total_amp_error.png",
        )

    np.savez_compressed(
        outdir / "common_grid_fields.npz",
        **payload,
    )

    return rows, {
        "alpha": alpha,
        "meep_extent_um": meep_extent.tolist(),
        "fdtdx_extent_um": fdtdx_extent.tolist(),
        "overlap_extent_um": overlap.tolist(),
        "common_shape": [len(v_c), len(u_c)],
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Compare Meep/FDTDX xy/xz/yz complex near fields on a common grid."
    )

    p.add_argument("--meep-root", type=Path, required=True)
    p.add_argument("--fdtdx-root", type=Path, required=True)

    p.add_argument("--planes", type=str, default="xy,xz,yz")
    p.add_argument("--components", type=str, default="Ex,Ey,Ez")

    p.add_argument("--pitch-nm", type=float, default=650.0)
    p.add_argument("--height-nm", type=float, default=900.0)

    # Needed because current Meep NPZ writer does not store extent metadata.
    p.add_argument("--meep-top-buffer-um", type=float, default=1.2)
    p.add_argument("--meep-substrate-buffer-um", type=float, default=1.2)

    p.add_argument(
        "--common-grid-nm",
        type=float,
        default=25.0,
        help="Spacing of the common interpolation grid.",
    )

    p.add_argument(
        "--alignment",
        choices=["none", "complex_gain"],
        default="complex_gain",
        help=(
            "complex_gain removes one global complex scalar per patch/plane, "
            "derived from --align-component."
        ),
    )
    p.add_argument(
        "--align-component",
        type=str,
        default="Ex",
        choices=list(ALLOWED_COMPONENTS),
    )

    p.add_argument(
        "--phase-mask-frac",
        type=float,
        default=0.05,
        help=(
            "Compute phase metrics only where Meep |component| is at least "
            "this fraction of its peak on the common plane."
        ),
    )

    p.add_argument(
        "--fdtdx-transpose",
        choices=["auto", "yes", "no"],
        default="auto",
        help=(
            "Orientation control for FDTDX NPZ arrays. "
            "Use auto first; override if plots appear axis-swapped."
        ),
    )

    p.add_argument(
        "--patch-indices",
        type=str,
        default=None,
        help="Optional comma-separated patch indices, e.g. 0,1,2.",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("comparison_nearfield_meep_fdtdx"),
    )

    return p.parse_args()


def main():
    args = parse_args()

    if not args.meep_root.exists():
        raise FileNotFoundError(args.meep_root)
    if not args.fdtdx_root.exists():
        raise FileNotFoundError(args.fdtdx_root)
    if not (0.0 <= args.phase_mask_frac < 1.0):
        raise ValueError("--phase-mask-frac must be in [0,1).")

    planes = parse_csv_choices(args.planes, ALLOWED_PLANES, "plane")
    components = parse_csv_choices(
        args.components, ALLOWED_COMPONENTS, "component"
    )

    if args.alignment == "complex_gain" and args.align_component not in components:
        raise ValueError(
            f"--align-component {args.align_component} must be present in --components."
        )

    wanted_indices = None
    if args.patch_indices is not None:
        wanted_indices = {
            int(x.strip())
            for x in args.patch_indices.split(",")
            if x.strip()
        }

    meep_patches = discover_patch_dirs(args.meep_root, "Meep")
    fdtdx_patches = discover_patch_dirs(args.fdtdx_root, "FDTDX")

    matched = sorted(set(meep_patches) & set(fdtdx_patches))
    if wanted_indices is not None:
        matched = [i for i in matched if i in wanted_indices]

    if not matched:
        raise RuntimeError(
            "No matched patch indices between Meep and FDTDX near-field directories."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("MEEP <-> FDTDX COMPLEX NEAR-FIELD COMPARISON")
    print("=" * 92)
    print(f"[Meep root]       {args.meep_root}")
    print(f"[FDTDX root]      {args.fdtdx_root}")
    print(f"[matched patches] {matched}")
    print(f"[planes]          {planes}")
    print(f"[components]      {components}")
    print(f"[common grid]     {args.common_grid_nm:.3f} nm")
    print(f"[alignment]       {args.alignment}")
    if args.alignment == "complex_gain":
        print(f"[align component]  {args.align_component}")
    print()

    all_rows = []
    patch_meta = {}

    for idx in matched:
        meep_dir, meep_label = meep_patches[idx]
        fdtdx_dir, fdtdx_label = fdtdx_patches[idx]

        label = meep_label or fdtdx_label or f"patch_{idx:03d}"
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)

        patch_out = args.output_dir / f"patch_{idx:03d}_{safe_label}"
        patch_meta[str(idx)] = {
            "label": label,
            "meep_dir": str(meep_dir),
            "fdtdx_dir": str(fdtdx_dir),
            "planes": {},
        }

        print("-" * 92)
        print(f"[patch {idx}] {label}")
        print("-" * 92)

        for plane in planes:
            meep_npz = resolve_npz(meep_dir, plane, "Meep")
            fdtdx_npz = resolve_npz(fdtdx_dir, plane, "FDTDX")

            m_extent = meep_extent_um(
                plane,
                pitch_nm=args.pitch_nm,
                height_nm=args.height_nm,
                top_buffer_um=args.meep_top_buffer_um,
                substrate_buffer_um=args.meep_substrate_buffer_um,
            )

            plane_out = patch_out / plane

            rows, pmeta = compare_plane(
                meep_npz=meep_npz,
                fdtdx_npz=fdtdx_npz,
                plane=plane,
                components=components,
                meep_extent=m_extent,
                common_grid_nm=args.common_grid_nm,
                alignment=args.alignment,
                align_component=args.align_component,
                phase_mask_frac=args.phase_mask_frac,
                fdtdx_transpose=args.fdtdx_transpose,
                outdir=plane_out,
                patch_index=idx,
                patch_label=label,
            )
            all_rows.extend(rows)
            patch_meta[str(idx)]["planes"][plane] = pmeta

            alpha = pmeta["alpha"]
            print(
                f"  [{plane}] common shape={pmeta['common_shape']}, "
                f"alpha=|{abs(alpha):.6g}| phase={np.angle(alpha, deg=True):+.3f} deg"
            )

    metrics = pd.DataFrame(all_rows)
    metrics_csv = args.output_dir / "nearfield_metrics.csv"
    metrics.to_csv(metrics_csv, index=False)

    # Aggregate only actual complex components; E_total has no complex phase metric.
    summary = (
        metrics.groupby(["plane", "component"], as_index=False)
        .agg(
            mean_amplitude_nrms_error_pct=("amplitude_nrms_error_pct", "mean"),
            max_amplitude_nrms_error_pct=("amplitude_nrms_error_pct", "max"),
            mean_phase_error_deg=("mean_phase_error_deg", "mean"),
            max_phase_error_deg=("max_phase_error_deg", "max"),
            mean_complex_nrms_error_pct=("complex_nrms_error_pct", "mean"),
            max_complex_nrms_error_pct=("complex_nrms_error_pct", "max"),
        )
    )
    summary_csv = args.output_dir / "nearfield_summary.csv"
    summary.to_csv(summary_csv, index=False)

    # JSON can't serialize complex alpha; convert metadata.
    clean_patch_meta = {}
    for idx, info in patch_meta.items():
        clean_patch_meta[idx] = {
            "label": info["label"],
            "meep_dir": info["meep_dir"],
            "fdtdx_dir": info["fdtdx_dir"],
            "planes": {},
        }
        for plane, pm in info["planes"].items():
            a = pm["alpha"]
            clean_patch_meta[idx]["planes"][plane] = {
                "alignment_alpha_real": float(a.real),
                "alignment_alpha_imag": float(a.imag),
                "alignment_alpha_abs": float(abs(a)),
                "alignment_alpha_phase_deg": float(np.angle(a, deg=True)),
                "meep_extent_um": pm["meep_extent_um"],
                "fdtdx_extent_um": pm["fdtdx_extent_um"],
                "overlap_extent_um": pm["overlap_extent_um"],
                "common_shape": pm["common_shape"],
            }

    metadata = {
        "meep_root": str(args.meep_root),
        "fdtdx_root": str(args.fdtdx_root),
        "matched_patch_indices": matched,
        "planes": list(planes),
        "components": list(components),
        "pitch_nm": args.pitch_nm,
        "height_nm": args.height_nm,
        "meep_top_buffer_um": args.meep_top_buffer_um,
        "meep_substrate_buffer_um": args.meep_substrate_buffer_um,
        "common_grid_nm": args.common_grid_nm,
        "alignment": args.alignment,
        "align_component": args.align_component,
        "phase_mask_frac": args.phase_mask_frac,
        "fdtdx_transpose": args.fdtdx_transpose,
        "interpretation_note": (
            "Current solver near-field files are raw phasors. "
            "complex_gain alignment removes one global complex scalar per patch/plane "
            "using the selected alignment component; it does not constitute "
            "bare-reference-normalized absolute-field validation."
        ),
        "patches": clean_patch_meta,
    }
    meta_json = args.output_dir / "comparison_metadata.json"
    meta_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print("NEAR-FIELD SUMMARY")
    print("=" * 92)
    print(summary.to_string(index=False))

    print("\n[saved]")
    print(f"  {metrics_csv}")
    print(f"  {summary_csv}")
    print(f"  {meta_json}")
    print()
    print("Interpretation:")
    print("  amplitude_nrms_error_pct : RMS(|E_FDTDX|-|E_Meep|) / RMS(|E_Meep|)")
    print("  mean_phase_error_deg      : phase error only above the amplitude mask")
    print("  complex_nrms_error_pct    : RMS(E_FDTDX-E_Meep) / RMS(E_Meep)")
    print("  complex_gain alignment    : one global complex scalar; local errors remain visible")


if __name__ == "__main__":
    main()
