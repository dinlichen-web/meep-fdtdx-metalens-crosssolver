# Meep–FDTDX Cross-Solver Validation for Metalens Near-Field Coupling

This repository provides a controlled cross-solver validation framework
for studying near-field coupling in 3×3 metalens nanopillar supercells
using Meep and FDTDX.

## Research Goal

The main question is whether deviations from an independent-pillar RCWA
lookup table are caused by genuine electromagnetic near-field coupling,
rather than:

- spatial discretization
- insufficient simulation time
- geometry mismatch
- phase-reference mismatch
- normalization differences
- detector/readout differences
- solver implementation differences

## Optical Structure

- Wavelength: 1310 nm
- Pitch: 650 nm
- Pillar height: 900 nm
- Pillar refractive index: 3.58
- Fill refractive index: 1.50
- Substrate refractive index: 1.47
- Geometry: 3×3 heterogeneous periodic supercell
- Polarization: Ex
- Incidence: normal incidence

## Solvers

### Meep

Reference setting:

- Resolution: 40 pixels/µm
- x/y: periodic
- z: PML

### FDTDX

Two useful numerical settings:

- Practical: 20 nm grid
- Fine benchmark: 12.5 nm grid
- Simulation time: 200 fs

## Cross-Solver Workflow

```text
same 3×3 geometry
       |
       +---- Meep
       |
       +---- FDTDX
              |
              +-- grid convergence
              +-- time convergence
              +-- geometry checksum
       |
       v
reference-scalar normalization
       |
       v
complex transmission comparison
       |
       v
XY / XZ / YZ complex near-field comparison
