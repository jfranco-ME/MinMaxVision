# Bicycle Frame PDE-Constrained Design Optimization

This repository is a self-contained starter/working implementation for Project 4. It models a 6061-T6 aluminum diamond bicycle frame with 3D Euler-Bernoulli beam elements and optimizes tube sizes and selected joint coordinates for minimum mass.

## Current optimization problem

- **20 design variables**: outer diameter and wall thickness for 8 tube groups (16 variables), plus `x_S`, `z_S`, `x_HT`, and `z_HT` (4 shape variables).
- **Objective**: minimize structural tube mass.
- **Static load cases**: vertical seat load, left/right pedal loads, and forward/rearward horizontal loads.
- **Constraints**:
  - KS-aggregated von Mises stress <= 150 MPa.
  - Bottom-bracket lateral displacement under pedaling <= 1.10 times the baseline value.
  - Lowest structural natural frequency >= 30 Hz (smoothly protected against mode switching by aggregating the lowest modes).
  - N1 linear buckling load factor >= 2.0 (smooth aggregation over low buckling modes/load cases).

## Current baseline and optimized results

| Metric | Initial | Optimized |
|---|---:|---:|
| Tube mass | 1.484954 kg | 0.759732 kg |
| Mass reduction | - | 48.84% |
| True peak von Mises stress | 61.891 MPa | 147.835 MPa |
| Max lateral BB displacement | 0.468229 mm | 0.507912 mm |
| BB displacement limit | 0.515052 mm | 0.515052 mm |
| Lowest frequency | 140.124 Hz | 131.228 Hz |
| Minimum buckling factor | 14.764 | 4.550 |

The optimized design is governed by **stress and bottom-bracket stiffness**. Frequency and buckling are inactive. Running the optimizer with and without the N1 buckling constraint gives the same optimum because the no-buckling design already satisfies `alpha_cr >= 2` with `alpha_cr = 4.55`.

## Verification ladder

The project contains six verification levels:

- `V1`: cantilever axial deformation, bending in both planes, rotation, and torsion.
- `V2`: simply supported beam deflection, bending moment, and reactions.
- `V3`: beam natural frequency.
- `V4`: Euler column buckling.
- `V5`: six free-free rigid-body modes plus global force/moment equilibrium.
- `V6`: adjoint/implicit gradients vs. central differences for sizing and shape directions, including the N1 buckling sensitivity through the static state.

Run all tests:

```bash
python run_all_verifications.py
```

## Main workflow

Install dependencies:

```bash
pip install -r requirements.txt
```

Inspect the 20-variable interface and baseline constraints:

```bash
python check_design_interface.py
```

Run the baseline analysis:

```bash
python run_baseline_analysis.py
python run_baseline_buckling.py
```

Run the optimization without the N1 constraint:

```bash
python optimize_frame.py
```

Then confirm/re-optimize with N1 buckling:

```bash
python run_with_buckling.py
```

Regenerate the optimizations, history, KKT multipliers, and `assets/results.json`:

```bash
python regenerate_optimization.py
```

## Important files

- `beam3d.py`: 3D Euler-Bernoulli element stiffness and consistent mass matrices.
- `assembly.py`: sparse global stiffness assembly and linear solve.
- `geometry.py`: shared-node beam mesh generation.
- `design.py`: 20-variable parameterization, physical/normalized bounds, and shape mapping.
- `postprocess.py`: element force recovery and von Mises stress.
- `modal.py`: consistent mass assembly and generalized vibration eigenproblem.
- `buckling.py`: state-dependent geometric stiffness and linear buckling eigenproblem.
- `optimization_analysis.py`: single callable analysis for an arbitrary design vector and KS aggregation.
- `sensitivities.py`: adjoint static gradients, eigenvalue sensitivity for vibration, and N1 buckling sensitivity with the adjoint term through axial forces.
- `optimize_frame.py`: scaled SLSQP problem with analytic/implicit Jacobians and cached analyses.
- `assets/results.json`: solver-generated source of truth for report tables and the future 3D viewer.

## Sensitivity implementation note

The dependence of each response on the FE state is treated by the adjoint/implicit equations. Centered perturbations are used only for partial derivatives of the assembled operators with respect to the 20 physical design variables, while keeping the state fixed; the code does **not** re-solve the static PDE for each design variable. V6 checks the resulting total derivatives against full central differences of the solved model.

## Modeling limitations to state in the report

The beam model captures global frame stiffness, beam stress resultants, vibration, and global/member beam-column buckling. It does not explicitly resolve weld toes, local shell buckling/ovalization, heat-affected-zone strength loss, joint compliance, bearing interfaces, residual stresses, or tire/fork/wheel flexibility. Minimum tube-size bounds prevent the optimizer from exploiting physics that the beam model does not represent.
