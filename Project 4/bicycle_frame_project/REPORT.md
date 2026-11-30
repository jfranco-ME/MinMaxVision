# Project 4: PDE-Constrained Design Optimization of an Aluminum Bicycle Frame

## 1. Summary

This project performs minimum-mass design optimization of a three-dimensional aluminum bicycle frame using a custom finite-element frame solver. The model uses 20 design variables: tube outer diameters, tube wall thicknesses, and four geometry coordinates. The design objective is tube mass, subject to structural stress, bottom-bracket lateral stiffness, natural-frequency, and N1 linear-buckling requirements.

The optimized design reduces tube mass from **1.48495 kg to 0.75973 kg**, a **48.84% reduction**, while satisfying every reported requirement. The governing constraints at the optimum are von Mises stress and bottom-bracket lateral displacement. The lowest natural frequency and the N1 buckling factor remain comfortably feasible.

## 2. Engineering motivation and formulation

A bicycle frame must be light while remaining stiff, strong, and dynamically stable. Increasing tube size improves structural performance but adds mass. The optimization therefore searches over tube dimensions and selected frame geometry to place material where it is most useful.

The design vector is

$$
d = [D_{TT},t_{TT},D_{DT},t_{DT},D_{ST},t_{ST},D_{HT},t_{HT},
D_{LCS},t_{LCS},D_{RCS},t_{RCS},D_{LSS},t_{LSS},D_{RSS},t_{RSS},x_S,z_S,x_{HT},z_{HT}]^T.
$$

The optimization problem is

$$
\min_d m(d)
$$

subject to

$$
\sigma_{KS}(d) \le 150\ \text{MPa},
$$

$$
|u_{y,BB}(d)| \le 0.515052\ \text{mm},
$$

$$
f_1(d) \ge 30\ \text{Hz},
$$

and

$$
\alpha_{cr}(d) \ge 2.0.
$$

The bottom-bracket limit is defined from the baseline design by the project's 1.10-times-baseline stiffness rule, giving the numerical limit above.

## 3. Analysis model

The frame is modeled as a 3D beam/frame finite-element structure. Static equilibrium supplies the displacement state and member forces used to evaluate stress and stiffness. The same structural model is used for the modal eigenproblem and for the N1 linear-buckling calculation.

The analysis pipeline is implemented in the project source files including `beam3d.py`, `assembly.py`, `modal.py`, `buckling.py`, and `sensitivities.py`. The optimization is performed by `optimize_frame.py` and the exported numerical results are written to `assets/results.json`.

### Governing computations

Static equilibrium:

$$
K(d)u(d)=F.
$$

Modal analysis:

$$
K(d)\phi = \omega^2 M(d)\phi.
$$

N1 linear buckling uses the state-dependent geometric stiffness assembled from the static solution and solves the corresponding eigenvalue problem for the critical load factor.

The objective and constraints are functionals of these PDE/finite-element states. Therefore the design gradients must differentiate through the state equation; the implementation uses adjoint/implicit sensitivity calculations.

## 4. Verification

The solver is verified before optimization using six tests covering exact solutions, structural responses, eigenproblems, rigid-body behavior, equilibrium, and design sensitivities.

| Test | Verification | Relative error / residual | Status |
|---|---|---:|---|
| V1 | Cantilever axial, bending, and torsion | 3.046e-14 | PASS |
| V1 | Final global balance norm | 8.527e-14 | PASS |
| V2 | Simply-supported beam deflection | 3.773e-14 | PASS |
| V2 | Simply-supported beam moment | 3.274e-14 | PASS |
| V3 | First cantilever natural frequency | 1.308e-07 | PASS |
| V4 | Euler buckling load factor | 2.060e-06 | PASS |
| V5 | Maximum free-free rigid-body frequency | 7.667e-04 Hz | PASS |
| V5 | Maximum force/moment balance residual | 1.407e-10 N / 9.302e-11 N*m | PASS |
| V6 | Worst adjoint directional-derivative error | 1.084e-08 | PASS |

Overall verification status: **PASS**.

The gradient check is especially important for the optimization because the project requires gradients of objectives and constraints to be checked against finite differences before optimization.

## 5. Baseline and optimized results

| Metric | Initial | Optimized | Requirement | Result |
|---|---:|---:|---:|---|
| Tube mass | 1.48495 kg | **0.75973 kg** | minimize | **48.84% lower** |
| Max von Mises stress | 61.89 MPa | **147.84 MPa** | <= 150 MPa | PASS |
| BB lateral displacement | 0.46823 mm | **0.50791 mm** | <= 0.51505 mm | PASS |
| Lowest natural frequency | 140.12 Hz | **131.23 Hz** | >= 30 Hz | PASS |
| Minimum buckling factor | 14.76 | **4.55** | >= 2.0 | PASS |

The optimizer therefore removes material aggressively until the stress and bottom-bracket stiffness constraints become nearly active, while leaving substantial margin in frequency and buckling.

## 6. Sensitivities and adjoint method

For a scalar response $J(d,u)$ subject to the state equation

$$
R(u,d)=0,
$$
implicit differentiation gives

$$
R_u\frac{du}{dd}+R_d=0.
$$

Rather than computing one finite-difference solve for every design variable, the adjoint method introduces an adjoint variable $\lambda$ satisfying

$$
R_u^T\lambda = J_u^T,
$$
so that the reduced gradient can be evaluated as

$$
\frac{dJ}{dd}=J_d-\lambda^T R_d.
$$

The project checks this implementation using finite-difference directional derivatives. The worst V6 error is **1.084e-08**, supporting the use of the computed gradients in the optimization.

## 7. Optimization

The frame is optimized with a gradient-based SLSQP workflow. Both a version without the buckling requirement and a version including the N1 buckling requirement are available in the project outputs.

The optimum with the buckling constraint is identical to the optimum without it: the normalized design-change measure is 0 and the mass change is 0 g. This means the N1 requirement is inactive at the final design.

The reported KKT multipliers for the constrained optimum are:

- Stress: 0.0566798
- BB stiffness: 0.1469061
- Frequency: 0
- Buckling: 0

The two nonzero multipliers identify stress and BB lateral stiffness as the active constraints. This agrees with the numerical constraint values: stress is essentially at its limit and BB displacement is close to its limit, while frequency and buckling retain margin.

## 8. N1 nonlinear/stability component

Project 4 requires a component that goes beyond the basic static linear solve. This design uses **N1 linear buckling**. The geometric stiffness depends on the static stress state, so the critical eigenvalue depends on both the direct design dependence and the state response.

The final buckling factor is

$$
\alpha_{cr}=4.55,
$$

which is greater than the required value of 2.0. Because the buckling constraint is inactive, including it does not change the optimum in this study. This is a useful engineering result rather than a failure of the nonlinear/stability requirement: the design is already governed by stress and BB stiffness before buckling becomes critical.

## 9. Engineering interpretation

The optimizer removes approximately half of the tube mass while preserving all required performance levels. The initial frame has large margins in frequency and buckling, so those constraints do not need to determine tube sizing at the optimum. Material is instead retained where it most strongly controls stress and bottom-bracket lateral stiffness.

The result demonstrates the benefit of gradient-based PDE-constrained optimization: rather than manually adjusting a small number of tubes, the optimization can use sensitivities with respect to all 20 design variables and place material according to structural need.

## 10. Limitations

The frame is represented by beam elements rather than detailed shell/solid joint geometry. The model therefore does not explicitly resolve weld toes, local shell buckling or ovalization, heat-affected-zone strength reduction, joint compliance, bearing interfaces, residual stresses, or tire/fork/wheel flexibility. The N1 buckling calculation is a linearized stability model and does not model large-deflection post-buckling behavior.

These limitations should be considered when interpreting the optimized dimensions as an engineering design rather than a manufacturing-ready frame.

## 11. Reproducibility

The repository contains the analysis, verification, optimization, and result-generation scripts. The main verification entry point is:

```bash
python run_all_verifications.py
```

The numerical website data are exported to `assets/results.json`, which is also consumed by the interactive report/3D viewer.

## 12. AI-use statement

A coding agent was used to assist with implementation and website construction. The project treats verification tests as the authority: formulas and generated code were checked using exact/benchmark cases and finite-difference gradient comparisons before optimization. The website reports the resulting verified numerical outputs rather than relying on an agent-generated explanation alone.

## 13. References

1. Project 4 course notes: *PDE-Constrained Design Optimization — An Introduction to Optimization for Mechanical Engineers*.
2. Course materials on gradient-based methods, KKT conditions, adjoint/implicit differentiation, SQP, and interior-point methods.
3. Project repository source files and verification scripts in `bicycle_frame_project/`.
