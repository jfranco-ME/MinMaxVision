import json
import time
import numpy as np
from scipy.optimize import minimize, Bounds

from config import FREQ_MIN, SIGMA_ALLOW, BUCKLING_MIN
from design import (
    initial_design, normalized_initial_design, normalized_bounds,
    normalized_to_physical, design_labels, print_design_table,
)
from optimization_analysis import (
    baseline_reference, analyze_normalized_design, ks_max, response_summary,
)
from sensitivities import all_gradients_normalized


class BicycleOptimization:
    def __init__(self, reference, include_buckling=False, rho=50.0, verbose=True):
        self.ref = reference
        self.include_buckling = include_buckling
        self.rho = rho
        self.verbose = verbose
        self._x = None
        self._analysis = None
        self._obj = None
        self._g = None
        self._grad_obj = None
        self._jac_g = None
        self.n_analysis = 0
        self.n_grad = 0
        self.history = []

    def _same(self, x):
        return self._x is not None and np.array_equal(np.asarray(x), self._x)

    def _ensure_analysis(self, x):
        x = np.asarray(x, dtype=float)
        if self._same(x) and self._analysis is not None:
            return
        self._x = x.copy()
        self._analysis = analyze_normalized_design(
            x, include_buckling=self.include_buckling,
            n_modes=6, n_buckling_modes=3,
        )
        a = self._analysis
        self._obj = a["mass"] / self.ref["mass0"]

        stress_u = ks_max(a["stress_ratios"], rho=self.rho)
        stiff_u = ks_max(a["bb_lateral"] / self.ref["bb_limit"], rho=self.rho)
        freq_u = ks_max(FREQ_MIN / a["freqs"], rho=self.rho)
        gs = [stress_u - 1.0, stiff_u - 1.0, freq_u - 1.0]
        if self.include_buckling:
            buck_u = ks_max(a["buckling_utilizations"], rho=self.rho)
            gs.append(buck_u - 1.0)
        self._g = np.asarray(gs)
        self._grad_obj = None
        self._jac_g = None
        self.n_analysis += 1

    def _ensure_grad(self, x):
        self._ensure_analysis(x)
        if self._grad_obj is not None:
            return
        d = normalized_to_physical(x)
        self._grad_obj, self._jac_g = all_gradients_normalized(
            d, self._analysis, self.ref, rho=self.rho,
            include_buckling=self.include_buckling,
        )
        self.n_grad += 1

    def objective(self, x):
        self._ensure_analysis(x)
        return float(self._obj)

    def objective_jac(self, x):
        self._ensure_grad(x)
        return self._grad_obj.copy()

    def constraint(self, x):
        self._ensure_analysis(x)
        return -self._g.copy()  # SLSQP convention: >= 0

    def constraint_jac(self, x):
        self._ensure_grad(x)
        return -self._jac_g.copy()

    def callback(self, xk):
        self._ensure_analysis(xk)
        a = self._analysis
        row = {
            "iteration": len(self.history) + 1,
            "mass_kg": float(a["mass"]),
            "objective": float(self._obj),
            "g": self._g.tolist(),
            "max_true_stress_MPa": float(a["true_max_stress"]/1e6),
            "bb_lateral_mm": float(np.max(a["bb_lateral"])*1e3),
            "f1_Hz": float(np.min(a["freqs"])),
        }
        if self.include_buckling:
            row["alpha_min"] = float(BUCKLING_MIN/np.max(a["buckling_utilizations"]))
        self.history.append(row)
        if self.verbose:
            buck = f" alpha={row.get('alpha_min', float('nan')):7.3f}" if self.include_buckling else ""
            print(
                f"it {row['iteration']:02d}: m={row['mass_kg']:.4f} kg  "
                f"gmax={max(row['g']):+.3e}  stress={row['max_true_stress_MPa']:.1f} MPa  "
                f"BB={row['bb_lateral_mm']:.3f} mm  f1={row['f1_Hz']:.1f} Hz{buck}",
                flush=True,
            )


def run_optimization(x_start=None, include_buckling=False, maxiter=60, verbose=True):
    ref = baseline_reference()
    x0 = normalized_initial_design() if x_start is None else np.asarray(x_start, dtype=float)
    lb, ub = normalized_bounds()

    problem = BicycleOptimization(ref, include_buckling=include_buckling, verbose=verbose)
    t0 = time.perf_counter()
    result = minimize(
        problem.objective,
        x0,
        method="SLSQP",
        jac=problem.objective_jac,
        bounds=Bounds(lb, ub),
        constraints=[{"type": "ineq", "fun": problem.constraint, "jac": problem.constraint_jac}],
        callback=problem.callback,
        options={"ftol": 1e-8, "maxiter": maxiter, "disp": verbose},
    )
    elapsed = time.perf_counter() - t0
    problem._ensure_analysis(result.x)
    return result, problem, elapsed, ref


def print_final(result, problem, elapsed, ref):
    a = problem._analysis
    print("\nFINAL OPTIMIZATION RESULT")
    print("="*88)
    print(f"Buckling included     : {problem.include_buckling}")
    print(f"Success               : {result.success}")
    print(f"Message               : {result.message}")
    print(f"Iterations            : {result.nit}")
    print(f"Analysis evaluations  : {problem.n_analysis}")
    print(f"Gradient evaluations  : {problem.n_grad}")
    print(f"Elapsed               : {elapsed:.2f} s")
    print(f"Initial mass          : {ref['mass0']:.6f} kg")
    print(f"Optimized mass        : {a['mass']:.6f} kg")
    print(f"Mass reduction        : {(1-a['mass']/ref['mass0'])*100:.2f} %")
    print(f"True max stress       : {a['true_max_stress']/1e6:.3f} MPa")
    print(f"Max lateral BB disp   : {np.max(a['bb_lateral'])*1e3:.6f} mm")
    print(f"Lowest frequency      : {np.min(a['freqs']):.6f} Hz")
    if problem.include_buckling:
        alpha_min = BUCKLING_MIN/np.max(a['buckling_utilizations'])
        print(f"Minimum buckling alpha: {alpha_min:.6f}")
    print("Smooth g <= 0         : " + np.array2string(problem._g, precision=6))
    print("\nOptimized tubes:")
    d = normalized_to_physical(result.x)
    for name, Dmm, tmm in print_design_table(d):
        print(f"  {name:20s} D={Dmm:7.3f} mm  t={tmm:6.3f} mm")
    print(f"  x_S  = {1000*d[16]:.3f} mm")
    print(f"  z_S  = {1000*d[17]:.3f} mm")
    print(f"  x_HT = {1000*d[18]:.3f} mm")
    print(f"  z_HT = {1000*d[19]:.3f} mm")


if __name__ == "__main__":
    r, p, dt, ref = run_optimization(include_buckling=False, maxiter=60, verbose=True)
    print_final(r, p, dt, ref)
    np.save("optimum_no_buckling.npy", r.x)
