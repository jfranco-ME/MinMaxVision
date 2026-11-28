import json
from pathlib import Path
import numpy as np

from config import SIGMA_ALLOW, FREQ_MIN, BUCKLING_MIN
from design import initial_design, normalized_to_physical, design_labels
from optimization_analysis import baseline_reference, analyze_physical_design, response_summary


def element_peak_stress(analysis):
    n = len(analysis["elements"])
    peak = np.zeros(n)
    peak_case = [None]*n
    for case, state in analysis["states"].items():
        for r in state["element_results"]:
            i = r["element"]
            s = r["sigma_vm_max"]
            if s > peak[i]:
                peak[i] = s
                peak_case[i] = case
    return peak, peak_case


def design_payload(name, d, analysis, reference):
    summary = response_summary(analysis, reference)
    peak, peak_case = element_peak_stress(analysis)

    # Deformation field: pedal-left is the representative active load case.
    deform_case = "P-L"
    U = analysis["states"][deform_case]["U"].reshape((-1, 6))[:, :3]

    # First vibration mode.
    mode1 = analysis["modes"][:, 0].reshape((-1, 6))[:, :3]

    # Most critical buckling mode/case.
    buck_case = min(
        analysis["buckling"],
        key=lambda c: analysis["buckling"][c]["alphas"][0]
    )
    alpha = float(analysis["buckling"][buck_case]["alphas"][0])
    buck_mode = analysis["buckling"][buck_case]["modes"][:, 0].reshape((-1, 6))[:, :3]

    elems = []
    for i, e in enumerate(analysis["elements"]):
        elems.append({
            "n1": int(e["n1"]),
            "n2": int(e["n2"]),
            "member": e["member"],
            "D_m": float(e["D"]),
            "t_m": float(e["t"]),
            "peak_stress_MPa": float(peak[i]/1e6),
            "stress_utilization": float(peak[i]/SIGMA_ALLOW),
            "critical_load_case": peak_case[i],
        })

    return {
        "name": name,
        "design_vector_physical": [float(v) for v in d],
        "nodes_m": np.asarray(analysis["nodes"]).tolist(),
        "elements": elems,
        "metrics": {
            "mass_kg": float(analysis["mass"]),
            "max_stress_MPa": float(analysis["true_max_stress"]/1e6),
            "stress_limit_MPa": float(SIGMA_ALLOW/1e6),
            "stress_ks_utilization": float(summary["stress_utilization_ks"]),
            "max_BB_lateral_displacement_mm": float(np.max(analysis["bb_lateral"])*1e3),
            "BB_lateral_limit_mm": float(reference["bb_limit"]*1e3),
            "stiffness_ks_utilization": float(summary["stiffness_utilization_ks"]),
            "lowest_frequency_Hz": float(np.min(analysis["freqs"])),
            "frequency_limit_Hz": float(FREQ_MIN),
            "frequency_ks_utilization": float(summary["frequency_utilization_ks"]),
            "minimum_buckling_factor": alpha,
            "buckling_limit": float(BUCKLING_MIN),
            "buckling_ks_utilization": float(summary["buckling_utilization_ks"]),
        },
        "fields": {
            "deformation_case": deform_case,
            "displacement_m": U.tolist(),
            "mode1_frequency_Hz": float(analysis["freqs"][0]),
            "mode1_translation": mode1.tolist(),
            "buckling_case": buck_case,
            "buckling_factor": alpha,
            "buckling_mode_translation": buck_mode.tolist(),
        },
    }


def main(history=None, multipliers_no_buck=None, multipliers_with_buck=None):
    root = Path(__file__).resolve().parent
    outdir = root / "assets"
    outdir.mkdir(exist_ok=True)

    reference = baseline_reference()
    d0 = initial_design()
    x_no = np.load(root / "optimum_no_buckling.npy")
    x_yes = np.load(root / "optimum_with_buckling.npy")
    d_no = normalized_to_physical(x_no)
    d_yes = normalized_to_physical(x_yes)

    a0 = reference["analysis"]
    ano = analyze_physical_design(d_no, include_buckling=True)
    ayes = analyze_physical_design(d_yes, include_buckling=True)

    payload = {
        "project": "Minimum-Mass Optimization of an Aluminum Bicycle Frame",
        "units": {"length": "m", "stress": "MPa", "mass": "kg", "frequency": "Hz"},
        "design_variables": design_labels(),
        "requirements": {
            "stress_limit_MPa": float(SIGMA_ALLOW/1e6),
            "BB_stiffness_rule": "max |u_y,BB| <= 1.10 times the baseline value",
            "BB_lateral_limit_mm": float(reference["bb_limit"]*1e3),
            "frequency_min_Hz": float(FREQ_MIN),
            "buckling_factor_min": float(BUCKLING_MIN),
        },
        "initial": design_payload("Initial", d0, a0, reference),
        "optimized_without_buckling": design_payload("Optimized without buckling", d_no, ano, reference),
        "optimized": design_payload("Optimized with buckling", d_yes, ayes, reference),
        "nonlinear_comparison": {
            "design_change_norm_normalized": float(np.linalg.norm(x_yes-x_no)),
            "mass_change_g": float((ayes["mass"]-ano["mass"])*1000),
            "finding": "The N1 buckling constraint is inactive; the stress/stiffness optimum already satisfies it.",
        },
        "optimization_history": history or [],
        "kkt_multipliers": {
            "constraint_order": ["stress", "BB_stiffness", "frequency", "buckling"],
            "without_buckling": None if multipliers_no_buck is None else [float(x) for x in multipliers_no_buck],
            "with_buckling": None if multipliers_with_buck is None else [float(x) for x in multipliers_with_buck],
        },
    }

    path = outdir / "results.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {path}")
    print(f"Initial mass     : {a0['mass']:.6f} kg")
    print(f"Optimized mass   : {ayes['mass']:.6f} kg")
    print(f"Reduction        : {(1-ayes['mass']/a0['mass'])*100:.2f}%")
    print(f"Stress           : {ayes['true_max_stress']/1e6:.3f} MPa")
    print(f"BB displacement  : {np.max(ayes['bb_lateral'])*1e3:.6f} mm")
    print(f"Frequency        : {np.min(ayes['freqs']):.3f} Hz")
    alpha = min(v['alphas'][0] for v in ayes['buckling'].values())
    print(f"Buckling alpha   : {alpha:.6f}")


if __name__ == "__main__":
    main()
