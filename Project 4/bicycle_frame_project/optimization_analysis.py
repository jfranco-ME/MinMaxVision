import numpy as np

from config import E, G, RHO, SIGMA_ALLOW, FREQ_MIN, BUCKLING_MIN, BB_STIFFNESS_FACTOR
from design import initial_design, normalized_to_physical, design_to_model
from geometry import build_bicycle_mesh
from sections import section_properties
from assembly import assemble_stiffness, solve_linear
from loads import build_load_case
from postprocess import recover_element_results
from modal import assemble_mass, solve_modes
from buckling import assemble_geometric_stiffness, solve_buckling

LOAD_CASES = ("V", "P-L", "P-R", "H+", "H-")
PEDAL_CASES = ("P-L", "P-R")


def ks_max(values, rho=50.0):
    values = np.asarray(values, dtype=float)
    vmax = np.max(values)
    return float(vmax + np.log(np.sum(np.exp(rho * (values - vmax)))) / rho)


def ks_weights(values, rho=50.0):
    values = np.asarray(values, dtype=float)
    vmax = np.max(values)
    e = np.exp(rho * (values - vmax))
    return e / np.sum(e)


def frame_mass(nodes, elements, rho=RHO):
    total = 0.0
    for e in elements:
        L = np.linalg.norm(nodes[e["n2"]] - nodes[e["n1"]])
        A = section_properties(e["D"], e["t"])["A"]
        total += rho * A * L
    return float(total)


def modal_supports(joint_ids):
    RL = joint_ids["RL"]
    RR = joint_ids["RR"]
    HB = joint_ids["HB"]
    return np.array(sorted({
        6*RL+0, 6*RL+1, 6*RL+2,
        6*RR+0, 6*RR+1, 6*RR+2,
        6*HB+1, 6*HB+2,
    }), dtype=int)


def analyze_physical_design(d, include_buckling=True, n_modes=6, n_buckling_modes=3):
    joints, members = design_to_model(d)
    nodes, elements, joint_ids = build_bicycle_mesh(joints=joints, members=members)
    K = assemble_stiffness(nodes, elements, E, G)

    states = {}
    stress_ratios = []
    true_max_stress = 0.0
    true_max_info = None
    bb_lateral = []

    for case in LOAD_CASES:
        F, fixed = build_load_case(case, len(nodes), joint_ids)
        U, R = solve_linear(K, F, fixed)
        er = recover_element_results(nodes, elements, U, E, G)

        case_ratios = []
        for r in er:
            for end in ("end1", "end2"):
                s = r[end]["sigma_vm"]
                stress_ratios.append(s / SIGMA_ALLOW)
                case_ratios.append(s / SIGMA_ALLOW)
                if s > true_max_stress:
                    true_max_stress = s
                    true_max_info = (case, r["member"], r["element"], end)

        if case in PEDAL_CASES:
            B = joint_ids["B"]
            bb_lateral.append(abs(U[6*B + 1]))

        states[case] = {
            "F": F,
            "fixed": fixed,
            "U": U,
            "reactions": R,
            "element_results": er,
            "stress_ratios": np.asarray(case_ratios),
        }

    M = assemble_mass(nodes, elements, RHO)
    fixed_modal = modal_supports(joint_ids)
    freqs, modes, omega2 = solve_modes(K, M, fixed_modal, n_modes=n_modes)

    buckling = {}
    buckling_utilizations = []
    if include_buckling:
        for case in LOAD_CASES:
            U = states[case]["U"]
            fixed = states[case]["fixed"]
            KG, axial = assemble_geometric_stiffness(nodes, elements, U, E, G)
            alphas, buck_modes = solve_buckling(K, KG, fixed, n_modes=n_buckling_modes)
            if len(alphas) == 0:
                utils = np.array([1e6])
            else:
                utils = BUCKLING_MIN / alphas
            buckling_utilizations.extend(utils.tolist())
            buckling[case] = {
                "KG": KG,
                "axial_forces": axial,
                "alphas": alphas,
                "modes": buck_modes,
                "utilizations": utils,
            }

    return {
        "d": np.asarray(d, dtype=float),
        "nodes": nodes,
        "elements": elements,
        "joint_ids": joint_ids,
        "K": K,
        "M": M,
        "states": states,
        "mass": frame_mass(nodes, elements),
        "stress_ratios": np.asarray(stress_ratios),
        "stress_ks": ks_max(stress_ratios),
        "true_max_stress": true_max_stress,
        "true_max_stress_info": true_max_info,
        "bb_lateral": np.asarray(bb_lateral),
        "freqs": freqs,
        "modes": modes,
        "omega2": omega2,
        "fixed_modal": fixed_modal,
        "buckling": buckling,
        "buckling_utilizations": np.asarray(buckling_utilizations),
        "buckling_ks": ks_max(buckling_utilizations) if include_buckling else None,
    }


def analyze_normalized_design(x, **kwargs):
    return analyze_physical_design(normalized_to_physical(x), **kwargs)


def baseline_reference():
    a0 = analyze_physical_design(initial_design(), include_buckling=True)
    return {
        "mass0": a0["mass"],
        "bb0": float(np.max(a0["bb_lateral"])),
        "bb_limit": BB_STIFFNESS_FACTOR * float(np.max(a0["bb_lateral"])),
        "analysis": a0,
    }


def response_summary(analysis, reference, stress_rho=50.0, stiffness_rho=50.0,
                     frequency_rho=50.0, buckling_rho=50.0):
    # Smooth max stress utilization.
    stress_u = ks_max(analysis["stress_ratios"], rho=stress_rho)

    # Smooth max of the two pedal-case lateral displacement utilizations.
    stiff_values = analysis["bb_lateral"] / reference["bb_limit"]
    stiff_u = ks_max(stiff_values, rho=stiffness_rho)

    # To protect against mode switching, constrain a smooth max of f_min/f_i over
    # the lowest computed modes. If all are >= f_min, all utilizations are <= 1.
    freq_values = FREQ_MIN / analysis["freqs"]
    freq_u = ks_max(freq_values, rho=frequency_rho)

    if analysis["buckling_utilizations"].size:
        buck_u = ks_max(analysis["buckling_utilizations"], rho=buckling_rho)
    else:
        buck_u = np.nan

    return {
        "objective": analysis["mass"] / reference["mass0"],
        "g": np.array([stress_u - 1.0, stiff_u - 1.0, freq_u - 1.0, buck_u - 1.0]),
        "stress_utilization_ks": stress_u,
        "stress_utilization_true": analysis["true_max_stress"] / SIGMA_ALLOW,
        "stiffness_utilization_ks": stiff_u,
        "stiffness_utilization_true": float(np.max(stiff_values)),
        "frequency_utilization_ks": freq_u,
        "frequency_utilization_true": FREQ_MIN / float(np.min(analysis["freqs"])),
        "buckling_utilization_ks": buck_u,
        "buckling_utilization_true": float(np.max(analysis["buckling_utilizations"])),
    }
