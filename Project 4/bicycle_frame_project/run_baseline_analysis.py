import numpy as np

from config import E, G, RHO, SIGMA_ALLOW
from geometry import build_bicycle_mesh
from assembly import assemble_stiffness, solve_linear
from modal import assemble_mass, solve_modes
from loads import build_load_case, equilibrium_residual
from postprocess import recover_element_results, maximum_von_mises


def modal_supports(joint_ids):
    """Use the same support idealization as the vertical/horizontal static fixture."""
    RL = joint_ids["RL"]
    RR = joint_ids["RR"]
    HB = joint_ids["HB"]
    fixed = [
        6*RL+0, 6*RL+1, 6*RL+2,
        6*RR+0, 6*RR+1, 6*RR+2,
        6*HB+1, 6*HB+2,
    ]
    return np.array(sorted(set(fixed)), dtype=int)


def main():
    nodes, elements, joint_ids = build_bicycle_mesh()
    K = assemble_stiffness(nodes, elements, E, G)

    cases = ["V", "P-L", "P-R", "H+", "H-"]
    global_max = None

    print("BASELINE BICYCLE STATIC + STRESS ANALYSIS")
    print("=" * 118)
    print(
        f"{'Case':6s} {'max |u| [mm]':>15s} {'|u_B| [mm]':>13s} "
        f"{'max VM [MPa]':>15s} {'member':>20s} {'force res [N]':>15s} {'moment res [Nm]':>17s}"
    )

    for case in cases:
        F, fixed = build_load_case(case, len(nodes), joint_ids)
        U, R = solve_linear(K, F, fixed)
        Uxyz = U.reshape((-1, 6))[:, :3]
        max_u = np.max(np.linalg.norm(Uxyz, axis=1)) * 1000.0
        B = joint_ids["B"]
        uB = np.linalg.norm(Uxyz[B]) * 1000.0

        elem_results = recover_element_results(nodes, elements, U, E, G)
        smax, rmax, end_label = maximum_von_mises(elem_results)

        fres, mres = equilibrium_residual(nodes, F, R)
        fnorm = np.linalg.norm(fres)
        mnorm = np.linalg.norm(mres)

        print(
            f"{case:6s} {max_u:15.6f} {uB:13.6f} {smax/1e6:15.4f} "
            f"{rmax['member']:>20s} {fnorm:15.3e} {mnorm:17.3e}"
        )

        candidate = (smax, case, rmax, end_label)
        if global_max is None or smax > global_max[0]:
            global_max = candidate

    smax, case, rmax, end_label = global_max
    print("\nWorst baseline stress")
    print("-" * 72)
    print(f"Load case                : {case}")
    print(f"Member                   : {rmax['member']}")
    print(f"Element                  : {rmax['element']} ({end_label})")
    print(f"von Mises                : {smax/1e6:.4f} MPa")
    print(f"Project allowable        : {SIGMA_ALLOW/1e6:.1f} MPa")
    print(f"Stress utilization       : {smax/SIGMA_ALLOW:.4f}")

    # Modal analysis using consistent mass and a documented support idealization.
    M = assemble_mass(nodes, elements, RHO)
    fixed_modal = modal_supports(joint_ids)
    freqs, modes, vals = solve_modes(K, M, fixed_modal, n_modes=8)

    print("\nBASELINE MODAL ANALYSIS")
    print("-" * 72)
    for i, f in enumerate(freqs, start=1):
        print(f"Mode {i:2d}: {f:10.4f} Hz")
    if len(freqs):
        print(f"\nLowest frequency         : {freqs[0]:.4f} Hz")
        print(f"Initial project target   : 30.0000 Hz")
        print(f"Frequency utilization    : {30.0/freqs[0]:.4f} (<=1 passes)")


if __name__ == "__main__":
    main()
