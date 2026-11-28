import numpy as np

from config import E, G
from geometry import build_bicycle_mesh
from assembly import assemble_stiffness, solve_linear
from loads import build_load_case
from buckling import assemble_geometric_stiffness, solve_buckling


def main():
    nodes, elements, joint_ids = build_bicycle_mesh()
    K = assemble_stiffness(nodes, elements, E, G)
    cases = ["V", "P-L", "P-R", "H+", "H-"]

    print("BASELINE BICYCLE LINEAR BUCKLING")
    print("=" * 94)
    print(f"{'Case':6s} {'alpha_cr':>14s} {'max comp [N]':>16s} {'member at max compression':>30s}")

    overall = None
    for case in cases:
        F, fixed = build_load_case(case, len(nodes), joint_ids)
        U, _ = solve_linear(K, F, fixed)
        KG, axial = assemble_geometric_stiffness(nodes, elements, U, E, G)
        alphas, modes = solve_buckling(K, KG, fixed, n_modes=4)
        alpha = alphas[0] if len(alphas) else np.inf

        i_max = int(np.argmax(axial))
        pc_max = axial[i_max]
        member = elements[i_max]["member"]
        print(f"{case:6s} {alpha:14.6f} {pc_max:16.3f} {member:>30s}")

        if overall is None or alpha < overall[0]:
            overall = (alpha, case)

    print("\nWorst baseline buckling case")
    print("-" * 72)
    print(f"Load case                 : {overall[1]}")
    print(f"Minimum alpha_cr          : {overall[0]:.6f}")
    print(f"Initial project target    : 2.000000")
    print(f"Buckling utilization      : {2.0/overall[0]:.6f} (<=1 passes)")


if __name__ == "__main__":
    main()
