import numpy as np

from config import E, G
from geometry import build_bicycle_mesh
from assembly import assemble_stiffness, solve_linear
from loads import build_load_case, equilibrium_residual


def main():
    nodes, elements, joint_ids = build_bicycle_mesh()
    K = assemble_stiffness(nodes, elements, E, G)

    cases = ["V", "P-L", "P-R", "H+", "H-"]

    print("BASELINE BICYCLE STATIC CHECKS")
    print("=" * 96)
    print(f"{'Case':6s} {'max |u| [mm]':>16s} {'|u_B| [mm]':>14s} {'force residual [N]':>20s} {'moment residual [N m]':>23s}")

    for case in cases:
        F, fixed = build_load_case(case, len(nodes), joint_ids)
        U, R = solve_linear(K, F, fixed)
        Uxyz = U.reshape((-1, 6))[:, :3]
        max_u = np.max(np.linalg.norm(Uxyz, axis=1)) * 1000.0
        B = joint_ids["B"]
        uB = np.linalg.norm(Uxyz[B]) * 1000.0

        fres, mres = equilibrium_residual(nodes, F, R)
        fnorm = np.linalg.norm(fres)
        mnorm = np.linalg.norm(mres)

        print(f"{case:6s} {max_u:16.6f} {uB:14.6f} {fnorm:20.3e} {mnorm:23.3e}")

    print("\nThese are baseline linear-static sanity checks only; stress constraints are added next.")


if __name__ == "__main__":
    main()
