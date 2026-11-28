import numpy as np

from config import E, G
from sections import section_properties
from assembly import assemble_stiffness, solve_linear
from buckling import assemble_geometric_stiffness, solve_buckling


def column_mesh(L, n_elem, D, t):
    nodes = np.zeros((n_elem + 1, 3), dtype=float)
    nodes[:, 0] = np.linspace(0.0, L, n_elem + 1)
    elements = [
        {"n1": i, "n2": i+1, "member": "column", "D": D, "t": t}
        for i in range(n_elem)
    ]
    return nodes, elements


def run_v4(n_elem=16):
    """V4: Euler buckling of a pin-ended column under a reference load."""
    L = 1.5
    D = 0.040
    t = 0.002
    P0 = 1000.0

    p = section_properties(D, t)
    I = p["Iy"]
    Pcr_exact = np.pi**2 * E * I / L**2
    alpha_exact = Pcr_exact / P0

    nodes, elements = column_mesh(L, n_elem, D, t)
    K = assemble_stiffness(nodes, elements, E, G)

    # Pin-like supports: translations prevent lateral motion at both ends;
    # x translation fixed only at left, and rx fixed at left removes the
    # otherwise-free torsional rigid-body mode. Bending rotations remain free.
    left = 0
    right = n_elem
    fixed = np.array([
        6*left+0, 6*left+1, 6*left+2, 6*left+3,
        6*right+1, 6*right+2,
    ], dtype=int)

    F = np.zeros(K.shape[0])
    F[6*right + 0] = -P0
    U, R = solve_linear(K, F, fixed)

    KG, axial = assemble_geometric_stiffness(nodes, elements, U, E, G)
    alphas, modes = solve_buckling(K, KG, fixed, n_modes=4)
    alpha_fe = alphas[0]

    return {
        "alpha_fe": alpha_fe,
        "alpha_exact": alpha_exact,
        "Pcr_fe": alpha_fe * P0,
        "Pcr_exact": Pcr_exact,
        "relerr": abs(alpha_fe-alpha_exact)/alpha_exact,
        "axial_mean": np.mean(axial),
    }


if __name__ == "__main__":
    r = run_v4()
    print("V4 EULER BUCKLING VERIFICATION")
    print("-" * 72)
    print(f"Mean reference compression : {r['axial_mean']:.6f} N")
    print(f"Buckling factor FE          : {r['alpha_fe']:.9f}")
    print(f"Buckling factor exact       : {r['alpha_exact']:.9f}")
    print(f"Critical load FE            : {r['Pcr_fe']:.6f} N")
    print(f"Euler critical load         : {r['Pcr_exact']:.6f} N")
    print(f"Relative error              : {r['relerr']:.3e}")
