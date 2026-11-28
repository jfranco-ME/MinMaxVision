import numpy as np

from config import E, G
from sections import section_properties
from assembly import assemble_stiffness, solve_linear
from postprocess import recover_element_results


def simply_supported_beam_mesh(L, n_elem, D, t):
    if n_elem % 2 != 0:
        raise ValueError("Use an even n_elem so the midpoint is a node.")
    nodes = np.zeros((n_elem + 1, 3), dtype=float)
    nodes[:, 0] = np.linspace(0.0, L, n_elem + 1)
    elements = [
        {"n1": i, "n2": i+1, "member": "ss_beam", "D": D, "t": t}
        for i in range(n_elem)
    ]
    return nodes, elements


def run_v2(n_elem=8):
    """V2: simply supported beam with central point load."""
    L = 2.0
    D = 0.050
    t = 0.0025
    P = 1000.0

    p = section_properties(D, t)
    I = p["Iy"]

    nodes, elements = simply_supported_beam_mesh(L, n_elem, D, t)
    K = assemble_stiffness(nodes, elements, E, G)

    # Prevent rigid body translation and torsion while leaving bending rotations free.
    left = 0
    right = n_elem
    fixed = np.array([
        6*left + 0,  # ux left
        6*left + 1,  # uy left
        6*left + 2,  # uz left
        6*left + 3,  # rx left (remove free torsional rigid mode)
        6*right + 1, # uy right
        6*right + 2, # uz right
    ], dtype=int)

    F = np.zeros(K.shape[0])
    mid = n_elem // 2
    F[6*mid + 2] = -P

    U, R = solve_linear(K, F, fixed)
    w_mid = abs(U[6*mid + 2])
    w_exact = P * L**3 / (48.0 * E * I)

    results = recover_element_results(nodes, elements, U, E, G)
    Mmax_fe = max(
        max(abs(r["end1"]["My"]), abs(r["end2"]["My"]))
        for r in results
    )
    Mmax_exact = P * L / 4.0

    # Vertical reactions at left/right should each be P/2.
    Rleft = R[6*left + 2]
    Rright = R[6*right + 2]

    return {
        "mid_deflection_fe": w_mid,
        "mid_deflection_exact": w_exact,
        "deflection_relerr": abs(w_mid - w_exact) / w_exact,
        "max_moment_fe": Mmax_fe,
        "max_moment_exact": Mmax_exact,
        "moment_relerr": abs(Mmax_fe - Mmax_exact) / Mmax_exact,
        "Rleft_z": Rleft,
        "Rright_z": Rright,
    }


if __name__ == "__main__":
    r = run_v2()
    print("V2 SIMPLY SUPPORTED BEAM VERIFICATION")
    print("-" * 72)
    print(f"Midspan deflection FE     : {r['mid_deflection_fe']:.9e} m")
    print(f"Midspan deflection exact  : {r['mid_deflection_exact']:.9e} m")
    print(f"Relative error            : {r['deflection_relerr']:.3e}")
    print(f"Max bending moment FE     : {r['max_moment_fe']:.9e} N*m")
    print(f"Max bending moment exact  : {r['max_moment_exact']:.9e} N*m")
    print(f"Relative error            : {r['moment_relerr']:.3e}")
    print(f"Support reactions z       : left={r['Rleft_z']:.6f} N, right={r['Rright_z']:.6f} N")
