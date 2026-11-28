import numpy as np
from scipy.linalg import eigh

from config import E, G, RHO
from geometry import build_bicycle_mesh
from assembly import assemble_stiffness, solve_linear
from modal import assemble_mass
from loads import build_load_case, equilibrium_residual


def run_v5():
    nodes, elements, joint_ids = build_bicycle_mesh()
    K = assemble_stiffness(nodes, elements, E, G)
    M = assemble_mass(nodes, elements, RHO)

    # Free-free generalized eigenproblem: a correct 3D frame has exactly six
    # rigid-body modes (three translations + three rotations).
    vals = eigh(K.toarray(), M.toarray(), eigvals_only=True)
    freqs_signed = np.sign(vals) * np.sqrt(np.abs(vals)) / (2.0*np.pi)
    rigid = freqs_signed[:6]
    first_flexible = freqs_signed[6]

    # Global balance under all five supported load cases.
    force_res = []
    moment_res = []
    for case in ("V", "P-L", "P-R", "H+", "H-"):
        F, fixed = build_load_case(case, len(nodes), joint_ids)
        U, R = solve_linear(K, F, fixed)
        fr, mr = equilibrium_residual(nodes, F, R)
        force_res.append(np.linalg.norm(fr))
        moment_res.append(np.linalg.norm(mr))

    return {
        "rigid_freqs": rigid,
        "first_flexible_freq": first_flexible,
        "max_rigid_abs_freq": float(np.max(np.abs(rigid))),
        "max_force_residual": float(np.max(force_res)),
        "max_moment_residual": float(np.max(moment_res)),
    }


if __name__ == "__main__":
    r = run_v5()
    print("V5 GLOBAL / RIGID-BODY VERIFICATION")
    print("-"*76)
    print("Free-free rigid-body frequencies [Hz]:")
    print("  " + ", ".join(f"{x:+.6e}" for x in r["rigid_freqs"]))
    print(f"Maximum |rigid frequency| : {r['max_rigid_abs_freq']:.6e} Hz")
    print(f"First flexible frequency   : {r['first_flexible_freq']:.6f} Hz")
    print(f"Max force balance residual : {r['max_force_residual']:.6e} N")
    print(f"Max moment balance residual: {r['max_moment_residual']:.6e} N*m")
