import numpy as np

from config import E, G, RHO
from sections import section_properties
from assembly import assemble_stiffness
from modal import assemble_mass, solve_modes


def straight_beam_mesh(L, n_elem, D, t):
    nodes = np.zeros((n_elem + 1, 3), dtype=float)
    nodes[:, 0] = np.linspace(0.0, L, n_elem + 1)
    elements = [
        {"n1": i, "n2": i+1, "member": "modal_test", "D": D, "t": t}
        for i in range(n_elem)
    ]
    return nodes, elements


def run_v3(n_elem=16):
    """V3: first bending frequency of a uniform cantilever beam."""
    L = 1.2
    D = 0.040
    t = 0.002

    p = section_properties(D, t)
    A = p["A"]
    I = p["Iy"]

    nodes, elements = straight_beam_mesh(L, n_elem, D, t)
    K = assemble_stiffness(nodes, elements, E, G)
    M = assemble_mass(nodes, elements, RHO)
    fixed = np.arange(6, dtype=int)

    freqs, modes, vals = solve_modes(K, M, fixed, n_modes=6)

    beta1 = 1.875104068711961
    f_exact = (beta1**2 / (2.0*np.pi*L**2)) * np.sqrt(E*I/(RHO*A))

    # Circular section gives two nearly-degenerate first bending modes.
    f_fe = freqs[0]
    relerr = abs(f_fe - f_exact) / f_exact

    return f_fe, f_exact, relerr, freqs


if __name__ == "__main__":
    f_fe, f_exact, err, freqs = run_v3()
    print("V3 CANTILEVER MODAL VERIFICATION")
    print("-" * 72)
    print(f"First FE frequency        : {f_fe:.9f} Hz")
    print(f"Analytical first bending  : {f_exact:.9f} Hz")
    print(f"Relative error            : {err:.3e}")
    print("First computed modes [Hz] :", np.array2string(freqs, precision=6))
