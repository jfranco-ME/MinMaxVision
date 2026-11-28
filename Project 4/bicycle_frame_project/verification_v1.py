import numpy as np

from config import E, G
from sections import section_properties
from assembly import assemble_stiffness, solve_linear


def straight_beam_mesh(L, n_elem, D, t):
    nodes = np.zeros((n_elem + 1, 3), dtype=float)
    nodes[:, 0] = np.linspace(0.0, L, n_elem + 1)
    elements = []
    for i in range(n_elem):
        elements.append({"n1": i, "n2": i+1, "member": "test", "D": D, "t": t})
    return nodes, elements


def relerr(num, exact):
    return abs(num - exact) / max(abs(exact), 1e-30)


def run_v1(n_elem=4):
    """V1: cantilever axial, two-plane bending, and torsion tests."""
    L = 1.2       # m
    D = 0.040     # m
    t = 0.002     # m
    P = 1000.0    # N
    Tq = 120.0    # N*m

    p = section_properties(D, t)
    A, Iy, Iz, J = p["A"], p["Iy"], p["Iz"], p["J"]

    nodes, elements = straight_beam_mesh(L, n_elem, D, t)
    K = assemble_stiffness(nodes, elements, E, G)
    fixed = np.arange(6)  # all 6 DOFs at x=0
    tip = n_elem

    results = []

    # Axial load +x
    F = np.zeros(K.shape[0])
    F[6*tip + 0] = P
    U, R = solve_linear(K, F, fixed)
    num = U[6*tip + 0]
    exact = P * L / (E * A)
    results.append(("axial tip displacement", num, exact, relerr(num, exact)))

    # Bending load +y => bending about local z
    F[:] = 0.0
    F[6*tip + 1] = P
    U, R = solve_linear(K, F, fixed)
    num_d = U[6*tip + 1]
    num_r = U[6*tip + 5]
    exact_d = P * L**3 / (3.0 * E * Iz)
    exact_r = P * L**2 / (2.0 * E * Iz)
    results.append(("bending +y tip displacement", num_d, exact_d, relerr(num_d, exact_d)))
    results.append(("bending +y tip rotation rz", num_r, exact_r, relerr(num_r, exact_r)))

    # Bending load +z => bending about local y. Rotation is negative by RHS convention.
    F[:] = 0.0
    F[6*tip + 2] = P
    U, R = solve_linear(K, F, fixed)
    num_d = U[6*tip + 2]
    num_r = U[6*tip + 4]
    exact_d = P * L**3 / (3.0 * E * Iy)
    exact_r = -P * L**2 / (2.0 * E * Iy)
    results.append(("bending +z tip displacement", num_d, exact_d, relerr(num_d, exact_d)))
    results.append(("bending +z tip rotation ry", num_r, exact_r, relerr(num_r, exact_r)))

    # Torsion about +x
    F[:] = 0.0
    F[6*tip + 3] = Tq
    U, R = solve_linear(K, F, fixed)
    num = U[6*tip + 3]
    exact = Tq * L / (G * J)
    results.append(("torsional tip rotation rx", num, exact, relerr(num, exact)))

    # Global equilibrium check for last case: fixed reactions + applied load = 0.
    balance = np.sum(R.reshape(-1, 6), axis=0) + np.sum(F.reshape(-1, 6), axis=0)

    return results, balance


if __name__ == "__main__":
    results, balance = run_v1(n_elem=4)
    print("V1 CANTILEVER VERIFICATION")
    print("-" * 84)
    print(f"{'Quantity':38s} {'FE':>14s} {'Exact':>14s} {'Rel. error':>14s}")
    for name, num, exact, err in results:
        print(f"{name:38s} {num:14.6e} {exact:14.6e} {err:14.6e}")
    print("\nGlobal balance vector [Fx,Fy,Fz,Mx,My,Mz]:")
    print(balance)
