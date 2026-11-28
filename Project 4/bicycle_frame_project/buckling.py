import numpy as np
from scipy.linalg import eig
from scipy.sparse import coo_matrix, csr_matrix

from beam3d import local_axes, transformation_matrix
from assembly import element_dofs
from postprocess import element_local_end_forces


def local_geometric_stiffness(Pc, L):
    """12x12 beam-column geometric stiffness for constant axial force.

    Pc is positive in compression and negative in tension. The matrix returned
    here is the destabilizing operator used in K phi = alpha KG phi.
    Euler-Bernoulli bending geometric stiffness is included in both transverse
    planes; axial/torsional rows are zero.
    """
    if L <= 0.0:
        raise ValueError("Element length must be positive.")

    kg = np.zeros((12, 12), dtype=float)
    c = Pc / (30.0 * L)

    # Standard plane beam-column matrix for [v, theta_z].
    Gv = c * np.array([
        [36.0,     3.0*L,   -36.0,     3.0*L],
        [3.0*L,    4.0*L**2, -3.0*L,   -1.0*L**2],
        [-36.0,   -3.0*L,    36.0,    -3.0*L],
        [3.0*L,   -1.0*L**2, -3.0*L,    4.0*L**2],
    ])
    iv = [1, 5, 7, 11]
    kg[np.ix_(iv, iv)] += Gv

    # For [w, ry], physical ry has the opposite slope sign.
    D = np.diag([1.0, -1.0, 1.0, -1.0])
    Gw = D.T @ Gv @ D
    iw = [2, 4, 8, 10]
    kg[np.ix_(iw, iw)] += Gw

    return kg


def element_compressive_force(nodes, element, U, E, G):
    """Return constant element axial force, positive in compression."""
    f_local, _, _, _ = element_local_end_forces(nodes, element, U, E, G)
    # f0=-f6 for a pure axial state. This symmetric estimate is robust to roundoff.
    return 0.5 * (f_local[0] - f_local[6])


def assemble_geometric_stiffness(nodes, elements, U, E, G):
    """Assemble global geometric stiffness from the computed static state."""
    ndof = 6 * len(nodes)
    rows, cols, data = [], [], []
    axial_forces = np.zeros(len(elements), dtype=float)

    for i, e in enumerate(elements):
        n1, n2 = e["n1"], e["n2"]
        R, L = local_axes(nodes[n1], nodes[n2])
        T = transformation_matrix(R)
        Pc = element_compressive_force(nodes, e, U, E, G)
        axial_forces[i] = Pc
        kg_local = local_geometric_stiffness(Pc, L)
        kg_global = T.T @ kg_local @ T

        edofs = element_dofs(n1, n2)
        rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
        rows.extend(rr.ravel())
        cols.extend(cc.ravel())
        data.extend(kg_global.ravel())

    KG = coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return KG, axial_forces


def solve_buckling(K, KG, fixed_dofs, n_modes=6):
    """Solve K phi = alpha KG phi and return positive real load factors.

    Dense generalized eigensolution is used because KG can be singular and
    indefinite (some members may be in tension), which violates assumptions of
    symmetric sparse generalized eigensolvers that require positive-definite M.
    """
    K = csr_matrix(K)
    KG = csr_matrix(KG)
    ndof = K.shape[0]
    fixed = np.unique(np.asarray(fixed_dofs, dtype=int))
    free = np.setdiff1d(np.arange(ndof), fixed)

    Kff = K[free][:, free].toarray()
    KGff = KG[free][:, free].toarray()

    vals, vecs = eig(Kff, KGff)

    keep = []
    for i, val in enumerate(vals):
        if not np.isfinite(val):
            continue
        if abs(val.imag) > 1e-7 * max(1.0, abs(val.real)):
            continue
        a = float(val.real)
        if a > 1e-8:
            keep.append((a, i))

    keep.sort(key=lambda x: x[0])
    keep = keep[:n_modes]
    alphas = np.array([a for a, _ in keep], dtype=float)

    modes = np.zeros((ndof, len(keep)), dtype=float)
    for j, (_, idx) in enumerate(keep):
        phi = np.real(vecs[:, idx])
        modes[free, j] = phi
        trans = modes[:, j].reshape((-1, 6))[:, :3]
        s = np.max(np.linalg.norm(trans, axis=1))
        if s > 0.0:
            modes[:, j] /= s

    return alphas, modes
