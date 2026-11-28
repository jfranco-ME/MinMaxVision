import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh

from beam3d import beam3d_mass
from assembly import element_dofs
from sections import section_properties


def assemble_mass(nodes, elements, rho):
    """Assemble sparse consistent global mass matrix."""
    ndof = 6 * len(nodes)
    rows, cols, data = [], [], []

    for e in elements:
        n1, n2 = e["n1"], e["n2"]
        p = section_properties(e["D"], e["t"])
        mg, _, _, _ = beam3d_mass(
            nodes[n1], nodes[n2], rho,
            p["A"], p["J"]
        )
        edofs = element_dofs(n1, n2)
        rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
        rows.extend(rr.ravel())
        cols.extend(cc.ravel())
        data.extend(mg.ravel())

    return coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()


def solve_modes(K, M, fixed_dofs, n_modes=6):
    """Solve K phi = lambda M phi on free DOFs.

    Returns frequencies in Hz, full-size mode vectors, and eigenvalues omega^2.
    """
    K = csr_matrix(K)
    M = csr_matrix(M)
    ndof = K.shape[0]

    fixed = np.unique(np.asarray(fixed_dofs, dtype=int))
    all_dofs = np.arange(ndof)
    free = np.setdiff1d(all_dofs, fixed)

    if len(free) <= 1:
        raise ValueError("Not enough free DOFs for modal analysis.")

    k = min(n_modes, len(free) - 1)
    if k < 1:
        raise ValueError("Need at least one requested mode.")

    # Shift-invert around zero efficiently returns the smallest positive modes.
    vals, vecs = eigsh(K[free][:, free], k=k, M=M[free][:, free], sigma=0.0, which="LM")
    order = np.argsort(vals)
    vals = np.real(vals[order])
    vecs = np.real(vecs[:, order])

    positive = vals > 1e-8
    vals = vals[positive]
    vecs = vecs[:, positive]

    omegas = np.sqrt(vals)
    freqs = omegas / (2.0 * np.pi)

    modes = np.zeros((ndof, len(vals)), dtype=float)
    modes[free, :] = vecs

    # Normalize each mode so max translational magnitude = 1 when possible.
    for j in range(modes.shape[1]):
        trans = modes[:, j].reshape((-1, 6))[:, :3]
        s = np.max(np.linalg.norm(trans, axis=1))
        if s > 0.0:
            modes[:, j] /= s

    return freqs, modes, vals
