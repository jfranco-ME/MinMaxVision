import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from beam3d import beam3d_stiffness
from sections import section_properties


def element_dofs(n1, n2):
    d1 = np.arange(6*n1, 6*n1 + 6, dtype=int)
    d2 = np.arange(6*n2, 6*n2 + 6, dtype=int)
    return np.concatenate((d1, d2))


def assemble_stiffness(nodes, elements, E, G):
    ndof = 6 * len(nodes)
    rows, cols, data = [], [], []

    for e in elements:
        n1, n2 = e["n1"], e["n2"]
        p = section_properties(e["D"], e["t"])
        kg, _, _, _ = beam3d_stiffness(
            nodes[n1], nodes[n2], E, G,
            p["A"], p["Iy"], p["Iz"], p["J"]
        )
        edofs = element_dofs(n1, n2)

        rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
        rows.extend(rr.ravel())
        cols.extend(cc.ravel())
        data.extend(kg.ravel())

    K = coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K


def solve_linear(K, F, fixed_dofs):
    """Solve KU=F by partitioning free and prescribed-zero DOFs.

    Returns displacement U and full reaction vector R = KU - F.
    """
    K = csr_matrix(K)
    F = np.asarray(F, dtype=float)
    ndof = K.shape[0]

    fixed = np.unique(np.asarray(fixed_dofs, dtype=int))
    all_dofs = np.arange(ndof)
    free = np.setdiff1d(all_dofs, fixed)

    U = np.zeros(ndof, dtype=float)
    U[free] = spsolve(K[free][:, free], F[free])
    reactions = K @ U - F
    return U, reactions
