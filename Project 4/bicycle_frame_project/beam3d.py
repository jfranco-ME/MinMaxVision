import numpy as np


def local_axes(x1, x2, reference=None):
    """Return robust right-handed local axes for a 3D beam.

    Rows of R are the local unit vectors expressed in global coordinates,
    therefore u_local = R @ u_global.
    """
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    dx = x2 - x1
    L = np.linalg.norm(dx)
    if L <= 0.0:
        raise ValueError("Zero-length beam element.")

    ex = dx / L

    if reference is None:
        # Prefer global +z as local z reference, except for nearly vertical members.
        reference = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(ex, reference)) > 0.90:
            reference = np.array([0.0, 1.0, 0.0])
    else:
        reference = np.asarray(reference, dtype=float)
        reference = reference / np.linalg.norm(reference)

    # Project reference into plane normal to ex; call that local ez.
    ez = reference - np.dot(reference, ex) * ex
    n = np.linalg.norm(ez)
    if n < 1e-12:
        raise ValueError("Reference vector is parallel to beam axis.")
    ez /= n

    # Right-handed basis: ex x ey = ez  -> ey = ez x ex
    ey = np.cross(ez, ex)
    ey /= np.linalg.norm(ey)

    R = np.vstack((ex, ey, ez))
    return R, L


def local_stiffness(E, G, A, Iy, Iz, J, L):
    """12x12 Euler-Bernoulli 3D frame-element stiffness matrix.

    Local DOF order:
    [u, v, w, rx, ry, rz] at node 1, then node 2.
    """
    if L <= 0.0:
        raise ValueError("Element length must be positive.")

    k = np.zeros((12, 12), dtype=float)

    # Axial
    a = E * A / L
    k[0, 0] = a
    k[0, 6] = -a
    k[6, 0] = -a
    k[6, 6] = a

    # Torsion about local x
    tor = G * J / L
    k[3, 3] = tor
    k[3, 9] = -tor
    k[9, 3] = -tor
    k[9, 9] = tor

    # Bending in local x-y plane: v with rz, bending about local z (Iz)
    c = E * Iz
    kv = np.array([
        [ 12*c/L**3,  6*c/L**2, -12*c/L**3,  6*c/L**2],
        [  6*c/L**2,  4*c/L,     -6*c/L**2,  2*c/L    ],
        [-12*c/L**3, -6*c/L**2,  12*c/L**3, -6*c/L**2],
        [  6*c/L**2,  2*c/L,     -6*c/L**2,  4*c/L    ],
    ])
    iv = [1, 5, 7, 11]
    for i in range(4):
        for j in range(4):
            k[iv[i], iv[j]] += kv[i, j]

    # Bending in local x-z plane: w with ry, bending about local y (Iy).
    # Sign convention follows right-hand-rule rotations about +y.
    c = E * Iy
    kw = np.array([
        [ 12*c/L**3, -6*c/L**2, -12*c/L**3, -6*c/L**2],
        [ -6*c/L**2,  4*c/L,      6*c/L**2,  2*c/L    ],
        [-12*c/L**3,  6*c/L**2,  12*c/L**3,  6*c/L**2],
        [ -6*c/L**2,  2*c/L,      6*c/L**2,  4*c/L    ],
    ])
    iw = [2, 4, 8, 10]
    for i in range(4):
        for j in range(4):
            k[iw[i], iw[j]] += kw[i, j]

    return k


def transformation_matrix(R):
    """12x12 global-to-local transformation matrix."""
    T = np.zeros((12, 12), dtype=float)
    for i in range(4):
        T[3*i:3*i+3, 3*i:3*i+3] = R
    return T


def beam3d_stiffness(x1, x2, E, G, A, Iy, Iz, J, reference=None):
    """Return global and local stiffness plus transformation information."""
    R, L = local_axes(x1, x2, reference=reference)
    k_local = local_stiffness(E, G, A, Iy, Iz, J, L)
    T = transformation_matrix(R)
    k_global = T.T @ k_local @ T
    return k_global, k_local, T, L


def local_consistent_mass(rho, A, J, L):
    """12x12 consistent mass matrix for a 3D Euler-Bernoulli frame element.

    Includes axial translation, bending in both transverse planes, and
    torsional rotary inertia rho*J. DOF order matches local_stiffness().
    """
    if L <= 0.0:
        raise ValueError("Element length must be positive.")

    m = np.zeros((12, 12), dtype=float)

    # Axial consistent mass.
    ma = rho * A * L / 6.0
    ia = [0, 6]
    m[np.ix_(ia, ia)] += ma * np.array([[2.0, 1.0], [1.0, 2.0]])

    # Torsional rotary inertia about local x.
    mt = rho * J * L / 6.0
    it = [3, 9]
    m[np.ix_(it, it)] += mt * np.array([[2.0, 1.0], [1.0, 2.0]])

    # Bending in local x-y plane: v with rz.
    mb = rho * A * L / 420.0
    Mv = np.array([
        [156.0,      22.0*L,   54.0,     -13.0*L],
        [22.0*L,     4.0*L**2, 13.0*L,   -3.0*L**2],
        [54.0,       13.0*L,   156.0,    -22.0*L],
        [-13.0*L,   -3.0*L**2, -22.0*L,   4.0*L**2],
    ])
    iv = [1, 5, 7, 11]
    m[np.ix_(iv, iv)] += mb * Mv

    # Bending in local x-z plane: w with ry. Since physical ry = -dw/dx,
    # the coupling signs are the transformed version of the standard beam matrix.
    Mw = np.array([
        [156.0,     -22.0*L,   54.0,      13.0*L],
        [-22.0*L,    4.0*L**2, -13.0*L,   -3.0*L**2],
        [54.0,      -13.0*L,   156.0,      22.0*L],
        [13.0*L,    -3.0*L**2, 22.0*L,     4.0*L**2],
    ])
    iw = [2, 4, 8, 10]
    m[np.ix_(iw, iw)] += mb * Mw

    return m


def beam3d_mass(x1, x2, rho, A, J, reference=None):
    """Return global/local consistent mass matrices and transformation data."""
    R, L = local_axes(x1, x2, reference=reference)
    m_local = local_consistent_mass(rho, A, J, L)
    T = transformation_matrix(R)
    m_global = T.T @ m_local @ T
    return m_global, m_local, T, L
