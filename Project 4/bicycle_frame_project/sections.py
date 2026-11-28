import numpy as np


def section_properties(D, t):
    """Circular hollow section properties.

    Parameters
    ----------
    D : float
        Outer diameter [m].
    t : float
        Wall thickness [m].

    Returns
    -------
    dict with A, Iy, Iz, J, r_outer, r_g, D_inner.
    """
    if D <= 0.0 or t <= 0.0:
        raise ValueError("D and t must be positive.")
    if 2.0 * t >= D:
        raise ValueError("Tube wall is too thick: require 2*t < D.")

    Di = D - 2.0 * t
    A = np.pi / 4.0 * (D**2 - Di**2)
    I = np.pi / 64.0 * (D**4 - Di**4)
    J = np.pi / 32.0 * (D**4 - Di**4)
    r_g = np.sqrt(I / A)

    return {
        "A": A,
        "Iy": I,
        "Iz": I,
        "J": J,
        "r_outer": D / 2.0,
        "r_g": r_g,
        "D_inner": Di,
    }
