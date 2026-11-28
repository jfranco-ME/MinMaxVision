import numpy as np


def node_dofs(node_id):
    return np.arange(6*node_id, 6*node_id + 6, dtype=int)


def fixed_translations(node_id, components=(0, 1, 2)):
    return [6*node_id + c for c in components]


def build_load_case(case_id, n_nodes, joint_ids):
    """Return nodal load vector F and fixed DOFs for a named bicycle load case.

    DOF order per node: [ux, uy, uz, rx, ry, rz].

    Cases
    -----
    V   : -1200 N vertical load at seat/top-tube joint S.
    P-L : left-pedal equivalent load at bottom bracket B.
    P-R : right-pedal equivalent load at bottom bracket B.
    H+  : +600 N horizontal load at lower head tube HB.
    H-  : -600 N horizontal load at lower head tube HB.
    """
    F = np.zeros(6 * n_nodes, dtype=float)

    B = joint_ids["B"]
    S = joint_ids["S"]
    HB = joint_ids["HB"]
    RL = joint_ids["RL"]
    RR = joint_ids["RR"]

    case_id = case_id.upper()

    if case_id == "V":
        F[6*S + 2] = -1200.0
        # Rear dropouts: all translations fixed. Lower head tube: y,z fixed, x free.
        fixed = (
            fixed_translations(RL) +
            fixed_translations(RR) +
            fixed_translations(HB, components=(1, 2))
        )

    elif case_id in ("P-L", "P-R"):
        F[6*B + 2] = -1100.0
        F[6*B + 4] = +136.0  # My [N*m]
        F[6*B + 3] = -165.0 if case_id == "P-L" else +165.0  # Mx [N*m]
        # Pedaling fixture: rear dropouts and lower head tube fixed in translation.
        fixed = (
            fixed_translations(RL) +
            fixed_translations(RR) +
            fixed_translations(HB)
        )

    elif case_id in ("H+", "H-"):
        F[6*HB + 0] = +600.0 if case_id == "H+" else -600.0
        fixed = (
            fixed_translations(RL) +
            fixed_translations(RR) +
            fixed_translations(HB, components=(1, 2))
        )

    else:
        raise ValueError(f"Unknown load case: {case_id}")

    return F, np.array(sorted(set(fixed)), dtype=int)


def equilibrium_residual(nodes, F, reactions):
    """Return global force and moment equilibrium residual about the origin.

    For a correct static solution, both should be near zero:
      sum(F_applied + F_reaction) = 0
      sum(M_nodal + r x F) = 0
    """
    total = F + reactions
    nodal = total.reshape((-1, 6))

    force_res = np.sum(nodal[:, :3], axis=0)
    moment_res = np.sum(nodal[:, 3:], axis=0)
    for x, row in zip(nodes, nodal):
        moment_res += np.cross(x, row[:3])

    return force_res, moment_res
