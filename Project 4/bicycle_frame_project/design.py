import numpy as np

from config import BASE_JOINTS, MEMBER_GROUPS

# Design-vector convention (physical SI units):
# [D1,t1, D2,t2, ..., D8,t8, x_S,z_S,x_HT,z_HT]
MEMBER_NAMES = [m[0] for m in MEMBER_GROUPS]


def initial_design():
    vals = []
    for _, _, _, D, t in MEMBER_GROUPS:
        vals.extend([D, t])
    vals.extend([
        BASE_JOINTS["S"][0], BASE_JOINTS["S"][2],
        BASE_JOINTS["HT"][0], BASE_JOINTS["HT"][2],
    ])
    return np.asarray(vals, dtype=float)


# Bounds follow the frozen problem specification.
_MEMBER_BOUNDS = [
    # D_min, D_max, t_min, t_max [m]
    (0.025, 0.050, 0.0010, 0.0030),  # top tube
    (0.030, 0.060, 0.0010, 0.0030),  # down tube
    (0.028, 0.045, 0.0010, 0.0030),  # seat tube
    (0.035, 0.055, 0.0015, 0.0040),  # head tube
    (0.016, 0.032, 0.0010, 0.0030),  # left chain stay
    (0.016, 0.032, 0.0010, 0.0030),  # right chain stay
    (0.012, 0.028, 0.0008, 0.0025),  # left seat stay
    (0.012, 0.028, 0.0008, 0.0025),  # right seat stay
]

_SHAPE_BOUNDS = [
    (-0.175, -0.135),  # x_S
    ( 0.505,  0.540),  # z_S
    ( 0.379,  0.409),  # x_HT
    ( 0.563,  0.593),  # z_HT
]


def physical_bounds():
    lb, ub = [], []
    for Dmin, Dmax, tmin, tmax in _MEMBER_BOUNDS:
        lb.extend([Dmin, tmin])
        ub.extend([Dmax, tmax])
    for lo, hi in _SHAPE_BOUNDS:
        lb.append(lo)
        ub.append(hi)
    return np.asarray(lb), np.asarray(ub)


def normalized_initial_design():
    # x = d/d0. All components of d0 are nonzero.
    return np.ones_like(initial_design())


def normalized_bounds():
    d0 = initial_design()
    lb, ub = physical_bounds()
    a = lb / d0
    b = ub / d0
    return np.minimum(a, b), np.maximum(a, b)


def normalized_to_physical(x):
    x = np.asarray(x, dtype=float)
    d0 = initial_design()
    if x.shape != d0.shape:
        raise ValueError(f"Expected design vector shape {d0.shape}, got {x.shape}.")
    return x * d0


def physical_to_normalized(d):
    d = np.asarray(d, dtype=float)
    return d / initial_design()


def design_to_model(d):
    """Convert a physical design vector into joints and MEMBER_GROUPS format."""
    d = np.asarray(d, dtype=float)
    if d.size != 20:
        raise ValueError("Bicycle design must have exactly 20 variables.")

    joints = {k: np.asarray(v, dtype=float).copy() for k, v in BASE_JOINTS.items()}

    joints["S"][0] = d[16]
    joints["S"][2] = d[17]
    joints["HT"][0] = d[18]
    joints["HT"][2] = d[19]

    # Preserve the baseline head-tube vector, so head-tube length and angle stay fixed.
    head_offset = BASE_JOINTS["HB"] - BASE_JOINTS["HT"]
    joints["HB"] = joints["HT"] + head_offset

    members = []
    for i, (name, start, end, _, _) in enumerate(MEMBER_GROUPS):
        D = d[2*i]
        t = d[2*i + 1]
        members.append((name, start, end, float(D), float(t)))

    return joints, members


def design_labels():
    labels = []
    for name in MEMBER_NAMES:
        labels.extend([f"D_{name}", f"t_{name}"])
    labels.extend(["x_S", "z_S", "x_HT", "z_HT"])
    return labels


def print_design_table(d):
    d = np.asarray(d, dtype=float)
    lines = []
    for i, name in enumerate(MEMBER_NAMES):
        lines.append((name, 1000*d[2*i], 1000*d[2*i+1]))
    return lines
