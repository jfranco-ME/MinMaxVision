import numpy as np

# Material: 6061-T6 aluminum baseline
E = 69.0e9          # Pa
NU = 0.33
G = E / (2.0 * (1.0 + NU))
RHO = 2700.0        # kg/m^3
SIGMA_ALLOW = 150e6 # Pa (project design limit)

# Baseline physical joints, meters.
# Axes: +x forward, +y bicycle-left, +z upward.
BASE_JOINTS = {
    "B":  np.array([ 0.000,  0.000, 0.000]),  # bottom bracket
    "S":  np.array([-0.155,  0.000, 0.523]),  # seat/top-tube joint
    "HT": np.array([ 0.394,  0.000, 0.578]),  # head-tube top
    "HB": np.array([ 0.442,  0.000, 0.415]),  # head-tube bottom
    "RL": np.array([-0.415,  0.065, 0.070]),  # rear dropout, left
    "RR": np.array([-0.415, -0.065, 0.070]),  # rear dropout, right
}

# Each tuple: member_name, start_joint, end_joint, outer diameter D [m], wall t [m]
MEMBER_GROUPS = [
    ("top_tube",         "S",  "HT", 0.035, 0.0015),
    ("down_tube",        "B",  "HB", 0.045, 0.0018),
    ("seat_tube",        "B",  "S",  0.035, 0.0018),
    ("head_tube",        "HB", "HT", 0.044, 0.0025),
    ("left_chain_stay",  "B",  "RL", 0.024, 0.0015),
    ("right_chain_stay", "B",  "RR", 0.024, 0.0015),
    ("left_seat_stay",   "S",  "RL", 0.018, 0.0012),
    ("right_seat_stay",  "S",  "RR", 0.018, 0.0012),
]

ELEMENTS_PER_MEMBER = 4

# Initial optimization requirement targets. These are frozen before optimization
# but can be revised once during model-definition/verification if justified.
FREQ_MIN = 30.0       # Hz
BUCKLING_MIN = 2.0    # load factor
BB_STIFFNESS_FACTOR = 1.10  # optimized |u_BB| <= factor * baseline value
