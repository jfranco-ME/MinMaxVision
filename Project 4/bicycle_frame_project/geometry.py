import numpy as np
from config import BASE_JOINTS, MEMBER_GROUPS, ELEMENTS_PER_MEMBER


def build_bicycle_mesh(joints=None, members=None, elements_per_member=ELEMENTS_PER_MEMBER):
    """Create a beam mesh while preserving shared physical joints.

    Internal subdivision nodes are unique to each physical member. Physical
    joints are shared so frame connectivity is exact.

    Returns
    -------
    nodes : (nnode, 3) ndarray
    elements : list[dict]
        Each dict contains node ids n1/n2 and its member/section data.
    joint_node_ids : dict[str, int]
    """
    if joints is None:
        joints = BASE_JOINTS
    if members is None:
        members = MEMBER_GROUPS

    nodes = []
    joint_node_ids = {}

    # Add all physical joints first.
    for name, xyz in joints.items():
        joint_node_ids[name] = len(nodes)
        nodes.append(np.asarray(xyz, dtype=float).copy())

    elements = []

    for member_name, start_name, end_name, D, t in members:
        x0 = np.asarray(joints[start_name], dtype=float)
        x1 = np.asarray(joints[end_name], dtype=float)

        chain = [joint_node_ids[start_name]]

        # Add only interior subdivision nodes.
        for j in range(1, elements_per_member):
            a = j / elements_per_member
            xyz = (1.0 - a) * x0 + a * x1
            chain.append(len(nodes))
            nodes.append(xyz)

        chain.append(joint_node_ids[end_name])

        for j in range(elements_per_member):
            elements.append({
                "n1": chain[j],
                "n2": chain[j + 1],
                "member": member_name,
                "D": D,
                "t": t,
            })

    return np.asarray(nodes), elements, joint_node_ids
