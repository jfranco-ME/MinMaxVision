import numpy as np
from config import E, G, RHO
from geometry import build_bicycle_mesh
from sections import section_properties
from assembly import assemble_stiffness


def main():
    nodes, elements, joint_ids = build_bicycle_mesh()
    K = assemble_stiffness(nodes, elements, E, G)

    mass = 0.0
    member_lengths = {}
    for e in elements:
        x1 = nodes[e["n1"]]
        x2 = nodes[e["n2"]]
        L = np.linalg.norm(x2 - x1)
        p = section_properties(e["D"], e["t"])
        mass += RHO * p["A"] * L
        member_lengths[e["member"]] = member_lengths.get(e["member"], 0.0) + L

    print(f"Nodes: {len(nodes)}")
    print(f"Elements: {len(elements)}")
    print(f"Global DOFs: {6*len(nodes)}")
    print(f"K shape: {K.shape}, nnz={K.nnz}")
    print(f"Baseline tube mass: {mass:.4f} kg")
    print("\nPhysical member lengths:")
    for name, L in member_lengths.items():
        print(f"  {name:20s} {1000*L:8.2f} mm")

    print("\nJoint node IDs:")
    for name, idx in joint_ids.items():
        print(f"  {name:3s} -> node {idx:2d}, xyz = {nodes[idx]}")


if __name__ == "__main__":
    main()
