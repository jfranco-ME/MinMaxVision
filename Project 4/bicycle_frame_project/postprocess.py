import numpy as np

from beam3d import beam3d_stiffness
from assembly import element_dofs
from sections import section_properties


def element_local_end_forces(nodes, element, U, E, G):
    """Recover local nodal/end forces [N,Vy,Vz,T,My,Mz] at each beam end."""
    n1, n2 = element["n1"], element["n2"]
    p = section_properties(element["D"], element["t"])
    _, k_local, T, L = beam3d_stiffness(
        nodes[n1], nodes[n2], E, G,
        p["A"], p["Iy"], p["Iz"], p["J"]
    )
    edofs = element_dofs(n1, n2)
    u_global = np.asarray(U)[edofs]
    u_local = T @ u_global
    f_local = k_local @ u_local
    return f_local, u_local, L, p


def end_von_mises(end_force, props):
    """Conservative CHS beam stress from axial+bending normal stress and torsion.

    Transverse shear is intentionally neglected, matching the Project 4 worked
    example's slender-member stress formula.
    """
    N = end_force[0]
    Tq = end_force[3]
    My = end_force[4]
    Mz = end_force[5]

    A = props["A"]
    I = props["Iy"]  # circular tube: Iy = Iz
    J = props["J"]
    r = props["r_outer"]

    sigma_ax = abs(N) / A
    sigma_b = r / I * np.sqrt(My**2 + Mz**2)
    sigma = sigma_ax + sigma_b
    tau = abs(Tq) * r / J
    sigma_vm = np.sqrt(sigma**2 + 3.0 * tau**2)

    return {
        "N": N,
        "T": Tq,
        "My": My,
        "Mz": Mz,
        "sigma_axial": sigma_ax,
        "sigma_bending": sigma_b,
        "tau_torsion": tau,
        "sigma_vm": sigma_vm,
    }


def recover_element_results(nodes, elements, U, E, G):
    """Recover end forces/stresses for every element."""
    results = []
    for i, e in enumerate(elements):
        f, u_local, L, props = element_local_end_forces(nodes, e, U, E, G)
        end1 = end_von_mises(f[:6], props)
        end2 = end_von_mises(f[6:], props)
        results.append({
            "element": i,
            "member": e.get("member", f"element_{i}"),
            "n1": e["n1"],
            "n2": e["n2"],
            "length": L,
            "f_local": f,
            "u_local": u_local,
            "end1": end1,
            "end2": end2,
            "sigma_vm_max": max(end1["sigma_vm"], end2["sigma_vm"]),
        })
    return results


def maximum_von_mises(results):
    """Return (max_stress, result_dict, end_label)."""
    best = None
    for r in results:
        for end_label in ("end1", "end2"):
            s = r[end_label]["sigma_vm"]
            if best is None or s > best[0]:
                best = (s, r, end_label)
    return best
