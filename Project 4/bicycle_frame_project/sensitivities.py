"""Adjoint/implicit sensitivities for the bicycle optimization.

The state dependence is differentiated analytically with adjoint solves.
Partial derivatives of element/global operators with respect to the 20 design
variables are evaluated by centered perturbations *without re-solving the FE
state*. This is very different from a whole-model finite-difference gradient:
for each PDE-based scalar response, the dependence u(d) is handled by the
adjoint/eigenvalue equations, so no extra static solve is needed per variable.
"""
import numpy as np
from scipy.sparse.linalg import spsolve

from config import E, G, RHO, SIGMA_ALLOW, FREQ_MIN, BUCKLING_MIN
from design import initial_design, design_to_model
from geometry import build_bicycle_mesh
from assembly import assemble_stiffness, element_dofs
from modal import assemble_mass
from postprocess import element_local_end_forces
from beam3d import beam3d_stiffness, local_axes, transformation_matrix
from sections import section_properties
from buckling import local_geometric_stiffness, assemble_geometric_stiffness
from optimization_analysis import LOAD_CASES, PEDAL_CASES, ks_max, ks_weights, frame_mass


def _model_from_d(d):
    joints, members = design_to_model(d)
    return build_bicycle_mesh(joints=joints, members=members)


def _step(dj):
    # Relative centered-partial step in physical SI units.
    return 1e-5 * max(abs(float(dj)), 1e-3)


def _solve_adjoint(K, rhs, fixed_dofs):
    ndof = K.shape[0]
    fixed = np.unique(np.asarray(fixed_dofs, dtype=int))
    free = np.setdiff1d(np.arange(ndof), fixed)
    lam = np.zeros(ndof, dtype=float)
    lam[free] = spsolve(K[free][:, free], np.asarray(rhs, dtype=float)[free])
    return lam


def _operator_derivatives(d):
    """Centered partial derivatives dK/dd_j and dM/dd_j, no state solves."""
    dK = []
    dM = []
    dm = np.zeros(len(d))
    for j in range(len(d)):
        h = _step(d[j])
        dp = np.array(d, copy=True); dp[j] += h
        dmj = np.array(d, copy=True); dmj[j] -= h

        np_, ep, _ = _model_from_d(dp)
        nm_, em, _ = _model_from_d(dmj)
        Kp = assemble_stiffness(np_, ep, E, G)
        Km = assemble_stiffness(nm_, em, E, G)
        Mp = assemble_mass(np_, ep, RHO)
        Mm = assemble_mass(nm_, em, RHO)
        dK.append((Kp - Km) * (0.5 / h))
        dM.append((Mp - Mm) * (0.5 / h))

        mp = frame_mass(np_, ep)
        mm = frame_mass(nm_, em)
        dm[j] = (mp - mm) / (2.0*h)
    return dK, dM, dm


def _stress_ks_fixed_states(d, U_stack, rho=50.0):
    nodes, elements, _ = _model_from_d(d)
    vals = []
    for U in U_stack:
        for e in elements:
            fl, _, _, props = element_local_end_forces(nodes, e, U, E, G)
            for off in (0, 6):
                N, Tq, My, Mz = fl[off+0], fl[off+3], fl[off+4], fl[off+5]
                A, I, J, r = props["A"], props["Iy"], props["J"], props["r_outer"]
                sigma = abs(N)/A + r/I*np.sqrt(My*My + Mz*Mz)
                tau = abs(Tq)*r/J
                vm = np.sqrt(sigma*sigma + 3.0*tau*tau)
                vals.append(vm / SIGMA_ALLOW)
    return ks_max(vals, rho=rho)


def _stress_explicit_partial(d, U_stack, rho=50.0):
    g = np.zeros(len(d))
    for j in range(len(d)):
        h = _step(d[j])
        dp = np.array(d, copy=True); dp[j] += h
        dm = np.array(d, copy=True); dm[j] -= h
        g[j] = (_stress_ks_fixed_states(dp, U_stack, rho) -
                _stress_ks_fixed_states(dm, U_stack, rho)) / (2.0*h)
    return g


def _stress_state_partials(d, analysis, rho=50.0):
    """Exact partial d(KS stress)/dU for each load case."""
    ratios = np.asarray(analysis["stress_ratios"], dtype=float)
    weights = ks_weights(ratios, rho=rho)
    nodes = analysis["nodes"]
    elements = analysis["elements"]
    ndof = analysis["K"].shape[0]

    out = {case: np.zeros(ndof, dtype=float) for case in LOAD_CASES}
    iw = 0
    for case in LOAD_CASES:
        U = analysis["states"][case]["U"]
        for e in elements:
            n1, n2 = e["n1"], e["n2"]
            props = section_properties(e["D"], e["t"])
            _, kl, T, _ = beam3d_stiffness(
                nodes[n1], nodes[n2], E, G,
                props["A"], props["Iy"], props["Iz"], props["J"]
            )
            edofs = element_dofs(n1, n2)
            ul = T @ U[edofs]
            fl = kl @ ul

            for off in (0, 6):
                N, Tq, My, Mz = fl[off+0], fl[off+3], fl[off+4], fl[off+5]
                A, I, J, r = props["A"], props["Iy"], props["J"], props["r_outer"]
                magM = np.sqrt(My*My + Mz*Mz)
                sigma = abs(N)/A + r/I*magM
                tau = abs(Tq)*r/J
                vm = np.sqrt(sigma*sigma + 3.0*tau*tau)

                df = np.zeros(12, dtype=float)
                if vm > 1e-30:
                    dvm_dsigma = sigma / vm
                    dvm_dtau = 3.0*tau / vm
                    df[off+0] = dvm_dsigma * np.sign(N) / A
                    if magM > 1e-30:
                        df[off+4] = dvm_dsigma * (r/I) * My/magM
                        df[off+5] = dvm_dsigma * (r/I) * Mz/magM
                    df[off+3] = dvm_dtau * np.sign(Tq) * r/J

                dr_du = (df @ kl @ T) / SIGMA_ALLOW
                out[case][edofs] += weights[iw] * dr_du
                iw += 1
    return out


def _stiffness_state_partials(analysis, bb_limit, rho=50.0):
    B = analysis["joint_ids"]["B"]
    dof = 6*B + 1
    vals = np.array([abs(analysis["states"][c]["U"][dof])/bb_limit for c in PEDAL_CASES])
    w = ks_weights(vals, rho=rho)
    out = {}
    for wi, case in zip(w, PEDAL_CASES):
        q = np.zeros(analysis["K"].shape[0])
        uy = analysis["states"][case]["U"][dof]
        q[dof] = wi * np.sign(uy) / bb_limit
        out[case] = q
    return out


def _frequency_gradient(d, analysis, dK, dM, rho=50.0):
    vals = np.asarray(analysis["omega2"], dtype=float)
    modes = np.asarray(analysis["modes"], dtype=float)
    M = analysis["M"]
    freqs = np.sqrt(vals)/(2.0*np.pi)
    util = FREQ_MIN/freqs
    w = ks_weights(util, rho=rho)

    phis = []
    for i in range(len(vals)):
        p = modes[:, i].copy()
        p /= np.sqrt(float(p @ (M @ p)))
        phis.append(p)

    grad = np.zeros(len(d))
    for j in range(len(d)):
        total = 0.0
        for i, (lam, p) in enumerate(zip(vals, phis)):
            dlam = float(p @ (dK[j] @ p) - lam * p @ (dM[j] @ p))
            du = -0.5 * util[i] / lam * dlam
            total += w[i] * du
        grad[j] = total
    return grad


def _buckling_records(analysis, rho=50.0):
    recs = []
    bvals = []
    K = analysis["K"]
    for case in LOAD_CASES:
        alphas = np.asarray(analysis["buckling"][case]["alphas"], dtype=float)
        modes = np.asarray(analysis["buckling"][case]["modes"], dtype=float)
        for i, alpha in enumerate(alphas):
            mu = 1.0/alpha
            p = modes[:, i].copy()
            p /= np.sqrt(float(p @ (K @ p)))  # p^T K p = 1
            recs.append((case, mu, p))
            bvals.append(BUCKLING_MIN*mu)
    w = ks_weights(np.asarray(bvals), rho=rho)
    return [(c, mu, p, wi) for (c, mu, p), wi in zip(recs, w)]


def _buckling_state_partials(d, analysis, rho=50.0):
    """Exact partial of smooth buckling utilization w.r.t. each static state U."""
    records = _buckling_records(analysis, rho=rho)
    nodes = analysis["nodes"]
    elements = analysis["elements"]
    ndof = analysis["K"].shape[0]
    out = {case: np.zeros(ndof) for case in LOAD_CASES}

    for case in LOAD_CASES:
        case_rec = [(mu, p, w) for c, mu, p, w in records if c == case]
        if not case_rec:
            continue
        for e in elements:
            n1, n2 = e["n1"], e["n2"]
            props = section_properties(e["D"], e["t"])
            _, kl, T, L = beam3d_stiffness(
                nodes[n1], nodes[n2], E, G,
                props["A"], props["Iy"], props["Iz"], props["J"]
            )
            edofs = element_dofs(n1, n2)
            kg_unit_global = T.T @ local_geometric_stiffness(1.0, L) @ T

            # Pc = .5*(f0-f6), f = kl*T*u_e.
            selector = np.zeros(12)
            selector[0] = 0.5
            selector[6] = -0.5
            dPc_du = selector @ kl @ T

            factor = 0.0
            for mu, p, wi in case_rec:
                pe = p[edofs]
                factor += (BUCKLING_MIN * wi) * float(pe @ (kg_unit_global @ pe))
            out[case][edofs] += factor * dPc_du
    return out


def _buckling_weighted_scalar(d, U, case, records):
    """Weighted eigenvalue-sensitivity scalar at fixed U for one load case."""
    nodes, elements, _ = _model_from_d(d)
    K = assemble_stiffness(nodes, elements, E, G)
    KG, _ = assemble_geometric_stiffness(nodes, elements, U, E, G)
    total = 0.0
    for c, mu, p, wi in records:
        if c != case:
            continue
        total += (BUCKLING_MIN*wi) * float(p @ (KG @ p) - mu * p @ (K @ p))
    return total


def _buckling_explicit_partial(d, analysis, rho=50.0):
    records = _buckling_records(analysis, rho=rho)
    grad = np.zeros(len(d))
    for j in range(len(d)):
        h = _step(d[j])
        dp = np.array(d, copy=True); dp[j] += h
        dm = np.array(d, copy=True); dm[j] -= h
        total_p = 0.0
        total_m = 0.0
        for case in LOAD_CASES:
            U = analysis["states"][case]["U"]
            total_p += _buckling_weighted_scalar(dp, U, case, records)
            total_m += _buckling_weighted_scalar(dm, U, case, records)
        grad[j] = (total_p - total_m)/(2.0*h)
    return grad


def all_gradients_physical(d, analysis, reference, rho=50.0, include_buckling=True):
    d = np.asarray(d, dtype=float)
    dK, dM, dm = _operator_derivatives(d)

    # Objective: mass/m0 is explicit.
    obj = dm / reference["mass0"]

    # Stress KS: explicit section/geometry term + adjoint state term.
    U_stack = np.stack([analysis["states"][c]["U"] for c in LOAD_CASES])
    stress_grad = _stress_explicit_partial(d, U_stack, rho=rho)
    stress_u = _stress_state_partials(d, analysis, rho=rho)
    stress_lam = {}
    for case in LOAD_CASES:
        stress_lam[case] = _solve_adjoint(
            analysis["K"], -stress_u[case], analysis["states"][case]["fixed"]
        )
    for j in range(len(d)):
        for case in LOAD_CASES:
            stress_grad[j] += float(stress_lam[case] @ (dK[j] @ analysis["states"][case]["U"]))

    # Bottom-bracket stiffness KS: no explicit d dependence at fixed U.
    stiff_grad = np.zeros(len(d))
    stiff_u = _stiffness_state_partials(analysis, reference["bb_limit"], rho=rho)
    stiff_lam = {}
    for case in PEDAL_CASES:
        stiff_lam[case] = _solve_adjoint(
            analysis["K"], -stiff_u[case], analysis["states"][case]["fixed"]
        )
    for j in range(len(d)):
        for case in PEDAL_CASES:
            stiff_grad[j] += float(stiff_lam[case] @ (dK[j] @ analysis["states"][case]["U"]))

    # Frequency generalized-eigenvalue sensitivity.
    freq_grad = _frequency_gradient(d, analysis, dK, dM, rho=rho)

    if include_buckling:
        # Buckling eigenvalue sensitivity plus adjoint through axial forces N(u).
        buck_grad = _buckling_explicit_partial(d, analysis, rho=rho)
        buck_u = _buckling_state_partials(d, analysis, rho=rho)
        buck_lam = {}
        for case in LOAD_CASES:
            buck_lam[case] = _solve_adjoint(
                analysis["K"], -buck_u[case], analysis["states"][case]["fixed"]
            )
        for j in range(len(d)):
            for case in LOAD_CASES:
                buck_grad[j] += float(buck_lam[case] @ (dK[j] @ analysis["states"][case]["U"]))
        jac = np.vstack((stress_grad, stiff_grad, freq_grad, buck_grad))
    else:
        jac = np.vstack((stress_grad, stiff_grad, freq_grad))

    return obj, jac


def all_gradients_normalized(d, analysis, reference, rho=50.0, include_buckling=True):
    obj_d, jac_d = all_gradients_physical(d, analysis, reference, rho=rho, include_buckling=include_buckling)
    d0 = initial_design()
    return obj_d*d0, jac_d*d0[None, :]
