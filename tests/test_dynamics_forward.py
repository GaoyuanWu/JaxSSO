"""
Forward physics and numerical accuracy validation tests for `JaxSSO.dynamics` (Plan 4).
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from JaxSSO import (
    Model,
    assemble_k,
    assemble_m,
    from_model,
    modal_participation,
    modal_solve,
    modal_transient_solve,
    newmark_solve,
    rayleigh_coefficients,
)
from JaxSSO.assemblemodel import partition_matrix, seismic_influence_matrix


def _build_hybrid_3d_structure():
    """Build a 3D hybrid structure containing Y-aligned & skew BeamCols, inclined Trusses, Quads, and nodal mass."""
    model = Model()
    # 4 base nodes (z = 0) and 4 top deck nodes (z = 3.0, slightly tilted/warped in z? planar quad at z = 3.0)
    model.add_node(0, 0.0, 0.0, 0.0)
    model.add_node(1, 4.0, 0.0, 0.0)
    model.add_node(2, 4.0, 3.0, 0.0)
    model.add_node(3, 0.0, 3.0, 0.0)

    model.add_node(4, 0.2, 0.1, 3.0)
    model.add_node(5, 3.8, 0.1, 3.0)
    model.add_node(6, 3.8, 2.9, 3.0)
    model.add_node(7, 0.2, 2.9, 3.0)

    for base_nid in (0, 1, 2, 3):
        model.add_support(base_nid, [1, 1, 1, 1, 1, 1])

    E_s, G_s, rho_s = 2.0e11, 7.7e10, 7850.0
    A_c, Iy_c, Iz_c, J_c = 0.025, 1.2e-4, 1.5e-4, 2.0e-4

    # 4 inclined columns
    for eid, (b_nid, t_nid) in enumerate([(0, 4), (1, 5), (2, 6), (3, 7)]):
        model.add_beamcol(eid, b_nid, t_nid, E_s, G_s, Iy_c, Iz_c, J_c, A_c, rho=rho_s)

    # Perimeter girders (elements 5 and 7 are strictly Y-aligned: Cxz == 0!)
    model.add_beamcol(4, 4, 5, E_s, G_s, Iy_c, Iz_c, J_c, A_c, rho=rho_s)
    model.add_beamcol(5, 5, 6, E_s, G_s, Iy_c, Iz_c, J_c, A_c, rho=rho_s)
    model.add_beamcol(6, 6, 7, E_s, G_s, Iy_c, Iz_c, J_c, A_c, rho=rho_s)
    model.add_beamcol(7, 7, 4, E_s, G_s, Iy_c, Iz_c, J_c, A_c, rho=rho_s)

    # 2 diagonal 3D Truss braces
    A_tr = 0.006
    model.add_truss(0, 0, 5, E_s, A_tr, rho=rho_s)
    model.add_truss(1, 1, 6, E_s, A_tr, rho=rho_s)

    # Top MITC-4 Quad deck slab
    t_q, E_c, nu_c, rho_c = 0.18, 3.0e10, 0.2, 2400.0
    model.add_quad(0, 4, 5, 6, 7, t_q, E_c, nu_c, rho=rho_c)

    # Concentrated non-structural mass at node 4
    m_lump = 350.0
    model.add_nodal_mass(4, m_lump)
    return model


@pytest.mark.parametrize("mass_type", ["consistent", "lumped"])
def test_mass_matrix_invariants_all_elements_and_orientations(mass_type):
    model = _build_hybrid_3d_structure()
    mesh, params = from_model(model)

    M_bcoo = assemble_m(mesh, params, mass_type=mass_type)
    M_dense = np.asarray(M_bcoo.todense())

    # 1. Exact symmetry
    np.testing.assert_allclose(M_dense, M_dense.T, rtol=1e-13, atol=1e-13)

    # 2. Positive-definiteness on free DOFs
    M_uu = partition_matrix(M_bcoo, mesh.unknown_id, mesh.dof_to_free)
    M_uu_dense = np.asarray(M_uu.todense())
    eigvals = np.linalg.eigvalsh(0.5 * (M_uu_dense + M_uu_dense.T))
    assert float(np.min(eigvals)) > 0.0

    # 3. Exact rigid-body translational mass conservation in X, Y, Z
    crds_np = np.asarray(params.crds)
    bc_lengths = np.linalg.norm(
        crds_np[mesh.cnct_beamcols[:, 1]] - crds_np[mesh.cnct_beamcols[:, 0]], axis=1
    )
    expected_bc_mass = float(np.sum(np.asarray(params.rho_beamcols) * np.asarray(params.prop_beamcols[:, 5]) * bc_lengths))

    tr_lengths = np.linalg.norm(
        crds_np[mesh.cnct_trusses[:, 1]] - crds_np[mesh.cnct_trusses[:, 0]], axis=1
    )
    expected_tr_mass = float(np.sum(np.asarray(params.rho_trusses) * np.asarray(params.prop_trusses[:, 1]) * tr_lengths))

    # Top deck rectangle (3.6 m x 2.8 m)
    expected_qd_mass = 3.6 * 2.8 * 0.18 * 2400.0
    expected_total_mass = expected_bc_mass + expected_tr_mass + expected_qd_mass + 350.0

    gamma = np.asarray(seismic_influence_matrix(mesh.ndof))
    rigid_mass_3x3 = gamma.T @ M_dense @ gamma
    np.testing.assert_allclose(rigid_mass_3x3, expected_total_mass * np.eye(3), rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
@pytest.mark.parametrize(
    "axis_vec",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),  # Y-aligned Cxz == 0 branch
        np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0),  # general 3D skew axis
    ],
)
def test_beamcol_cantilever_natural_frequencies_all_orientations(which_solver, axis_vec):
    """Verify 3D Euler-Bernoulli cantilever flexural, axial, and torsional eigenfrequencies."""
    L_tot = 4.0
    n_ele = 8
    E = 2.1e11
    G = 8.0e10
    rho = 7800.0
    A = 0.01
    I = 8.0e-6  # axisymmetric Iy = Iz = I so bending frequency is independent of roll angle
    J = 1.6e-5  # circular section J = Ip = Iy + Iz = 2*I

    model = Model()
    for i in range(n_ele + 1):
        pt = (L_tot * i / n_ele) * axis_vec
        model.add_node(i, float(pt[0]), float(pt[1]), float(pt[2]))
    model.add_support(0, [1, 1, 1, 1, 1, 1])
    for e in range(n_ele):
        model.add_beamcol(e, e, e + 1, E, G, I, I, J, A, rho=rho)

    res = model.modal_analysis(n_modes=6, mass_type="consistent", which_solver=which_solver)
    omegas = np.asarray(res.omegas)

    # Analytical Euler-Bernoulli cantilever bending modes (each appears with multiplicity 2 because Iy == Iz)
    beta1_L = 1.875104068711961
    beta2_L = 4.694091132974175
    beta3_L = 7.854757438237613
    w_b1 = (beta1_L ** 2) * np.sqrt(E * I / (rho * A * L_tot ** 4))
    w_b2 = (beta2_L ** 2) * np.sqrt(E * I / (rho * A * L_tot ** 4))
    w_b3 = (beta3_L ** 2) * np.sqrt(E * I / (rho * A * L_tot ** 4))

    np.testing.assert_allclose(omegas[0:2], [w_b1, w_b1], rtol=5e-4)
    np.testing.assert_allclose(omegas[2:4], [w_b2, w_b2], rtol=3e-3)
    np.testing.assert_allclose(omegas[4:6], [w_b3, w_b3], rtol=1.5e-2)

    # Verify M_uu-orthonormality of returned mode shapes
    mesh, params = from_model(model)
    M_uu = np.asarray(
        partition_matrix(assemble_m(mesh, params), mesh.unknown_id, mesh.dof_to_free).todense()
    )
    Phi = np.asarray(res.modes_free)
    np.testing.assert_allclose(Phi.T @ M_uu @ Phi, np.eye(6), atol=1e-11)


def test_truss_rod_axial_natural_frequencies():
    """Verify 1D/3D skew-oriented Truss bar chain axial natural frequencies vs discrete FE & continuum rod theory."""
    L_tot = 5.0
    n_ele = 24
    E = 2.0e11
    A = 0.004
    rho = 7850.0
    e_dir = np.array([2.0, -1.0, 2.0]) / 3.0
    n1 = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    n2 = np.cross(e_dir, n1)

    model = Model()
    for i in range(n_ele + 1):
        pt = (L_tot * i / n_ele) * e_dir
        model.add_node(i, float(pt[0]), float(pt[1]), float(pt[2]))
    model.add_support(0, [1, 1, 1, 1, 1, 1])

    # Restrain transverse motion via stiff lateral guide bars so pure axial rod modes are isolated in skew 3D
    E_guide = 1e4 * E
    base_guide = n_ele + 1
    for i in range(1, n_ele + 1):
        pt = (L_tot * i / n_ele) * e_dir
        g1 = base_guide + 2 * (i - 1)
        g2 = g1 + 1
        p1 = pt + 0.5 * n1
        p2 = pt + 0.5 * n2
        model.add_node(g1, float(p1[0]), float(p1[1]), float(p1[2]))
        model.add_node(g2, float(p2[0]), float(p2[1]), float(p2[2]))
        model.add_support(g1, [1, 1, 1, 1, 1, 1])
        model.add_support(g2, [1, 1, 1, 1, 1, 1])

    eid = 0
    for e in range(n_ele):
        model.add_truss(eid, e, e + 1, E, A, rho=rho)
        eid += 1
    for i in range(1, n_ele + 1):
        g1 = base_guide + 2 * (i - 1)
        g2 = g1 + 1
        model.add_truss(eid, i, g1, E_guide, A, rho=0.0)
        model.add_truss(eid + 1, i, g2, E_guide, A, rho=0.0)
        eid += 2

    mesh, params = from_model(model)
    res_cons = modal_solve(mesh, params, n_modes=3, mass_type="consistent", which_solver="sparse")
    res_lump = modal_solve(mesh, params, n_modes=3, mass_type="lumped", which_solver="dense")

    c_wave = np.sqrt(E / rho)
    h_ele = L_tot / n_ele
    ks = np.array([1, 2, 3])
    thetas = (2 * ks - 1) * np.pi / (2.0 * n_ele)
    # Exact discrete Sturm-Liouville FE dispersion relations for linear bar elements:
    w_disc_cons = (c_wave / h_ele) * np.sqrt(6.0 * (1.0 - np.cos(thetas)) / (2.0 + np.cos(thetas)))
    w_continuum = (2 * ks - 1) * np.pi * c_wave / (2.0 * L_tot)

    np.testing.assert_allclose(np.asarray(res_cons.omegas), w_disc_cons, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(res_cons.omegas), w_continuum, rtol=5e-3)
    np.testing.assert_allclose(np.asarray(res_lump.omegas), w_continuum, rtol=1e-2)


def test_quad_simply_supported_plate_navier_frequencies():
    """Verify simply-supported MITC-4 rectangular plate natural frequencies against Navier analytical formula."""
    a, b, h = 2.0, 1.4, 0.02
    E, nu, rho = 2.0e11, 0.3, 7850.0
    nx, ny = 16, 12  # >950 free DOFs, exercising sparse shift-invert ARPACK with >=6 elements/half-wave

    model = Model()
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            nid = iy * (nx + 1) + ix
            x = a * ix / nx
            y = b * iy / ny
            model.add_node(nid, x, y, 0.0)
            # Hard simple support on perimeter, plus in-plane restraint so pure plate bending modes appear first
            on_x = ix == 0 or ix == nx
            on_y = iy == 0 or iy == ny
            if on_x and on_y:
                model.add_support(nid, [1, 1, 1, 1, 1, 1])
            elif on_x:
                # Edge x = 0, a: uz = 0, rx (tangential rotation d(uz)/dy) = 0, in-plane ux, uy, rz restrained
                model.add_support(nid, [1, 1, 1, 1, 0, 1])
            elif on_y:
                # Edge y = 0, b: uz = 0, ry (tangential rotation -d(uz)/dx) = 0, in-plane ux, uy, rz restrained
                model.add_support(nid, [1, 1, 1, 0, 1, 1])
            else:
                # Interior node: free in all 6 DOFs (tests absence of spurious drilling modes!)
                pass

    eid = 0
    for iy in range(ny):
        for ix in range(nx):
            n0 = iy * (nx + 1) + ix
            n1 = n0 + 1
            n2 = n1 + (nx + 1)
            n3 = n0 + (nx + 1)
            model.add_quad(eid, n0, n1, n2, n3, h, E, nu, rho=rho)
            eid += 1

    mesh, params = from_model(model)
    assert mesh.unknown_id.shape[0] > 350

    res_sparse = modal_solve(mesh, params, n_modes=4, mass_type="consistent", which_solver="sparse")
    res_dense = modal_solve(mesh, params, n_modes=4, mass_type="consistent", which_solver="dense")

    # Sparse ARPACK and Dense Cholesky must agree to ~1e-10
    np.testing.assert_allclose(np.asarray(res_sparse.omegas_sq), np.asarray(res_dense.omegas_sq), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(res_sparse.modes_free), np.asarray(res_dense.modes_free), rtol=1e-8, atol=1e-10)

    # Navier analytical Kirchhoff plate frequencies (including m=3 since mode (3,1) < mode (2,2) for a/b = 2.0/1.4!)
    D = E * (h ** 3) / (12.0 * (1.0 - nu ** 2))
    navier_modes = sorted(
        np.pi ** 2 * ((m / a) ** 2 + (n / b) ** 2) * np.sqrt(D / (rho * h))
        for m in (1, 2, 3)
        for n in (1, 2, 3)
    )[:4]
    np.testing.assert_allclose(np.asarray(res_sparse.omegas), np.array(navier_modes), rtol=3.5e-2)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_newmark_duhamel_analytical_damped_response(which_solver):
    """Verify Newmark-beta against exact analytical damped SDOF response under harmonic + IC excitation."""
    # Exact SDOF axial bar + concentrated tip mass (massless bar rho=0, lumped tip mass m_tip)
    L = 2.0
    E = 1.0e8
    A = 0.01
    k_exact = E * A / L  # 5.0e5 N/m
    m_exact = 500.0      # kg -> omega_n = sqrt(1000) = 31.6227766 rad/s (f_n ~ 5.03 Hz)
    wn = np.sqrt(k_exact / m_exact)
    zeta = 0.06

    model = Model()
    model.add_node(0, 0.0, 0.0, 0.0)
    model.add_node(1, L, 0.0, 0.0)
    model.add_support(0, [1, 1, 1, 1, 1, 1])
    model.add_support(1, [0, 1, 1, 1, 1, 1])  # only ux at node 1 is free!
    model.add_truss(0, 0, 1, E, A, rho=0.0)
    model.add_nodal_mass(1, m_exact)

    mesh, params = from_model(model)
    alpha_m = 2.0 * zeta * wn
    beta_k = 0.0

    dt = 0.0005  # fine step (~1/400 of T_n) to isolate Newmark accuracy against analytical ODE
    n_steps = 801
    t = np.arange(n_steps) * dt
    W = 0.7 * wn
    F0 = 12000.0
    u0_val = 0.012
    v0_val = -0.15

    f_t = np.zeros((n_steps, mesh.ndof))
    f_t[:, 6] = F0 * np.sin(W * t)
    u0_full = np.zeros(mesh.ndof)
    v0_full = np.zeros(mesh.ndof)
    u0_full[6] = u0_val
    v0_full[6] = v0_val

    res = newmark_solve(
        mesh,
        params,
        dt=dt,
        f_t=jnp.asarray(f_t),
        alpha_m=alpha_m,
        beta_k=beta_k,
        u0=jnp.asarray(u0_full),
        v0=jnp.asarray(v0_full),
        which_solver=which_solver,
    )
    u_num = np.asarray(res.u[:, 6])

    # Exact closed-form analytical solution of m u'' + c u' + k u = F0 sin(W t)
    wd = wn * np.sqrt(1.0 - zeta ** 2)
    r = W / wn
    denom = (1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2
    C_p = (F0 / k_exact) * (1.0 - r ** 2) / denom
    D_p = -(F0 / k_exact) * (2.0 * zeta * r) / denom
    # u(t) = exp(-zeta*wn*t) * (A_h cos(wd t) + B_h sin(wd t)) + C_p sin(W t) + D_p cos(W t)
    A_h = u0_val - D_p
    B_h = (v0_val + zeta * wn * A_h - C_p * W) / wd
    u_exact = np.exp(-zeta * wn * t) * (A_h * np.cos(wd * t) + B_h * np.sin(wd * t)) + C_p * np.sin(W * t) + D_p * np.cos(W * t)

    np.testing.assert_allclose(u_num, u_exact, rtol=5e-4, atol=1e-5)


def test_newmark_symplectic_energy_conservation():
    """Verify exact discrete mechanical energy conservation for undamped free vibration (beta=1/4, gamma=1/2)."""
    model = _build_hybrid_3d_structure()
    mesh, params = from_model(model)

    modal = modal_solve(mesh, params, n_modes=3, which_solver="dense")
    # Initialize free vibration with a superposition of modes 1 & 2
    u0_full = np.asarray(0.01 * modal.modes[:, 0] - 0.005 * modal.modes[:, 1])
    v0_full = np.asarray(0.08 * modal.modes[:, 1] + 0.04 * modal.modes[:, 2])

    dt = 0.002
    n_steps = 250
    f_zero = jnp.zeros((n_steps, mesh.ndof))

    res = newmark_solve(
        mesh,
        params,
        dt=dt,
        f_t=f_zero,
        alpha_m=0.0,
        beta_k=0.0,
        u0=jnp.asarray(u0_full),
        v0=jnp.asarray(v0_full),
        beta=0.25,
        gamma=0.5,
        which_solver="sparse",
    )

    K_d = np.asarray(assemble_k(mesh, params).todense())
    M_d = np.asarray(assemble_m(mesh, params).todense())
    U = np.asarray(res.u)
    V = np.asarray(res.v)

    ke = 0.5 * np.einsum("ti,ij,tj->t", V, M_d, V)
    pe = 0.5 * np.einsum("ti,ij,tj->t", U, K_d, U)
    total_energy = ke + pe
    assert total_energy[0] > 0.0
    np.testing.assert_allclose(total_energy, total_energy[0], rtol=1e-12, atol=1e-14)


def test_seismic_base_excitation_and_modal_superposition_equivalence():
    """Verify 3D seismic base excitation, modal mass participation, and Newmark vs modal superposition."""
    model = _build_hybrid_3d_structure()
    mesh, params = from_model(model)
    n_free = int(mesh.unknown_id.shape[0])

    # Full modal decomposition captures 100% of free-DOF mass participation and matches direct Newmark!
    modal_all = modal_solve(mesh, params, n_modes=n_free, which_solver="dense")
    part = modal_participation(mesh, params, modal_all)
    cum_ratios = np.asarray(part["cumulative_mass_ratios"])
    # Free-DOF cumulative effective mass is positive and bounded <= 1.0 (some mass sits directly on fixed base nodes)
    assert np.all(cum_ratios[-1] > 0.5)
    assert np.all(cum_ratios[-1] <= 1.0 + 1e-12)

    alpha_m, beta_k = rayleigh_coefficients(modal_all.omegas[0], modal_all.omegas[3], 0.05)

    dt = 0.005
    n_steps = 120
    t = np.arange(n_steps) * dt
    ag = np.stack(
        [
            2.5 * np.sin(8.0 * t) * np.exp(-1.5 * t),
            1.8 * np.sin(11.0 * t) * (1.0 - np.exp(-4.0 * t)),
            0.9 * np.sin(15.0 * t) * np.exp(-2.0 * t),
        ],
        axis=1,
    )

    res_sparse = newmark_solve(
        mesh, params, dt=dt, ground_accel=jnp.asarray(ag), alpha_m=alpha_m, beta_k=beta_k, which_solver="sparse"
    )
    res_dense = newmark_solve(
        mesh, params, dt=dt, ground_accel=jnp.asarray(ag), alpha_m=alpha_m, beta_k=beta_k, which_solver="dense"
    )
    res_modal = modal_transient_solve(
        mesh,
        params,
        dt=dt,
        ground_accel=jnp.asarray(ag),
        n_modes=n_free,
        alpha_m=alpha_m,
        beta_k=beta_k,
        which_solver="dense",
    )

    np.testing.assert_allclose(np.asarray(res_sparse.u), np.asarray(res_dense.u), rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(np.asarray(res_modal.u), np.asarray(res_sparse.u), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res_modal.a_abs), np.asarray(res_sparse.a_abs), rtol=1e-10, atol=1e-11)

    # Fixed base node 0 has zero relative displacement and total acceleration equal to ground_accel
    np.testing.assert_allclose(np.asarray(res_sparse.u[:, 0:3]), 0.0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(res_sparse.a_abs[:, 0:3]), ag, rtol=1e-13, atol=1e-14)
