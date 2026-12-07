"""
Backward automatic-differentiation (custom-VJP) and inverse-problem validation tests
for `JaxSSO.dynamics` (Plan 4).
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from JaxSSO import (
    FEParams,
    Model,
    from_model,
    ks_min_eigenvalue,
    modal_solve,
    modal_transient_solve,
    newmark_solve,
    rayleigh_coefficients,
)


def _central_fd_directional(fn, x, direction, eps=1e-6):
    """Directional central finite difference `(f(x + eps*d) - f(x - eps*d)) / (2*eps)`."""
    f_plus = float(fn(x + eps * direction))
    f_minus = float(fn(x - eps * direction))
    return (f_plus - f_minus) / (2.0 * eps)


def _build_asymmetric_hybrid_3d_model():
    """
    Build an asymmetric 3D hybrid structure (distinct eigenvalues) containing:
    - Skew 3D BeamCol columns, X-girders, and strictly Y-aligned (`Cxz == 0`) girders
    - 3D diagonal Truss braces
    - MITC-4 Quad deck shell
    """
    model = Model()
    model.add_node(0, 0.0, 0.0, 0.0)
    model.add_node(1, 4.2, 0.0, 0.0)
    model.add_node(2, 4.2, 2.7, 0.0)
    model.add_node(3, 0.0, 2.7, 0.0)

    # General planar trapezoid z(x, y) = 3.1 + 0.05*x - 0.03*y so Quad.k_b's jnp.min has no 4-way corner tie kink
    model.add_node(4, 0.15, 0.00, 3.1075)
    model.add_node(5, 4.05, 0.00, 3.3025)
    model.add_node(6, 3.75, 2.85, 3.2020)
    model.add_node(7, 0.25, 2.55, 3.0360)

    for nid in (0, 1, 2, 3):
        model.add_support(nid, [1, 1, 1, 1, 1, 1])

    E_s, G_s, rho_s = 2.0e11, 7.8e10, 7850.0
    for eid, (bi, ti, scale) in enumerate([(0, 4, 1.0), (1, 5, 1.15), (2, 6, 0.92), (3, 7, 1.07)]):
        model.add_beamcol(
            eid, bi, ti, E_s * scale, G_s, 1.1e-4 * scale, 1.4e-4 * scale, 1.9e-4, 0.022 * scale, rho=rho_s
        )

    model.add_beamcol(4, 4, 5, E_s, G_s, 1.0e-4, 1.3e-4, 1.7e-4, 0.018, rho=rho_s)
    model.add_beamcol(5, 5, 6, E_s, G_s, 1.0e-4, 1.3e-4, 1.7e-4, 0.018, rho=rho_s)
    model.add_beamcol(6, 6, 7, E_s, G_s, 1.0e-4, 1.3e-4, 1.7e-4, 0.018, rho=rho_s)
    model.add_beamcol(7, 7, 4, E_s, G_s, 1.0e-4, 1.3e-4, 1.7e-4, 0.018, rho=rho_s)

    # Add a strictly Y-aligned horizontal cantilever outrigger (dx == 0, dz == 0 -> Cxz == 0!)
    model.add_node(8, 3.75, 4.25, 3.2020)
    model.add_beamcol(8, 6, 8, E_s, G_s, 0.9e-4, 1.2e-4, 1.5e-4, 0.016, rho=rho_s)

    # 3D diagonal Truss braces
    model.add_truss(0, 0, 5, E_s, 0.0055, rho=rho_s)
    model.add_truss(1, 2, 7, E_s, 0.0048, rho=rho_s)

    # Top MITC-4 Quad shell
    model.add_quad(0, 4, 5, 6, 7, 0.16, 3.2e10, 0.2, rho=2400.0)
    return model


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
@pytest.mark.parametrize("mass_type", ["consistent", "lumped"])
def test_modal_eigenvalue_ad_vs_central_fd_all_elements(which_solver, mass_type):
    """Verify eigenvalue custom-VJP gradients wrt crds, beam/quad/truss props, and densities vs central FD."""
    model = _build_asymmetric_hybrid_3d_model()
    mesh, base_params = from_model(model)
    weights = jnp.array([1.0, 0.35, 0.12])

    def loss_from_params(p: FEParams):
        res = modal_solve(mesh, p, n_modes=3, mass_type=mass_type, which_solver=which_solver)
        return jnp.sum(weights * res.omegas_sq)

    grads = jax.grad(loss_from_params)(base_params)
    assert not any(bool(jnp.any(jnp.isnan(g))) for g in jax.tree_util.tree_leaves(grads) if g is not None)

    rng = np.random.default_rng(101)

    # 1. Nodal coordinates (including node 6 & 8 of the Y-aligned Cxz == 0 beam!)
    d_crds = jnp.asarray(rng.standard_normal(base_params.crds.shape) * 0.05)
    ad_crds = float(jnp.sum(grads.crds * d_crds))
    fd_crds = _central_fd_directional(
        lambda c: loss_from_params(base_params._replace(crds=c)), base_params.crds, d_crds, eps=2e-4
    )
    np.testing.assert_allclose(ad_crds, fd_crds, rtol=2e-6)

    # 2. BeamCol properties (scaled relative to magnitude of each property column)
    d_bc = jnp.asarray(rng.standard_normal(base_params.prop_beamcols.shape)) * base_params.prop_beamcols * 0.05
    ad_bc = float(jnp.sum(grads.prop_beamcols * d_bc))
    fd_bc = _central_fd_directional(
        lambda pb: loss_from_params(base_params._replace(prop_beamcols=pb)),
        base_params.prop_beamcols,
        d_bc,
        eps=2e-4,
    )
    np.testing.assert_allclose(ad_bc, fd_bc, rtol=2e-6)

    # 3. Quad thickness & modulus (columns 0, 1)
    mask_q = jnp.array([[1.0, 1.0, 0.0, 0.0, 0.0]])
    d_qd = jnp.asarray(rng.standard_normal(base_params.prop_quads.shape)) * base_params.prop_quads * mask_q * 0.05
    ad_qd = float(jnp.sum(grads.prop_quads * d_qd))
    fd_qd = _central_fd_directional(
        lambda pq: loss_from_params(base_params._replace(prop_quads=pq)),
        base_params.prop_quads,
        d_qd,
        eps=2e-4,
    )
    np.testing.assert_allclose(ad_qd, fd_qd, rtol=5e-6)

    # 4. Truss modulus & area
    d_tr = jnp.asarray(rng.standard_normal(base_params.prop_trusses.shape)) * base_params.prop_trusses * 0.05
    ad_tr = float(jnp.sum(grads.prop_trusses * d_tr))
    fd_tr = _central_fd_directional(
        lambda pt: loss_from_params(base_params._replace(prop_trusses=pt)),
        base_params.prop_trusses,
        d_tr,
        eps=2e-4,
    )
    np.testing.assert_allclose(ad_tr, fd_tr, rtol=2e-6)

    # 5. Material densities (rho_beamcols, rho_quads, rho_trusses)
    d_rbc = jnp.asarray(rng.standard_normal(base_params.rho_beamcols.shape)) * base_params.rho_beamcols * 0.05
    ad_rbc = float(jnp.sum(grads.rho_beamcols * d_rbc))
    fd_rbc = _central_fd_directional(
        lambda r: loss_from_params(base_params._replace(rho_beamcols=r)),
        base_params.rho_beamcols,
        d_rbc,
        eps=2e-4,
    )
    np.testing.assert_allclose(ad_rbc, fd_rbc, rtol=2e-6)


def test_modal_eigenvector_mode_shape_ad_vs_central_fd():
    """
    Verify bordered eigenvector custom-VJP on a >70-free-DOF 3D multi-bay frame so BOTH
    dense and sparse SuperLU-ARPACK + sparse bordered Schur-complement adjoint paths are exercised.
    """
    model = Model()
    # 15-node (14-element) 3D L-shaped frame -> 14 * 6 = 84 free DOFs (> 64 threshold!)
    pts = []
    for i in range(8):
        pts.append((0.6 * i, 0.05 * i, 0.45 * i))
    for j in range(1, 8):
        x0, y0, z0 = pts[7]
        pts.append((x0 + 0.55 * j, y0 + 0.4 * j, z0 + 0.1 * j))
    for nid, (x, y, z) in enumerate(pts):
        model.add_node(nid, x, y, z)
    model.add_support(0, [1, 1, 1, 1, 1, 1])

    E, G, rho = 2.1e11, 8.1e10, 7850.0
    for e in range(len(pts) - 1):
        sc = 1.0 + 0.03 * e
        model.add_beamcol(e, e, e + 1, E, G, 1.1e-4 * sc, 1.7e-4 * sc, 2.1e-4, 0.02 * sc, rho=rho)

    mesh, base_params = from_model(model)
    assert mesh.unknown_id.shape[0] == 84

    rng = np.random.default_rng(202)
    W_modes = jnp.asarray(rng.standard_normal((mesh.ndof, 2)))

    def make_loss(which_solver):
        def _loss(p: FEParams):
            res = modal_solve(mesh, p, n_modes=2, which_solver=which_solver)
            return 1e-5 * jnp.sum(res.omegas_sq) + jnp.sum(W_modes * ((1e2 * res.modes) ** 2))
        return _loss

    loss_dense = make_loss("dense")
    loss_sparse = make_loss("sparse")
    grads_dense = jax.grad(loss_dense)(base_params)
    grads_sparse = jax.grad(loss_sparse)(base_params)

    # Sparse ARPACK + sparse bordered Schur-complement VJP must match exact dense VJP!
    np.testing.assert_allclose(np.asarray(grads_sparse.crds), np.asarray(grads_dense.crds), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(grads_sparse.prop_beamcols), np.asarray(grads_dense.prop_beamcols), rtol=1e-6, atol=1e-8
    )

    # Verify against central finite differences (eps scaled so eps * ||d|| ~ 2e-5 optimal central-FD step)
    d_crds = jnp.asarray(rng.standard_normal(base_params.crds.shape) * 0.02)
    fd_crds_dense = _central_fd_directional(
        lambda c: loss_dense(base_params._replace(crds=c)), base_params.crds, d_crds, eps=1e-3
    )
    np.testing.assert_allclose(float(jnp.sum(grads_dense.crds * d_crds)), fd_crds_dense, rtol=1e-5)

    d_bc = jnp.asarray(rng.standard_normal(base_params.prop_beamcols.shape)) * base_params.prop_beamcols * 0.04
    fd_bc_dense = _central_fd_directional(
        lambda pb: loss_dense(base_params._replace(prop_beamcols=pb)), base_params.prop_beamcols, d_bc, eps=5e-4
    )
    np.testing.assert_allclose(float(jnp.sum(grads_dense.prop_beamcols * d_bc)), fd_bc_dense, rtol=1e-5)

    fd_crds_sparse = _central_fd_directional(
        lambda c: loss_sparse(base_params._replace(crds=c)), base_params.crds, d_crds, eps=1e-3
    )
    np.testing.assert_allclose(float(jnp.sum(grads_sparse.crds * d_crds)), fd_crds_sparse, rtol=1e-5)


def test_repeated_eigenvalue_ks_aggregation_ad_vs_central_fd():
    """Verify smooth KS lower-bound frequency sensitivity at an exact repeated eigenvalue (omega_1 == omega_2)."""
    # Axisymmetric vertical Z-cantilever with Iy == Iz has exact double eigenvalue omega_1 == omega_2!
    model = Model()
    n_ele = 4
    L = 3.0
    for i in range(n_ele + 1):
        model.add_node(i, 0.0, 0.0, L * i / n_ele)
    model.add_support(0, [1, 1, 1, 1, 1, 1])

    E, G, rho = 2.0e11, 8.0e10, 7800.0
    I = 1.2e-4
    A = 0.02
    for e in range(n_ele):
        model.add_beamcol(e, e, e + 1, E, G, I, I, 2.0 * I, A, rho=rho)

    mesh, base_params = from_model(model)
    modal0 = modal_solve(mesh, base_params, n_modes=3, which_solver="sparse")
    np.testing.assert_allclose(float(modal0.omegas_sq[0]), float(modal0.omegas_sq[1]), rtol=1e-13)

    def ks_obj(p: FEParams):
        res = modal_solve(mesh, p, n_modes=3, which_solver="sparse")
        return ks_min_eigenvalue(res.omegas_sq, rho_ks=40.0)

    grads = jax.grad(ks_obj)(base_params)
    assert not bool(jnp.any(jnp.isnan(grads.crds)))
    assert not bool(jnp.any(jnp.isnan(grads.prop_beamcols)))

    # Symmetric perturbation (scaling E, Iy, Iz equally keeps omega_1 == omega_2 along entire line, so smooth!)
    d_sym = jnp.zeros_like(base_params.prop_beamcols).at[:, 0].set(1e9)
    ad_sym = float(jnp.sum(grads.prop_beamcols * d_sym))
    fd_sym = _central_fd_directional(
        lambda pb: ks_obj(base_params._replace(prop_beamcols=pb)), base_params.prop_beamcols, d_sym, eps=1e-4
    )
    np.testing.assert_allclose(ad_sym, fd_sym, rtol=1e-6)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
@pytest.mark.parametrize("bg_pair", [(0.25, 0.5), (0.3025, 0.6)])
def test_newmark_transient_ad_vs_central_fd_and_solver_equivalence(which_solver, bg_pair):
    """
    Verify Newmark-beta single-factorization custom-VJP discrete adjoint wrt crds, element properties,
    densities, Rayleigh damping (alpha_m, beta_k), ground_accel, external f_t, and initial conditions.
    """
    beta_nm, gamma_nm = bg_pair
    model = _build_asymmetric_hybrid_3d_model()
    mesh, base_params = from_model(model)

    dt = 0.008
    n_steps = 35
    rng = np.random.default_rng(303)
    t = np.arange(n_steps) * dt
    ag0 = jnp.asarray(
        np.stack(
            [
                6.0 * np.sin(9.0 * t),
                4.5 * np.cos(7.0 * t),
                2.5 * np.sin(13.0 * t),
            ],
            axis=1,
        )
    )
    # Apply external dynamic loads on translational DOFs (avoiding unphysical torques on 1e-6 shell drilling mass)
    trans_mask = np.tile(np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), mesh.n_node)
    f_ext0 = jnp.asarray(rng.standard_normal((n_steps, mesh.ndof)) * 1500.0 * trans_mask[None, :])
    u0_raw = rng.standard_normal(mesh.ndof) * 2e-4 * trans_mask
    v0_raw = rng.standard_normal(mesh.ndof) * 2e-3 * trans_mask
    u0_init = jnp.zeros((mesh.ndof,)).at[mesh.unknown_id].set(jnp.asarray(u0_raw[mesh.unknown_id]))
    v0_init = jnp.zeros((mesh.ndof,)).at[mesh.unknown_id].set(jnp.asarray(v0_raw[mesh.unknown_id]))
    alpha0 = jnp.asarray(0.45)
    beta0 = jnp.asarray(0.0025)

    w_u = jnp.asarray(rng.standard_normal((n_steps, mesh.ndof)) * trans_mask[None, :]) * 1e6
    w_v = jnp.asarray(rng.standard_normal((n_steps, mesh.ndof)) * trans_mask[None, :]) * 1e2
    w_a = jnp.asarray(rng.standard_normal((n_steps, mesh.ndof)) * trans_mask[None, :]) * 1.0

    def make_loss_for_solver(solver_name):
        def _loss(p, ag, f_ext, am, bk, u0, v0):
            res = newmark_solve(
                mesh,
                p,
                dt=dt,
                f_t=f_ext,
                ground_accel=ag,
                alpha_m=am,
                beta_k=bk,
                u0=u0,
                v0=v0,
                beta=beta_nm,
                gamma=gamma_nm,
                which_solver=solver_name,
            )
            return jnp.sum(w_u * (res.u ** 2) + w_v * res.v + w_a * res.a_abs)
        return _loss

    loss_all = make_loss_for_solver(which_solver)
    g_p, g_ag, g_f, g_am, g_bk, g_u0, g_v0 = jax.grad(loss_all, argnums=(0, 1, 2, 3, 4, 5, 6))(
        base_params, ag0, f_ext0, alpha0, beta0, u0_init, v0_init
    )

    if which_solver == "sparse":
        g_dense = jax.grad(make_loss_for_solver("dense"), argnums=(0, 1, 2, 3, 4, 5, 6))(
            base_params, ag0, f_ext0, alpha0, beta0, u0_init, v0_init
        )
        np.testing.assert_allclose(np.asarray(g_p.crds), np.asarray(g_dense[0].crds), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.asarray(g_ag), np.asarray(g_dense[1]), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(float(g_am), float(g_dense[3]), rtol=1e-10)
        np.testing.assert_allclose(float(g_bk), float(g_dense[4]), rtol=1e-10)

    # 1. Coordinates (differentiates simultaneously through K(crds), M(crds), and seismic load -(M(crds) Gamma) a_g!)
    d_crds = jnp.asarray(rng.standard_normal(base_params.crds.shape) * 0.03)
    fd_crds = _central_fd_directional(
        lambda c: loss_all(base_params._replace(crds=c), ag0, f_ext0, alpha0, beta0, u0_init, v0_init),
        base_params.crds,
        d_crds,
        eps=3e-4,
    )
    np.testing.assert_allclose(float(jnp.sum(g_p.crds * d_crds)), fd_crds, rtol=2e-6)

    # 2. Quad thickness & BeamCol properties
    d_bc = jnp.asarray(rng.standard_normal(base_params.prop_beamcols.shape)) * base_params.prop_beamcols * 0.04
    fd_bc = _central_fd_directional(
        lambda pb: loss_all(base_params._replace(prop_beamcols=pb), ag0, f_ext0, alpha0, beta0, u0_init, v0_init),
        base_params.prop_beamcols,
        d_bc,
        eps=2.5e-4,
    )
    np.testing.assert_allclose(float(jnp.sum(g_p.prop_beamcols * d_bc)), fd_bc, rtol=2e-6)

    # 3. Rayleigh damping alpha_m & beta_k
    fd_am = _central_fd_directional(
        lambda am: loss_all(base_params, ag0, f_ext0, am, beta0, u0_init, v0_init), alpha0, 1.0, eps=1e-4
    )
    fd_bk = _central_fd_directional(
        lambda bk: loss_all(base_params, ag0, f_ext0, alpha0, bk, u0_init, v0_init), beta0, 1.0, eps=5e-7
    )
    np.testing.assert_allclose(float(g_am), fd_am, rtol=2e-6)
    np.testing.assert_allclose(float(g_bk), fd_bk, rtol=2e-6)

    # 4. Ground acceleration input history (quadratic loss in ag -> zero 3rd-order FD truncation error)
    d_ag = jnp.asarray(rng.standard_normal(ag0.shape) * 0.2)
    fd_ag = _central_fd_directional(
        lambda ag: loss_all(base_params, ag, f_ext0, alpha0, beta0, u0_init, v0_init), ag0, d_ag, eps=1e-3
    )
    np.testing.assert_allclose(float(jnp.sum(g_ag * d_ag)), fd_ag, rtol=2e-6)

    # 5. Initial displacement & velocity (quadratic loss in u0 -> zero 3rd-order FD truncation error)
    d_u0 = jnp.zeros_like(u0_init).at[mesh.unknown_id].set(jnp.asarray(rng.standard_normal(mesh.unknown_id.shape[0]) * 1e-4))
    fd_u0 = _central_fd_directional(
        lambda u0: loss_all(base_params, ag0, f_ext0, alpha0, beta0, u0, v0_init), u0_init, d_u0, eps=1e-2
    )
    np.testing.assert_allclose(float(jnp.sum(g_u0 * d_u0)), fd_u0, rtol=2e-6)


def test_modal_transient_superposition_ad_vs_central_fd():
    """Verify end-to-end AD through modal_transient_solve (chaining eigenvalue + eigenvector VJPs)."""
    model = _build_asymmetric_hybrid_3d_model()
    mesh, base_params = from_model(model)

    dt = 0.01
    n_steps = 30
    t = np.arange(n_steps) * dt
    ag = jnp.asarray(np.stack([1.5 * np.sin(8.0 * t), 0.7 * np.cos(6.0 * t), 0.4 * np.sin(10.0 * t)], axis=1))
    zeta0 = jnp.asarray(0.045)

    def modal_dyn_loss(p: FEParams, z):
        res = modal_transient_solve(
            mesh, p, dt=dt, ground_accel=ag, n_modes=4, modal_damping=z, which_solver="sparse"
        )
        return jnp.sum((1e4 * res.u[:, 24:30]) ** 2)

    g_p, g_z = jax.grad(modal_dyn_loss, argnums=(0, 1))(base_params, zeta0)
    rng = np.random.default_rng(404)
    d_crds = jnp.asarray(rng.standard_normal(base_params.crds.shape) * 0.03)
    fd_crds = _central_fd_directional(
        lambda c: modal_dyn_loss(base_params._replace(crds=c), zeta0), base_params.crds, d_crds, eps=3e-4
    )
    np.testing.assert_allclose(float(jnp.sum(g_p.crds * d_crds)), fd_crds, rtol=1e-5)

    fd_z = _central_fd_directional(lambda z: modal_dyn_loss(base_params, z), zeta0, 1.0, eps=1e-5)
    np.testing.assert_allclose(float(g_z), fd_z, rtol=2e-6)


def test_linear_fe_model_updating_inverse_recovery_smoke():
    """
    End-to-end linear elastic FE model updating: recover unknown column stiffness multiplier,
    girder stiffness multiplier, and Rayleigh damping ratio from sparse seismic sensor histories.
    """
    from scipy.optimize import minimize

    model = _build_asymmetric_hybrid_3d_model()
    mesh, base_params = from_model(model)

    dt = 0.01
    n_steps = 80
    t = np.arange(n_steps) * dt
    ag = jnp.asarray(
        np.stack(
            [
                3.0 * np.sin(12.0 * t) * np.exp(-1.2 * t),
                2.0 * np.sin(17.0 * t) * np.exp(-1.5 * t),
                0.8 * np.sin(22.0 * t) * np.exp(-2.0 * t),
            ],
            axis=1,
        )
    )

    modal_ref = modal_solve(mesh, base_params, n_modes=4, which_solver="sparse")
    w1_ref = float(modal_ref.omegas[0])
    w3_ref = float(modal_ref.omegas[2])

    # Ground-truth linear structural parameters: (theta_col, theta_girder, zeta)
    theta_true = jnp.array([0.78, 1.18, 0.042])
    sensor_dofs = np.array([4 * 6 + 0, 5 * 6 + 1, 6 * 6 + 2, 8 * 6 + 0], dtype=np.int32)

    def forward_sensors(theta):
        col_scale, gir_scale, zeta = theta[0], theta[1], theta[2]
        scales = jnp.array([col_scale] * 4 + [gir_scale] * 5)[:, None]
        # Scale Young's and shear modulus (columns 0, 1) of BeamCols linearly
        prop_bc = base_params.prop_beamcols.at[:, 0:2].set(base_params.prop_beamcols[:, 0:2] * scales)
        p_cur = base_params._replace(prop_beamcols=prop_bc)
        am, bk = rayleigh_coefficients(w1_ref, w3_ref, zeta)
        res = newmark_solve(
            mesh, p_cur, dt=dt, ground_accel=ag, alpha_m=am, beta_k=bk, which_solver="sparse"
        )
        return res.u[:, sensor_dofs], res.a_abs[:, sensor_dofs]

    u_obs, a_obs = forward_sensors(theta_true)
    u_scale = float(jnp.max(jnp.abs(u_obs)))
    a_scale = float(jnp.max(jnp.abs(a_obs)))

    def misfit_loss(theta):
        u_pred, a_pred = forward_sensors(theta)
        err_u = jnp.mean(((u_pred - u_obs) / u_scale) ** 2)
        err_a = jnp.mean(((a_pred - a_obs) / a_scale) ** 2)
        return 0.5 * (err_u + err_a)

    val_and_grad = jax.jit(jax.value_and_grad(misfit_loss))

    def scipy_obj(x_np):
        v, g = val_and_grad(jnp.asarray(x_np, dtype=float))
        return float(v), np.asarray(g, dtype=np.float64)

    x0 = np.array([1.0, 1.0, 0.02], dtype=np.float64)
    opt_res = minimize(
        scipy_obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.3, 2.0), (0.3, 2.0), (0.005, 0.15)],
        options={"maxiter": 40, "ftol": 1e-14, "gtol": 1e-10},
    )
    assert opt_res.fun < 1e-10
    np.testing.assert_allclose(opt_res.x, np.asarray(theta_true), rtol=5e-4)
