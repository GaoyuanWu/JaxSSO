import FD_problem
import fea_problem
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from JaxSSO import (
    ElementParameter,
    FEParams,
    Model,
    NodeParameter,
    Optimization,
    SSO_model,
    apply_filter,
    build_helmholtz_operator,
    build_kernel_filter,
    fe_solve,
    from_model,
    heaviside_projection,
    helmholtz_filter,
    ramp,
    simp,
    strain_energy,
)

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_model_ad(which_solver):
    """Verify SSO_model parabolic arch shape sensitivity against central finite differences."""
    model = fea_problem.fea_problem_model()
    sso_model = SSO_model(model)
    n_node = len(model.nodes)
    design_nodes = np.array([i for i in range(n_node) if i != 0 and i != n_node - 1])
    for node in design_nodes:
        sso_model.add_nodeparameter(NodeParameter(int(node), 2))

    sso_model.initialize_parameters_values()
    sso_model.set_objective(objective="strain energy")

    param_idx = len(design_nodes) // 2
    target_node = int(design_nodes[param_idx])

    _, grad_vec = sso_model.value_grad_params(
        which_solver=which_solver, enforce_scipy_sparse=True
    )
    sso_grad = float(grad_vec[param_idx])

    dz = 1e-5
    c_plus = float(FD_problem.FD_problem_model_strain_energy(target_node, which_solver, dz))
    c_minus = float(FD_problem.FD_problem_model_strain_energy(target_node, which_solver, -dz))
    fd_grad = (c_plus - c_minus) / (2.0 * dz)

    assert np.isclose(sso_grad, fd_grad, rtol=1e-5), (
        f"Arch AD mismatch ({which_solver}): AD={sso_grad}, central FD={fd_grad}"
    )


def _build_3d_space_frame():
    """3D frame containing Z-vertical columns, X-beams, AND Y-aligned (Cxz == 0) beams."""
    m = Model()
    # Base supports at z=0, frame top at z=3
    m.add_node(0, 0.0, 0.0, 0.0)
    m.add_node(1, 0.0, 0.0, 3.0)  # Z-vertical column 0 -> 1
    m.add_node(2, 0.0, 2.5, 3.0)  # Y-aligned beam (Cxz == 0) 1 -> 2
    m.add_node(3, 2.0, 2.5, 3.0)  # X-aligned beam 2 -> 3
    m.add_node(4, 2.0, 2.5, 0.0)  # Z-vertical column 3 -> 4

    m.add_support(0, [1, 1, 1, 1, 1, 1])
    m.add_support(4, [1, 1, 1, 1, 1, 1])
    m.add_nodal_load(2, [400.0, -250.0, -900.0, 50.0, -30.0, 20.0])
    m.add_nodal_load(3, [-200.0, 300.0, -600.0, 0.0, 40.0, 0.0])

    E, G = 2.0e8, 7.7e7
    Iy, Iz, J, A = 5.0e-4, 8.0e-4, 1.1e-3, 1.2e-2
    m.add_beamcol(0, 0, 1, E, G, Iy, Iz, J, A)
    m.add_beamcol(1, 1, 2, E, G, Iy, Iz, J, A)  # Cxz == 0!
    m.add_beamcol(2, 2, 3, E, G, Iy, Iz, J, A)
    m.add_beamcol(3, 3, 4, E, G, Iy, Iz, J, A)
    return m


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_beamcol_3d_frame_ad_including_y_aligned(which_solver):
    """Verify NaN-free AD for 3D BeamCol frame (including Cxz == 0 member) wrt coords and all 6 section props."""
    model = _build_3d_space_frame()
    sso = SSO_model(model)

    # Nodal X, Y, Z parameters on free nodes 1, 2, 3
    for nid in (1, 2, 3):
        for axis in (0, 1, 2):
            sso.add_nodeparameter(NodeParameter(nid, axis))

    # All 6 BeamCol properties [E, G, Iy, Iz, J, A] on the Y-aligned member (ele 1) and column (ele 0)
    for etag in (0, 1):
        for prop_idx in range(6):
            sso.add_eleparameter(ElementParameter(etag, ele_type=0, prop_type=prop_idx))

    sso.initialize_parameters_values()
    sso.set_objective("strain energy")

    val, ad_grad = sso.value_grad_params(which_solver=which_solver, enforce_scipy_sparse=True)
    ad_grad_np = np.asarray(ad_grad)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(ad_grad_np))

    base_p = np.asarray(sso.parameter_values, dtype=float)
    for idx in range(len(base_p)):
        step = 1e-5 * abs(base_p[idx]) if abs(base_p[idx]) > 0.0 else 1e-5
        p_plus = base_p.copy()
        p_minus = base_p.copy()
        p_plus[idx] += step
        p_minus[idx] -= step
        c_plus = float(sso.helper_params_to_objective(jnp.asarray(p_plus), which_solver, True))
        c_minus = float(sso.helper_params_to_objective(jnp.asarray(p_minus), which_solver, True))
        fd = (c_plus - c_minus) / (2.0 * step)
        assert np.isclose(ad_grad_np[idx], fd, rtol=1e-5, atol=1e-8), (
            f"Param {idx} mismatch: AD={ad_grad_np[idx]}, FD={fd}"
        )


def _build_curved_quad_vault():
    """2x2 curved MITC4 quad shell vault supported at its 4 corners."""
    m = Model()
    coords = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.35),
        (2.0, 0.0, 0.0),
        (0.0, 1.0, 0.35),
        (1.0, 1.0, 0.75),
        (2.0, 1.0, 0.35),
        (0.0, 2.0, 0.0),
        (1.0, 2.0, 0.35),
        (2.0, 2.0, 0.0),
    ]
    for tag, (x, y, z) in enumerate(coords):
        m.add_node(tag, x, y, z)
    for corner in (0, 2, 6, 8):
        m.add_support(corner, [1, 1, 1, 0, 0, 0])

    m.add_nodal_load(4, [50.0, -30.0, -1000.0, 0.0, 0.0, 0.0])
    m.add_nodal_load(1, [0.0, 0.0, -300.0, 0.0, 0.0, 0.0])

    nid = lambda ix, iy: iy * 3 + ix
    ele = 0
    for iy in range(2):
        for ix in range(2):
            m.add_quad(
                ele,
                nid(ix, iy),
                nid(ix + 1, iy),
                nid(ix + 1, iy + 1),
                nid(ix, iy + 1),
                t=0.08,
                E=3.0e7,
                nu=0.25,
            )
            ele += 1
    return m


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
@pytest.mark.parametrize("objective_kind", ["strain energy", "user"])
def test_quad_shell_shape_size_and_custom_objective_ad(which_solver, objective_kind):
    """Verify Quad shell AD wrt nodal coords, thickness t, and Young's modulus E for strain energy & custom objectives."""
    model = _build_curved_quad_vault()
    sso = SSO_model(model)

    # Shape parameters: Z of center node 4 and X, Y, Z of edge node 1
    sso.add_nodeparameter(NodeParameter(4, 2))
    sso.add_nodeparameter(NodeParameter(1, 0))
    sso.add_nodeparameter(NodeParameter(1, 1))
    sso.add_nodeparameter(NodeParameter(1, 2))

    # Quad element parameters: thickness (prop 0) and Young's modulus (prop 1)
    for qtag in range(4):
        sso.add_eleparameter(ElementParameter(qtag, ele_type=1, prop_type=0))
    for qtag in range(4):
        sso.add_eleparameter(ElementParameter(qtag, ele_type=1, prop_type=1))

    sso.initialize_parameters_values()
    assert sso.n_bc_params == 0
    assert sso.n_quad_params == 8

    if objective_kind == "strain energy":
        sso.set_objective("strain energy")
    else:
        def tip_disp_sq(sso_obj, u, scale):
            uz = u[2::6]
            return scale * jnp.sum(uz**2)

        sso.set_objective("user", func=tip_disp_sq, func_args=(1.0e4,))

    _, ad_grad = sso.value_grad_params(which_solver=which_solver, enforce_scipy_sparse=True)
    ad_grad_np = np.asarray(ad_grad)
    assert np.all(np.isfinite(ad_grad_np))

    base_p = np.asarray(sso.parameter_values, dtype=float)
    for idx in range(len(base_p)):
        step = 1e-5 * abs(base_p[idx]) if abs(base_p[idx]) > 0.0 else 1e-5
        p_plus = base_p.copy()
        p_minus = base_p.copy()
        p_plus[idx] += step
        p_minus[idx] -= step
        f_plus = float(sso.helper_params_to_objective(jnp.asarray(p_plus), which_solver, True))
        f_minus = float(sso.helper_params_to_objective(jnp.asarray(p_minus), which_solver, True))
        fd = (f_plus - f_minus) / (2.0 * step)
        assert np.isclose(ad_grad_np[idx], fd, rtol=1e-5, atol=1e-8), (
            f"Quad {objective_kind} param {idx} mismatch: AD={ad_grad_np[idx]}, FD={fd}"
        )

    # Also test synchronizing updated parameters back to Model
    updated = base_p.copy()
    updated[0] += 0.1
    updated[4] += 0.01
    sso.update_parameter(updated)
    sso.update_model_parameter()
    assert np.isclose(float(model.crds[4, 2]), updated[0])
    assert np.isclose(float(model.prop_quads[0, 0]), updated[4])


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_functional_pytree_grad_and_vmapped_grad(which_solver):
    """Verify full PyTree gradients (crds, prop_beamcols, prop_quads, nodal_loads) under jit and vmap."""
    # Hybrid model with both Quad shells and edge BeamCols
    m = _build_curved_quad_vault()
    E_b, G_b = 2.0e8, 7.7e7
    m.add_beamcol(0, 0, 1, E_b, G_b, 1e-4, 2e-4, 3e-4, 5e-3)
    m.add_beamcol(1, 1, 2, E_b, G_b, 1e-4, 2e-4, 3e-4, 5e-3)

    mesh, params = from_model(m)

    loss_and_grad = jax.jit(
        jax.value_and_grad(lambda p: strain_energy(mesh, p, which_solver=which_solver))
    )
    val, grads = loss_and_grad(params)
    assert np.isfinite(float(val))

    # Directional derivative check across all 4 PyTree leaves simultaneously
    rng = np.random.default_rng(0)
    d_crds = jnp.asarray(rng.standard_normal(params.crds.shape) * 1e-2)
    d_bc = jnp.asarray(rng.standard_normal(params.prop_beamcols.shape)) * params.prop_beamcols * 1e-2
    d_qd = jnp.asarray(rng.standard_normal(params.prop_quads.shape)) * params.prop_quads * 1e-2
    d_f = jnp.asarray(rng.standard_normal(params.nodal_loads.shape) * 10.0)

    ad_dir = float(
        jnp.sum(grads.crds * d_crds)
        + jnp.sum(grads.prop_beamcols * d_bc)
        + jnp.sum(grads.prop_quads * d_qd)
        + jnp.sum(grads.nodal_loads * d_f)
    )

    eps = 1e-5
    p_plus = FEParams(
        crds=params.crds + eps * d_crds,
        prop_beamcols=params.prop_beamcols + eps * d_bc,
        prop_quads=params.prop_quads + eps * d_qd,
        nodal_loads=params.nodal_loads + eps * d_f,
    )
    p_minus = FEParams(
        crds=params.crds - eps * d_crds,
        prop_beamcols=params.prop_beamcols - eps * d_bc,
        prop_quads=params.prop_quads - eps * d_qd,
        nodal_loads=params.nodal_loads - eps * d_f,
    )
    fd_dir = float(
        strain_energy(mesh, p_plus, which_solver=which_solver)
        - strain_energy(mesh, p_minus, which_solver=which_solver)
    ) / (2.0 * eps)
    assert np.isclose(ad_dir, fd_dir, rtol=1e-6)

    # Vmapped value_and_grad over a batch of 3 load scalings
    scales = jnp.array([0.5, 1.0, 2.0])
    batch_p = FEParams(
        crds=jnp.stack([params.crds for _ in scales]),
        prop_beamcols=jnp.stack([params.prop_beamcols for _ in scales]),
        prop_quads=jnp.stack([params.prop_quads for _ in scales]),
        nodal_loads=jnp.stack([params.nodal_loads * s for s in scales]),
    )
    b_vals, b_grads = jax.jit(jax.vmap(loss_and_grad))(batch_p)
    # Strain energy and dC/dcrds scale quadratically with load scale s
    assert np.allclose(np.asarray(b_vals), float(val) * np.asarray(scales**2), rtol=1e-11)
    assert np.allclose(np.asarray(b_grads.crds[2]), np.asarray(grads.crds) * 4.0, rtol=1e-10)


def test_optimization_gd_and_slsqp():
    """Verify Optimization module for unconstrained GD and constrained SLSQP/MMA."""
    # 1. Unconstrained GD minimizing nodal compliance on a 3-node arch
    m = Model()
    m.add_node(0, 0.0, 0.0, 0.0)
    m.add_node(1, 1.0, 0.0, 0.3)
    m.add_node(2, 2.0, 0.0, 0.0)
    m.add_support(0, [1, 1, 1, 1, 0, 1])
    m.add_support(2, [1, 1, 1, 1, 0, 1])
    m.add_nodal_load(1, [0.0, 0.0, -1000.0, 0.0, 0.0, 0.0])
    E, G = 2.0e8, 7.7e7
    m.add_beamcol(0, 0, 1, E, G, 1e-4, 1e-4, 2e-4, 5e-3)
    m.add_beamcol(1, 1, 2, E, G, 1e-4, 1e-4, 2e-4, 5e-3)

    sso = SSO_model(m)
    sso.add_nodeparameter(NodeParameter(1, 2))
    sso.initialize_parameters_values()
    sso.set_objective("strain energy")

    def obj_fn(x):
        sso.update_parameter(x)
        c, g = sso.value_grad_params(which_solver="dense")
        return float(c), np.asarray(g, dtype=float)

    c_init, _ = obj_fn(np.array([0.3]))
    opt_gd = Optimization(1, method="GD")
    opt_gd.set_objective(obj_fn)
    opt_gd.set_maxiter(15)
    opt_gd.set_step_size(0.05)
    opt_gd.set_GD_normalized(True)
    opt_gd.set_ftol_rel(1e-8)
    x_gd = opt_gd.optimize(np.array([0.3]), log=False)
    c_gd, _ = obj_fn(x_gd)
    assert c_gd < c_init

    # 2. Constrained SLSQP with bounds, scalar equality, and vector inequality constraints
    # Minimize (x0 - 2)^2 + (x1 - 2)^2 subject to x0 + x1 = 2 and [x0 - 1.5 <= 0, -x1 + 0.2 <= 0]
    opt_sqp = Optimization(2, method="SLSQP")
    opt_sqp.set_objective(
        lambda x: (float((x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2), np.array([2 * (x[0] - 2.0), 2 * (x[1] - 2.0)]))
    )
    opt_sqp.set_bounds(np.array([0.0, 0.0]), np.array([3.0, 3.0]))
    opt_sqp.set_equality_constraints(
        fc=lambda x: x[0] + x[1] - 2.0,
        grad_fc=lambda x: np.array([1.0, 1.0]),
        d_fc=1,
        tol=1e-8,
    )
    opt_sqp.set_inequality_constraints(
        fc=lambda x: np.array([x[0] - 1.2, 0.2 - x[1]]),
        grad_fc=lambda x: np.array([[1.0, 0.0], [0.0, -1.0]]),
        d_fc=2,
        tol=1e-8,
    )
    opt_sqp.set_maxiter(50)
    opt_sqp.set_ftol_rel(1e-9)
    opt_sqp.set_ftol_abs(1e-12)
    x_sqp = opt_sqp.optimize(np.array([0.5, 1.5]), log=False)
    assert np.allclose(x_sqp, np.array([1.0, 1.0]), atol=1e-5)


def _build_3d_space_truss():
    """2-free-node 3D space truss including a Y-aligned top chord bar."""
    m = Model()
    # 4 pinned base supports at z=0
    m.add_node(0, -1.5, 0.0, 0.0)
    m.add_node(1, 1.5, 0.0, 0.0)
    m.add_node(2, -1.5, 2.0, 0.0)
    m.add_node(3, 1.5, 2.0, 0.0)
    # 2 free crown nodes connected by a Y-aligned truss bar (4 -> 5)
    m.add_node(4, 0.0, 0.0, 2.2)
    m.add_node(5, 0.0, 2.0, 2.2)

    for s in (0, 1, 2, 3):
        m.add_support(s, [1, 1, 1, 0, 0, 0])

    m.add_nodal_load(4, [350.0, -200.0, -1500.0, 0.0, 0.0, 0.0])
    m.add_nodal_load(5, [-250.0, 400.0, -1100.0, 0.0, 0.0, 0.0])

    E, A = 2.0e8, 4.0e-3
    bars = [(0, 4), (1, 4), (2, 4), (2, 5), (3, 5), (1, 5), (4, 5)]
    for etag, (ni, nj) in enumerate(bars):
        m.add_truss(etag, ni, nj, E, A)
    return m


@pytest.mark.parametrize("which_solver", ["dense", "sparse", "cg"])
def test_3d_truss_shape_and_area_ad(which_solver):
    """Verify 3D Truss AD wrt nodal (X, Y, Z) and bar (E, A) across dense, sparse, and CG solvers."""
    m = _build_3d_space_truss()
    sso = SSO_model(m)

    for nid in (4, 5):
        for axis in (0, 1, 2):
            sso.add_nodeparameter(NodeParameter(nid, axis))

    # Optimize E (prop 0) on bar 0 and A (prop 1) on bars 0, 3, and 6 (Y-aligned chord)
    sso.add_eleparameter(ElementParameter(0, ele_type=2, prop_type=0))
    for etag in (0, 3, 6):
        sso.add_eleparameter(ElementParameter(etag, ele_type=2, prop_type=1))

    sso.initialize_parameters_values()
    assert sso.n_truss_params == 4

    for obj_kind in ("strain energy", "user"):
        if obj_kind == "strain energy":
            sso.set_objective("strain energy")
        else:
            sso.set_objective("user", func=lambda _s, u: 1.0e4 * jnp.sum(u[:36] ** 2))

        val, ad_grad = sso.value_grad_params(which_solver=which_solver)
        ad_np = np.asarray(ad_grad)
        assert np.isfinite(float(val))
        assert np.all(np.isfinite(ad_np))

        base_p = np.asarray(sso.parameter_values, dtype=float)
        for idx in range(len(base_p)):
            step = 1e-5 * abs(base_p[idx]) if abs(base_p[idx]) > 0.0 else 1e-5
            p_plus = base_p.copy()
            p_minus = base_p.copy()
            p_plus[idx] += step
            p_minus[idx] -= step
            f_plus = float(sso.helper_params_to_objective(jnp.asarray(p_plus), which_solver))
            f_minus = float(sso.helper_params_to_objective(jnp.asarray(p_minus), which_solver))
            fd = (f_plus - f_minus) / (2.0 * step)
            assert np.isclose(ad_np[idx], fd, rtol=1e-5, atol=1e-8), (
                f"Truss {obj_kind} ({which_solver}) param {idx}: AD={ad_np[idx]}, FD={fd}"
            )

    # Check synchronizing truss parameters back to Model
    new_p = np.asarray(sso.parameter_values, dtype=float).copy()
    new_p[-1] += 1.0e-3
    sso.update_parameter(new_p)
    sso.update_model_parameter()
    assert np.isclose(float(m.trusses[6].A), new_p[-1])


@pytest.mark.parametrize("which_solver", ["dense", "sparse", "cg"])
def test_geometry_dependent_self_weight_and_quad_pressure_ad(which_solver):
    """
    Verify exact sensitivities when BOTH stiffness K(theta) AND external loads f(theta) depend on
    nodal shape (changing member lengths, shell areas, and surface normals) and element sizes (A, t).
    """
    m = _build_curved_quad_vault()
    # Clear fixed point loads so 100% of loading comes from geometry/size-dependent gravity & normal pressure
    m.f.clear()
    m.set_gravity([0.0, 0.0, -9.81])

    for qtag, qd in m.quads.items():
        qd.rho = 2400.0
        m.add_quad_pressure(qtag, -600.0)

    # Add edge BeamCol ribs with self-weight and diagonal Truss tie rods with self-weight
    E_b, G_b = 2.0e8, 7.7e7
    m.add_beamcol(0, 0, 1, E_b, G_b, 1.5e-4, 2.5e-4, 3.5e-4, 8.0e-3, rho=7850.0)
    m.add_beamcol(1, 1, 2, E_b, G_b, 1.5e-4, 2.5e-4, 3.5e-4, 8.0e-3, rho=7850.0)
    m.add_truss(0, 0, 4, 2.0e8, 3.0e-3, rho=7850.0)
    m.add_truss(1, 8, 4, 2.0e8, 3.0e-3, rho=7850.0)

    sso = SSO_model(m)
    # Shape variables altering Quad area + surface normal AND BeamCol/Truss lengths
    sso.add_nodeparameter(NodeParameter(4, 0))
    sso.add_nodeparameter(NodeParameter(4, 2))
    sso.add_nodeparameter(NodeParameter(1, 2))
    # Sizing variables altering BOTH stiffness AND self-weight: BeamCol A (prop 5), Quad t (prop 0), Truss A (prop 1)
    sso.add_eleparameter(ElementParameter(0, ele_type=0, prop_type=5))
    sso.add_eleparameter(ElementParameter(0, ele_type=1, prop_type=0))
    sso.add_eleparameter(ElementParameter(0, ele_type=2, prop_type=1))
    sso.initialize_parameters_values()
    sso.set_objective("strain energy")

    val, ad_grad = sso.value_grad_params(which_solver=which_solver)
    ad_np = np.asarray(ad_grad)
    assert float(val) > 0.0
    assert np.all(np.isfinite(ad_np))

    base_p = np.asarray(sso.parameter_values, dtype=float)
    for idx in range(len(base_p)):
        step = 1e-5 * abs(base_p[idx]) if abs(base_p[idx]) > 0.0 else 1e-5
        p_plus = base_p.copy()
        p_minus = base_p.copy()
        p_plus[idx] += step
        p_minus[idx] -= step
        f_plus = float(sso.helper_params_to_objective(jnp.asarray(p_plus), which_solver))
        f_minus = float(sso.helper_params_to_objective(jnp.asarray(p_minus), which_solver))
        fd = (f_plus - f_minus) / (2.0 * step)
        assert np.isclose(ad_np[idx], fd, rtol=1e-5, atol=1e-8), (
            f"Gravity/pressure ({which_solver}) param {idx}: AD={ad_np[idx]}, FD={fd}"
        )

    # Also verify PyTree sensitivities wrt densities, quad_pressures, and gravity_vec
    mesh, params = from_model(m)
    _, tree_grads = jax.jit(
        jax.value_and_grad(lambda p: strain_energy(mesh, p, which_solver=which_solver))
    )(params)

    rng = np.random.default_rng(7)
    d_press = jnp.asarray(rng.standard_normal(params.quad_pressures.shape) * 10.0)
    d_rho_q = jnp.asarray(rng.standard_normal(params.rho_quads.shape) * 20.0)
    d_rho_b = jnp.asarray(rng.standard_normal(params.rho_beamcols.shape) * 50.0)
    d_rho_t = jnp.asarray(rng.standard_normal(params.rho_trusses.shape) * 50.0)
    d_grav = jnp.asarray(rng.standard_normal(params.gravity_vec.shape) * 0.2)

    ad_dir = float(
        jnp.sum(tree_grads.quad_pressures * d_press)
        + jnp.sum(tree_grads.rho_quads * d_rho_q)
        + jnp.sum(tree_grads.rho_beamcols * d_rho_b)
        + jnp.sum(tree_grads.rho_trusses * d_rho_t)
        + jnp.sum(tree_grads.gravity_vec * d_grav)
    )
    eps = 1e-5
    p_hi = params._replace(
        quad_pressures=params.quad_pressures + eps * d_press,
        rho_quads=params.rho_quads + eps * d_rho_q,
        rho_beamcols=params.rho_beamcols + eps * d_rho_b,
        rho_trusses=params.rho_trusses + eps * d_rho_t,
        gravity_vec=params.gravity_vec + eps * d_grav,
    )
    p_lo = params._replace(
        quad_pressures=params.quad_pressures - eps * d_press,
        rho_quads=params.rho_quads - eps * d_rho_q,
        rho_beamcols=params.rho_beamcols - eps * d_rho_b,
        rho_trusses=params.rho_trusses - eps * d_rho_t,
        gravity_vec=params.gravity_vec - eps * d_grav,
    )
    fd_dir = float(
        strain_energy(mesh, p_hi, which_solver=which_solver)
        - strain_energy(mesh, p_lo, which_solver=which_solver)
    ) / (2.0 * eps)
    assert np.isclose(ad_dir, fd_dir, rtol=1e-6)


@pytest.mark.parametrize("which_solver", ["dense", "sparse", "cg"])
def test_prescribed_support_displacement_ad(which_solver):
    """Verify reverse-mode AD wrt non-zero prescribed support displacements u_known and nodal crds."""
    m = _build_3d_space_frame()
    # Add non-zero differential support settlement & rotation at support node 4
    m.add_support(4, [1, 1, 1, 1, 1, 1], values=[0.01, -0.015, -0.03, 0.005, -0.004, 0.002])
    mesh, params = from_model(m)

    def combined_loss(p: FEParams):
        u = fe_solve(mesh, p, which_solver=which_solver)
        se = strain_energy(mesh, p, which_solver=which_solver)
        return se + 1.0e5 * jnp.sum(u[mesh.unknown_id] ** 2)

    val, grads = jax.jit(jax.value_and_grad(combined_loss))(params)
    assert np.isfinite(float(val))
    g_uk = np.asarray(grads.u_known)
    assert np.all(np.isfinite(g_uk))

    base_uk = np.asarray(params.u_known, dtype=float)
    eps = 1e-6
    for idx in range(len(base_uk)):
        uk_plus = base_uk.copy()
        uk_minus = base_uk.copy()
        uk_plus[idx] += eps
        uk_minus[idx] -= eps
        l_plus = float(combined_loss(params._replace(u_known=jnp.asarray(uk_plus))))
        l_minus = float(combined_loss(params._replace(u_known=jnp.asarray(uk_minus))))
        fd = (l_plus - l_minus) / (2.0 * eps)
        assert np.isclose(g_uk[idx], fd, rtol=1e-5, atol=1e-7), (
            f"u_known[{idx}] ({which_solver}) AD={g_uk[idx]}, FD={fd}"
        )


@pytest.mark.parametrize("which_solver", ["sparse", "cg"])
def test_topology_filter_pipeline_ad(which_solver):
    """Verify end-to-end AD through kernel filter -> Helmholtz PDE filter -> Heaviside -> SIMP/RAMP -> FEA."""
    m = _build_curved_quad_vault()
    mesh, base_params = from_model(m)

    # Build element-centroid cone filter (4 quads) and nodal Helmholtz filter (9 nodes -> averaged to quads)
    q_cnct = mesh.cnct_quads
    centroids = np.mean(np.asarray(base_params.crds)[q_cnct], axis=1)
    W_cone = build_kernel_filter(centroids, radius=1.6)
    H_op = build_helmholtz_operator(np.asarray(base_params.crds), q_cnct, radius=1.2)

    E0 = 3.0e7
    Emin = 3.0e2

    @jax.jit
    def filtered_compliance(rho_nodal_raw: jnp.ndarray):
        # Smooth nodal field via manifold Helmholtz filter, project to quad densities, cone-filter, Heaviside, SIMP+RAMP
        rho_helm = helmholtz_filter(H_op, rho_nodal_raw, which_solver=which_solver)
        rho_quad = jnp.mean(rho_helm[q_cnct], axis=1)
        rho_cone = apply_filter(W_cone, rho_quad)
        rho_proj = heaviside_projection(rho_cone, beta=5.0, eta=0.5)
        E_eff = 0.5 * simp(rho_proj, E0=E0, Emin=Emin, penalty=3.0) + 0.5 * ramp(rho_proj, E0=E0, Emin=Emin, q=3.0)
        new_prop_quads = base_params.prop_quads.at[:, 1].set(E_eff)
        return strain_energy(mesh, base_params._replace(prop_quads=new_prop_quads), which_solver=which_solver)

    rho0 = jnp.linspace(0.25, 0.85, mesh.n_node)
    val, ad_grad = jax.value_and_grad(filtered_compliance)(rho0)
    ad_np = np.asarray(ad_grad)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(ad_np))

    rho0_np = np.asarray(rho0, dtype=float)
    eps = 1e-5
    for idx in range(len(rho0_np)):
        r_plus = rho0_np.copy()
        r_minus = rho0_np.copy()
        r_plus[idx] += eps
        r_minus[idx] -= eps
        fd = (float(filtered_compliance(jnp.asarray(r_plus))) - float(filtered_compliance(jnp.asarray(r_minus)))) / (
            2.0 * eps
        )
        assert np.isclose(ad_np[idx], fd, rtol=1e-5, atol=1e-8), (
            f"Filter pipeline ({which_solver}) node {idx}: AD={ad_np[idx]}, FD={fd}"
        )

