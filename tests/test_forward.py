import fea_problem
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from JaxSSO import (
    BeamCol,
    FEParams,
    Model,
    apply_filter,
    assemble_loads,
    build_helmholtz_operator,
    build_kernel_filter,
    fe_solve,
    from_arrays,
    from_model,
    heaviside_projection,
    helmholtz_filter,
    ramp,
    simp,
    strain_energy,
)
from JaxSSO import solver as jaxsso_solver

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_model_solve(which_solver):
    """Benchmark 2D parabolic arch forward solve against SAP2000 strain energy."""
    model = fea_problem.fea_problem_model()
    strain_energy_bench = 3503.7935

    # Should auto-run model_ready() when solve() is called directly
    model.solve(which_solver=which_solver)

    se_direct = float(0.5 * model.u @ model.get_loads())
    se_method = float(model.strain_energy())

    assert np.isclose(se_direct, se_method, rtol=1e-12)
    assert np.isclose(se_direct, strain_energy_bench, rtol=1e-3), (
        f"Solver '{which_solver}' failed: computed={se_direct}, benchmark={strain_energy_bench}"
    )


def test_duplicate_supports_and_out_of_order_nodes():
    """Out-of-order node insertion and repeated add_support calls must be deterministic and non-singular."""
    m = Model()
    # Add nodes in reverse tag order
    m.add_node(2, 2.0, 0.0, 0.0)
    m.add_node(0, 0.0, 0.0, 0.0)
    m.add_node(1, 1.0, 0.0, 0.0)

    E, G, Iy, Iz, J, A = 2.0e11, 8.0e10, 1.0e-4, 2.0e-4, 3.0e-4, 1.0e-2
    m.add_beamcol(1, 1, 2, E, G, Iy, Iz, J, A)
    m.add_beamcol(0, 0, 1, E, G, Iy, Iz, J, A)

    # Call add_support twice with overlapping DOFs
    m.add_support(0, [1, 1, 1, 1, 1, 1])
    m.add_support(0, [1, 1, 1, 0, 0, 0])
    m.add_nodal_load(2, [0.0, 0.0, -1000.0, 0.0, 0.0, 0.0])

    m.solve(which_solver="sparse")
    L = 2.0
    # Bending in X-Z plane uses Iz in JaxSSO's global-Y reference convention
    w_exact = -1000.0 * L**3 / (3.0 * E * Iy) if False else -1000.0 * L**3 / (3.0 * E * Iz)
    assert np.isclose(float(m.u[2 * 6 + 2]), w_exact, rtol=1e-10)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
@pytest.mark.parametrize(
    "tip_xyz,load_dof,tip_load,expected_inertia",
    [
        # Along Global X: local x = +X, local y = -Z, local z = +Y -> Z-load bends in local y (uses Iz)
        ((3.0, 0.0, 0.0), 2, -1200.0, "Iz"),
        # Vertical along Global Z: local x = +Z, local y = +X, local z = +Y -> X-load bends in local y (uses Iz)
        ((0.0, 0.0, 3.0), 0, 1200.0, "Iz"),
        # Aligned along Global Y (Cxz == 0): local x = +Y, local y = -X, local z = +Z -> X-load bends in local y (uses Iz)
        ((0.0, 3.0, 0.0), 0, -1200.0, "Iz"),
        # Aligned along Global Y (Cxz == 0): Z-load bends in local z (uses Iy)
        ((0.0, 3.0, 0.0), 2, 1200.0, "Iy"),
    ],
)
def test_beamcol_cantilever_all_orientations(which_solver, tip_xyz, load_dof, tip_load, expected_inertia):
    """Verify BeamCol orthogonality and exact Euler-Bernoulli deflection along X, Z, and Y (Cxz == 0)."""
    L = 3.0
    E, G = 2.1e11, 8.1e10
    Iy, Iz, J, A = 4.0e-5, 9.0e-5, 1.3e-4, 6.0e-3

    # Check transformation matrix is right-handed and strictly orthogonal
    crds = jnp.array([0.0, 0.0, 0.0, *tip_xyz])
    T = np.asarray(BeamCol.T(crds))
    assert np.allclose(T.T @ T, np.eye(12), atol=1e-14)
    assert np.isclose(np.linalg.det(T[:3, :3]), 1.0, atol=1e-14)

    m = Model()
    m.add_node(0, 0.0, 0.0, 0.0)
    m.add_node(1, *tip_xyz)
    m.add_support(0, [1, 1, 1, 1, 1, 1])

    nodal_f = [0.0] * 6
    nodal_f[load_dof] = tip_load
    m.add_nodal_load(1, nodal_f)
    m.add_beamcol(0, 0, 1, E, G, Iy, Iz, J, A)

    m.solve(which_solver=which_solver)
    I_eff = Iz if expected_inertia == "Iz" else Iy
    delta_exact = tip_load * L**3 / (3.0 * E * I_eff)
    assert np.isclose(float(m.u[6 + load_dof]), delta_exact, rtol=1e-10)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_quad_membrane_patch_and_plate_bending(which_solver):
    """Verify MITC4 Quad element on a uniaxial membrane patch test and simply-supported plate bending."""
    # 1. Uniaxial membrane tension on a 2x2 square mesh of size Lx=2, Ly=2, thickness t=0.05
    E, nu, t = 7.0e10, 0.3, 0.05
    Lx, Ly = 2.0, 2.0
    sigma_x = 1.0e6
    total_force_x = sigma_x * Ly * t

    m_mem = Model()
    xs = [0.0, 1.0, 2.0]
    ys = [0.0, 1.0, 2.0]
    nid = lambda ix, iy: iy * 3 + ix
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            m_mem.add_node(nid(ix, iy), x, y, 0.0)

    ele = 0
    for iy in range(2):
        for ix in range(2):
            # Counter-clockwise node ordering
            m_mem.add_quad(
                ele,
                nid(ix, iy),
                nid(ix + 1, iy),
                nid(ix + 1, iy + 1),
                nid(ix, iy + 1),
                t,
                E,
                nu,
            )
            ele += 1

    # Roller symmetry BCs along x=0 (ux=0, uz=0, rx=ry=rz=0) and y=0 at origin (uy=0)
    for iy in range(3):
        uy_fix = 1 if iy == 0 else 0
        m_mem.add_support(nid(0, iy), [1, uy_fix, 1, 1, 1, 1])
    for iy in range(3):
        for ix in (1, 2):
            m_mem.add_support(nid(ix, iy), [0, 0, 1, 1, 1, 1])

    # Consistent tributary edge loads on x = Lx: [1/4, 1/2, 1/4] * total_force_x
    m_mem.add_nodal_load(nid(2, 0), [0.25 * total_force_x, 0.0, 0.0, 0.0, 0.0, 0.0])
    m_mem.add_nodal_load(nid(2, 1), [0.50 * total_force_x, 0.0, 0.0, 0.0, 0.0, 0.0])
    m_mem.add_nodal_load(nid(2, 2), [0.25 * total_force_x, 0.0, 0.0, 0.0, 0.0, 0.0])

    m_mem.solve(which_solver=which_solver)
    u_mem = np.asarray(m_mem.u)

    ux_tip_exact = sigma_x * Lx / E
    uy_top_exact = -nu * (sigma_x / E) * Ly
    for iy in range(3):
        assert np.isclose(u_mem[nid(2, iy) * 6 + 0], ux_tip_exact, rtol=1e-9)
    for ix in range(3):
        assert np.isclose(u_mem[nid(ix, 2) * 6 + 1], uy_top_exact, rtol=1e-9)

    # 2. Simply-supported thin square plate (8x8 mesh) under central point load P
    n_div = 8
    a = 4.0
    h = 0.04
    P = -1000.0
    m_plate = Model()
    grid = np.linspace(0.0, a, n_div + 1)
    p_nid = lambda ix, iy: iy * (n_div + 1) + ix
    for iy, y in enumerate(grid):
        for ix, x in enumerate(grid):
            tag = p_nid(ix, iy)
            m_plate.add_node(tag, float(x), float(y), 0.0)
            if ix in (0, n_div) or iy in (0, n_div):
                # Soft simply-supported boundary (ux = uy = uz = 0)
                m_plate.add_support(tag, [1, 1, 1, 0, 0, 0])

    ele = 0
    for iy in range(n_div):
        for ix in range(n_div):
            m_plate.add_quad(
                ele,
                p_nid(ix, iy),
                p_nid(ix + 1, iy),
                p_nid(ix + 1, iy + 1),
                p_nid(ix, iy + 1),
                h,
                E,
                nu,
            )
            ele += 1

    center_node = p_nid(n_div // 2, n_div // 2)
    m_plate.add_nodal_load(center_node, [0.0, 0.0, P, 0.0, 0.0, 0.0])
    m_plate.solve(which_solver=which_solver)

    D = E * h**3 / (12.0 * (1.0 - nu**2))
    w_navier = 0.01160 * P * a**2 / D
    w_center = float(m_plate.u[center_node * 6 + 2])
    assert np.isclose(w_center, w_navier, rtol=3e-2)


@pytest.mark.parametrize("which_solver", ["dense", "sparse"])
def test_functional_pytree_jit_and_vmap(which_solver):
    """Verify stateless FEMesh/FEParams matches Model.solve and composes with jit and vmap."""
    model = fea_problem.fea_problem_model()
    model.solve(which_solver=which_solver)

    mesh, params = from_model(model)
    u_func = fe_solve(mesh, params, which_solver=which_solver)
    c_func = strain_energy(mesh, params, which_solver=which_solver)

    assert np.allclose(np.asarray(u_func), np.asarray(model.u), atol=1e-11)
    assert np.isclose(float(c_func), float(model.strain_energy()), rtol=1e-12)

    # Rebuilding an identical mesh via from_arrays should compare equal & match solutions
    mesh2, params2 = from_arrays(
        crds=params.crds,
        known_dofs=mesh.known_id,
        cnct_beamcols=mesh.cnct_beamcols,
        prop_beamcols=params.prop_beamcols,
        nodal_loads=params.nodal_loads,
    )
    assert mesh._aux == mesh2._aux
    assert np.allclose(np.asarray(fe_solve(mesh2, params2, which_solver=which_solver)), np.asarray(u_func), atol=1e-12)

    # Batch 4 distinct arch rise scales and load scales via jax.vmap
    scales = jnp.array([0.8, 1.0, 1.2, 1.5])
    batched_params = FEParams(
        crds=jnp.stack([params.crds.at[:, 2].multiply(s) for s in scales]),
        prop_beamcols=jnp.stack([params.prop_beamcols for _ in scales]),
        prop_quads=jnp.stack([params.prop_quads for _ in scales]),
        nodal_loads=jnp.stack([params.nodal_loads * s for s in scales]),
    )
    vmapped_se = jax.jit(
        jax.vmap(lambda p: strain_energy(mesh, p, which_solver=which_solver))
    )(batched_params)

    for idx, s in enumerate(scales):
        single_p = params._replace(
            crds=params.crds.at[:, 2].multiply(s),
            nodal_loads=params.nodal_loads * s,
        )
        ref_se = strain_energy(mesh, single_p, which_solver=which_solver)
        assert np.isclose(float(vmapped_se[idx]), float(ref_se), rtol=1e-11)


def test_partitioned_vs_augmented_and_cg_equivalence():
    """Verify SPD partitioned solvers ('dense', 'sparse', 'cg') match augmented Lagrange-multiplier solves and cache LU."""
    model = fea_problem.fea_problem_model()
    mesh, params = from_model(model)

    u_aug_dense = np.asarray(fe_solve(mesh, params, which_solver="dense", bc_method="augmented"))
    u_aug_sparse = np.asarray(fe_solve(mesh, params, which_solver="sparse", bc_method="augmented"))
    u_part_dense = np.asarray(fe_solve(mesh, params, which_solver="dense", bc_method="partitioned"))
    u_part_sparse = np.asarray(fe_solve(mesh, params, which_solver="sparse", bc_method="partitioned"))
    u_part_cg = np.asarray(fe_solve(mesh, params, which_solver="cg", bc_method="partitioned"))

    assert np.allclose(u_part_dense, u_aug_dense, rtol=1e-9, atol=1e-11)
    assert np.allclose(u_part_sparse, u_part_dense, rtol=1e-9, atol=1e-11)
    assert np.allclose(u_aug_sparse, u_part_dense, rtol=1e-9, atol=1e-11)
    assert np.allclose(u_part_cg, u_part_dense, rtol=1e-8, atol=1e-10)

    # Verify SuperLU cache populates on forward pass and gracefully handles cache eviction on backward pass
    with jaxsso_solver._LU_LOCK:
        jaxsso_solver._LU_CACHE.clear()
    val, grad_cached = jax.value_and_grad(lambda p: strain_energy(mesh, p, which_solver="sparse"))(params)
    assert len(jaxsso_solver._LU_CACHE) >= 1

    # Also test fallback re-factorization if LRU entry is evicted before backward callback runs
    orig_max = jaxsso_solver._LU_CACHE_MAXSIZE
    try:
        jaxsso_solver._LU_CACHE_MAXSIZE = 0
        with jaxsso_solver._LU_LOCK:
            jaxsso_solver._LU_CACHE.clear()
        val_evicted, grad_evicted = jax.value_and_grad(lambda p: strain_energy(mesh, p, which_solver="sparse"))(params)
        assert np.isclose(float(val), float(val_evicted), rtol=1e-12)
        assert np.allclose(np.asarray(grad_cached.crds), np.asarray(grad_evicted.crds), rtol=1e-12)
    finally:
        jaxsso_solver._LU_CACHE_MAXSIZE = orig_max


@pytest.mark.parametrize("which_solver", ["dense", "sparse", "cg"])
def test_3d_space_truss_and_hybrid_truss_beamcol(which_solver):
    """
    Verify 3D Truss mechanics and selective rotational auto-locking:
    1. Pure 4-bar 3D pyramid space truss (auto-locks [rx, ry, rz] on all pure-truss nodes).
    2. Hybrid Truss + BeamCol tied cantilever (shared node 1 rotates freely while anchor node 2 is auto-locked).
    """
    # 1. Pure 4-bar 3D space pyramid truss
    a, H = 2.0, 3.0
    E, A = 2.0e11, 5.0e-4
    L = np.sqrt(2.0 * a**2 + H**2)
    Px, Py, Pz = 1200.0, -800.0, -3000.0

    m_pyr = Model()
    m_pyr.add_node(0, 0.0, 0.0, H)
    base_xy = [(a, a), (-a, a), (-a, -a), (a, -a)]
    for idx, (bx, by) in enumerate(base_xy, start=1):
        m_pyr.add_node(idx, bx, by, 0.0)
        # Only pin translations; pure-truss rotational DOFs must be auto-locked!
        m_pyr.add_support(idx, [1, 1, 1, 0, 0, 0])
        m_pyr.add_truss(idx - 1, 0, idx, E, A)

    m_pyr.add_nodal_load(0, [Px, Py, Pz, 0.0, 0.0, 0.0])
    m_pyr.solve(which_solver=which_solver)

    ux_exact = Px * L**3 / (4.0 * E * A * a**2)
    uy_exact = Py * L**3 / (4.0 * E * A * a**2)
    uz_exact = Pz * L**3 / (4.0 * E * A * H**2)
    se_exact = 0.5 * (Px * ux_exact + Py * uy_exact + Pz * uz_exact)

    u_pyr = np.asarray(m_pyr.u)
    assert np.allclose(u_pyr[:3], [ux_exact, uy_exact, uz_exact], rtol=1e-9)
    assert np.isclose(float(m_pyr.strain_energy()), se_exact, rtol=1e-9)

    # Also verify functional from_arrays auto-locks pure-truss rotations identically
    mesh_arr, params_arr = from_arrays(
        crds=m_pyr.crds,
        known_dofs=[i * 6 + d for i in range(1, 5) for d in range(3)],
        cnct_trusses=m_pyr.cnct_trusses,
        prop_trusses=m_pyr.prop_trusses,
        nodal_loads=m_pyr.nodal_loads,
    )
    assert np.allclose(np.asarray(fe_solve(mesh_arr, params_arr, which_solver=which_solver)), u_pyr, rtol=1e-9)

    # 2. Hybrid Truss + BeamCol tied cantilever
    L_b, H_t = 4.0, 3.0
    L_t = np.hypot(L_b, H_t)
    E_b, G_b, Iy_b, Iz_b, J_b, A_b = 2.1e11, 8.1e10, 4.0e-5, 8.0e-5, 1.2e-4, 6.0e-3
    E_t, A_t = 2.0e11, 4.0e-4
    P_tip = -2400.0

    m_hyb = Model()
    m_hyb.add_node(0, 0.0, 0.0, 0.0)
    m_hyb.add_node(1, L_b, 0.0, 0.0)  # shared BeamCol + Truss node
    m_hyb.add_node(2, 0.0, 0.0, H_t)  # pure-truss cable anchor
    m_hyb.add_support(0, [1, 1, 1, 1, 1, 1])
    m_hyb.add_support(2, [1, 1, 1, 0, 0, 0])
    m_hyb.add_beamcol(0, 0, 1, E_b, G_b, Iy_b, Iz_b, J_b, A_b)
    m_hyb.add_truss(0, 2, 1, E_t, A_t)
    m_hyb.add_nodal_load(1, [0.0, 0.0, P_tip, 0.0, 0.0, 0.0])
    m_hyb.solve(which_solver=which_solver)

    # Pure-truss node 2 rotations [15, 16, 17] must be in known_id; shared node 1 rotations [9, 10, 11] in unknown_id
    for rot_dof in (15, 16, 17):
        assert rot_dof in m_hyb.known_id
    for rot_dof in (9, 10, 11):
        assert rot_dof in m_hyb.unknown_id

    et = np.array([L_b / L_t, -H_t / L_t])
    K_2x2 = np.diag([E_b * A_b / L_b, 3.0 * E_b * Iz_b / L_b**3]) + (E_t * A_t / L_t) * np.outer(et, et)
    ux_1, uz_1 = np.linalg.solve(K_2x2, np.array([0.0, P_tip]))
    ry_1_exact = -1.5 * uz_1 / L_b  # free tip rotation != 0

    u_hyb = np.asarray(m_hyb.u)
    assert np.isclose(u_hyb[6 + 0], ux_1, rtol=1e-9)
    assert np.isclose(u_hyb[6 + 2], uz_1, rtol=1e-9)
    assert np.isclose(u_hyb[6 + 4], ry_1_exact, rtol=1e-9)


@pytest.mark.parametrize("which_solver", ["dense", "sparse", "cg"])
def test_nonzero_support_settlement(which_solver):
    """Verify non-zero prescribed support displacements (u_known != 0) and exact 0.5 * u^T K u strain energy."""
    L = 4.0
    delta_0 = -0.02
    E, G, Iy, Iz, J, A = 2.0e11, 8.0e10, 5.0e-5, 9.0e-5, 1.4e-4, 8.0e-3

    m = Model()
    m.add_node(0, 0.0, 0.0, 0.0)
    m.add_node(1, 0.5 * L, 0.0, 0.0)
    m.add_node(2, L, 0.0, 0.0)
    m.add_beamcol(0, 0, 1, E, G, Iy, Iz, J, A)
    m.add_beamcol(1, 1, 2, E, G, Iy, Iz, J, A)

    m.add_support(0, [1, 1, 1, 1, 1, 1])
    m.add_support(2, [1, 1, 1, 1, 1, 1], values=[0.0, 0.0, delta_0, 0.0, 0.0, 0.0])

    m.solve(which_solver=which_solver, bc_method="partitioned")
    u_part = np.asarray(m.u)
    se_part = float(m.strain_energy())

    uz_mid_exact = 0.5 * delta_0
    ry_mid_exact = -1.5 * delta_0 / L
    se_exact = 6.0 * E * Iz * delta_0**2 / L**3

    assert np.isclose(u_part[1 * 6 + 2], uz_mid_exact, rtol=1e-9)
    assert np.isclose(u_part[1 * 6 + 4], ry_mid_exact, rtol=1e-9)
    assert np.isclose(u_part[2 * 6 + 2], delta_0, rtol=1e-12)
    assert np.isclose(se_part, se_exact, rtol=1e-9)

    mesh, params = from_model(m)
    assert np.allclose(np.asarray(fe_solve(mesh, params, which_solver=which_solver)), u_part, rtol=1e-9)
    assert np.isclose(float(strain_energy(mesh, params, which_solver=which_solver)), se_exact, rtol=1e-9)

    if which_solver in ("dense", "sparse"):
        m.solve(which_solver=which_solver, bc_method="augmented")
        assert np.allclose(np.asarray(m.u), u_part, rtol=1e-9, atol=1e-11)


def test_self_weight_and_quad_surface_pressure():
    """Verify consistent gravity self-weight on Truss/BeamCol/Quad and normal surface pressure on Quad."""
    g = 9.81

    # 1. Two-element vertical Truss bar under self-weight: u(z) = -rho*g/(2E) * (2*L*z - z^2)
    L_t, E_t, A_t, rho_t = 6.0, 2.0e11, 1.2e-3, 7850.0
    m_tr = Model()
    m_tr.add_node(0, 0.0, 0.0, 0.0)
    m_tr.add_node(1, 0.0, 0.0, 0.5 * L_t)
    m_tr.add_node(2, 0.0, 0.0, L_t)
    m_tr.add_support(0, [1, 1, 1, 0, 0, 0])
    m_tr.add_support(1, [1, 1, 0, 0, 0, 0])
    m_tr.add_support(2, [1, 1, 0, 0, 0, 0])
    m_tr.add_truss(0, 0, 1, E_t, A_t, rho=rho_t)
    m_tr.add_truss(1, 1, 2, E_t, A_t, rho=rho_t)
    m_tr.set_gravity([0.0, 0.0, -g])
    m_tr.solve(which_solver="sparse")
    assert np.isclose(float(m_tr.u[1 * 6 + 2]), -3.0 * rho_t * g * L_t**2 / (8.0 * E_t), rtol=1e-11)
    assert np.isclose(float(m_tr.u[2 * 6 + 2]), -rho_t * g * L_t**2 / (2.0 * E_t), rtol=1e-11)

    # 2. Two-element horizontal BeamCol cantilever under self-weight (exact cubic Hermite fixed-end moments)
    L_b, E_b, G_b, Iy_b, Iz_b, J_b, A_b, rho_b = 4.0, 2.1e11, 8.1e10, 4.0e-5, 8.0e-5, 1.2e-4, 5.0e-3, 7850.0
    m_bc = Model()
    m_bc.add_node(0, 0.0, 0.0, 0.0)
    m_bc.add_node(1, 0.5 * L_b, 0.0, 0.0)
    m_bc.add_node(2, L_b, 0.0, 0.0)
    m_bc.add_support(0, [1, 1, 1, 1, 1, 1])
    m_bc.add_beamcol(0, 0, 1, E_b, G_b, Iy_b, Iz_b, J_b, A_b, rho=rho_b)
    m_bc.add_beamcol(1, 1, 2, E_b, G_b, Iy_b, Iz_b, J_b, A_b, rho=rho_b)
    m_bc.set_gravity([0.0, 0.0, -g])
    m_bc.solve(which_solver="sparse")
    w_tip_exact = -rho_b * A_b * g * L_b**4 / (8.0 * E_b * Iz_b)
    ry_tip_exact = rho_b * A_b * g * L_b**3 / (6.0 * E_b * Iz_b)
    assert np.isclose(float(m_bc.u[2 * 6 + 2]), w_tip_exact, rtol=1e-10)
    assert np.isclose(float(m_bc.u[2 * 6 + 4]), ry_tip_exact, rtol=1e-10)

    # 3. Simply-supported 8x8 thin square Quad plate under uniform pressure vs. Navier series & equivalent gravity
    n_div = 8
    a, h, E_q, nu_q = 4.0, 0.04, 7.0e10, 0.3
    rho_q, g_q = 2500.0, 10.0
    p0 = -rho_q * h * g_q  # -1000 Pa downward

    def _make_plate(use_pressure: bool):
        mp = Model()
        grid = np.linspace(0.0, a, n_div + 1)
        p_nid = lambda ix, iy: iy * (n_div + 1) + ix
        for iy, y in enumerate(grid):
            for ix, x in enumerate(grid):
                tag = p_nid(ix, iy)
                mp.add_node(tag, float(x), float(y), 0.0)
                if ix in (0, n_div) or iy in (0, n_div):
                    mp.add_support(tag, [1, 1, 1, 0, 0, 0])
        ele = 0
        for iy in range(n_div):
            for ix in range(n_div):
                mp.add_quad(
                    ele,
                    p_nid(ix, iy),
                    p_nid(ix + 1, iy),
                    p_nid(ix + 1, iy + 1),
                    p_nid(ix, iy + 1),
                    h,
                    E_q,
                    nu_q,
                    rho=0.0 if use_pressure else rho_q,
                )
                if use_pressure:
                    mp.add_quad_pressure(ele, p0)
                ele += 1
        if not use_pressure:
            mp.set_gravity([0.0, 0.0, -g_q])
        return mp, p_nid(n_div // 2, n_div // 2)

    mp_press, center_nid = _make_plate(use_pressure=True)
    mp_grav, _ = _make_plate(use_pressure=False)
    mp_press.solve(which_solver="sparse")
    mp_grav.solve(which_solver="sparse")

    mesh_p, params_p = from_model(mp_press)
    f_tot_p = np.asarray(assemble_loads(mesh_p, params_p))
    assert np.isclose(np.sum(f_tot_p[2::6]), p0 * a**2, rtol=1e-13)
    assert np.allclose(np.asarray(mp_press.u), np.asarray(mp_grav.u), atol=1e-12)

    D = E_q * h**3 / (12.0 * (1.0 - nu_q**2))
    w_navier_unif = 0.004062 * p0 * a**4 / D
    assert np.isclose(float(mp_press.u[center_nid * 6 + 2]), w_navier_unif, rtol=2.5e-2)

    # 4. Inclined 45-degree Quad panel: normal pressure acts strictly along right-hand-rule surface normal
    m_inc = Model()
    m_inc.add_node(0, 0.0, 0.0, 0.0)
    m_inc.add_node(1, 1.0, 0.0, 1.0)  # length sqrt(2) at 45 deg
    m_inc.add_node(2, 1.0, 2.0, 1.0)
    m_inc.add_node(3, 0.0, 2.0, 0.0)  # width 2.0 -> area = 2 * sqrt(2)
    m_inc.add_support(0, [1, 1, 1, 1, 1, 1])
    m_inc.add_support(3, [1, 1, 1, 1, 1, 1])
    m_inc.add_quad(0, 0, 1, 2, 3, 0.05, E_q, nu_q)
    p_inc = 500.0
    m_inc.add_quad_pressure(0, p_inc)
    mesh_inc, params_inc = from_model(m_inc)
    f_inc = np.asarray(assemble_loads(mesh_inc, params_inc))
    area_inc = 2.0 * np.sqrt(2.0)
    expected_resultant = p_inc * area_inc * np.array([-1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)])
    actual_resultant = np.array([np.sum(f_inc[0::6]), np.sum(f_inc[1::6]), np.sum(f_inc[2::6])])
    assert np.allclose(actual_resultant, expected_resultant, rtol=1e-12, atol=1e-12)


def test_filters_and_material_interpolation_forward():
    """Verify spatial cone kernel filter, curved/graph Helmholtz filter, and SIMP/RAMP/Heaviside functions."""
    # 1. Spatial kernel filter vs. exact dense cone formula
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.0, 3.0, size=(25, 3))
    radius = 1.25
    W = build_kernel_filter(pts, radius=radius)

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    w_raw = np.maximum(0.0, radius - dmat)
    W_dense_ref = w_raw / np.sum(w_raw, axis=1, keepdims=True)

    ones = jnp.ones((25,))
    assert np.allclose(np.asarray(apply_filter(W, ones)), 1.0, atol=1e-13)
    x_sig = jnp.asarray(rng.uniform(0.1, 0.9, size=(25,)))
    assert np.allclose(np.asarray(apply_filter(W, x_sig)), W_dense_ref @ np.asarray(x_sig), atol=1e-13)

    # 2. Helmholtz filter on both 1D bar connectivity (N, 2) and curved 3D shell mesh (N_q, 4)
    line_pts = np.column_stack([np.linspace(0.0, 4.0, 9), np.zeros(9), np.sin(np.linspace(0.0, np.pi, 9))])
    line_cnct = np.column_stack([np.arange(8), np.arange(1, 9)])
    op_1d = build_helmholtz_operator(line_pts, line_cnct, radius=1.2)

    impulse_1d = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    out_1d_sparse = np.asarray(helmholtz_filter(op_1d, impulse_1d, which_solver="sparse"))
    out_1d_cg = np.asarray(helmholtz_filter(op_1d, impulse_1d, which_solver="cg"))
    out_1d_dense = np.asarray(helmholtz_filter(op_1d, impulse_1d, which_solver="dense"))

    assert np.allclose(out_1d_sparse, out_1d_dense, atol=1e-12)
    assert np.allclose(out_1d_cg, out_1d_dense, atol=1e-10)
    assert np.allclose(np.asarray(helmholtz_filter(op_1d, 2.5 * jnp.ones(9))), 2.5, atol=1e-11)
    assert np.isclose(np.sum(np.asarray(op_1d.mass) * out_1d_sparse), np.sum(np.asarray(op_1d.mass) * np.asarray(impulse_1d)), rtol=1e-11)
    assert 0.0 < np.min(out_1d_sparse) < np.max(out_1d_sparse) < 1.0

    # Curved 3D 3x3 quad shell dome
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, 4), np.linspace(-1.0, 1.0, 4), indexing="xy")
    zs = 0.6 * (1.0 - 0.5 * (xs**2 + ys**2))
    shell_pts = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    q_cnct = []
    for iy in range(3):
        for ix in range(3):
            n0 = iy * 4 + ix
            q_cnct.append([n0, n0 + 1, n0 + 5, n0 + 4])
    op_2d = build_helmholtz_operator(shell_pts, np.asarray(q_cnct, dtype=np.int32), radius=1.1)
    checker = jnp.asarray([(ix + iy) % 2 for iy in range(4) for ix in range(4)], dtype=float)
    sm_sparse = np.asarray(helmholtz_filter(op_2d, checker, which_solver="sparse"))
    sm_cg = np.asarray(helmholtz_filter(op_2d, checker, which_solver="cg"))
    assert np.allclose(sm_sparse, sm_cg, atol=1e-10)
    assert np.allclose(np.asarray(helmholtz_filter(op_2d, -1.7 * jnp.ones(16))), -1.7, atol=1e-11)
    assert np.isclose(np.sum(np.asarray(op_2d.mass) * sm_sparse), np.sum(np.asarray(op_2d.mass) * np.asarray(checker)), rtol=1e-11)
    assert np.min(sm_sparse) > 0.0 and np.max(sm_sparse) < 1.0

    # 3. Material interpolation & Heaviside projection
    E0, Emin = 2.0e11, 1.0e2
    assert np.isclose(float(simp(jnp.array(0.0), E0=E0, Emin=Emin, penalty=3.0)), Emin)
    assert np.isclose(float(simp(jnp.array(1.0), E0=E0, Emin=Emin, penalty=3.0)), E0)
    assert np.isclose(float(ramp(jnp.array(0.0), E0=E0, Emin=Emin, q=3.0)), Emin)
    assert np.isclose(float(ramp(jnp.array(1.0), E0=E0, Emin=Emin, q=3.0)), E0)
    assert float(jax.grad(lambda r: ramp(r, E0=E0, Emin=Emin, q=3.0))(0.0)) > 0.0
    assert np.isclose(float(heaviside_projection(jnp.array(0.0), beta=8.0, eta=0.5)), 0.0, atol=1e-12)
    assert np.isclose(float(heaviside_projection(jnp.array(0.5), beta=8.0, eta=0.5)), 0.5, atol=1e-12)
    assert np.isclose(float(heaviside_projection(jnp.array(1.0), beta=8.0, eta=0.5)), 1.0, atol=1e-12)

