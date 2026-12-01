import fea_problem
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from JaxSSO import (
    BeamCol,
    FEParams,
    Model,
    fe_solve,
    from_arrays,
    from_model,
    strain_energy,
)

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
