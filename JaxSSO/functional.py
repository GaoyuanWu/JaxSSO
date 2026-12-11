"""
Stateless, JAX-PyTree functional core for JaxSSO.

Separates static mesh topology (`FEMesh`) from differentiable parameters (`FEParams`),
enabling Tracer-leak-free composition with `jax.jit`, `jax.grad`, `jax.value_and_grad`,
`jax.vmap`, Optax, and Flax neural networks.
"""

from functools import partial
from typing import NamedTuple, Optional, Tuple

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class

from . import assemblemodel, solver


class _MeshAux:
    """Hashable, value-comparable container for static mesh topology arrays."""

    __slots__ = (
        "ndof",
        "known_id",
        "unknown_id",
        "dof_to_free",
        "n_beamcol",
        "cnct_beamcols",
        "n_quad",
        "cnct_quads",
        "n_truss",
        "cnct_trusses",
        "_hash",
    )

    def __init__(
        self,
        ndof: int,
        known_id: np.ndarray,
        unknown_id: np.ndarray,
        n_beamcol: int,
        cnct_beamcols: np.ndarray,
        n_quad: int,
        cnct_quads: np.ndarray,
        n_truss: int = 0,
        cnct_trusses: Optional[np.ndarray] = None,
    ):
        self.ndof = int(ndof)
        self.known_id = np.asarray(known_id, dtype=np.int32).copy()
        self.unknown_id = np.asarray(unknown_id, dtype=np.int32).copy()

        dof_to_free = np.full(self.ndof, -1, dtype=np.int32)
        dof_to_free[self.unknown_id] = np.arange(self.unknown_id.shape[0], dtype=np.int32)
        self.dof_to_free = dof_to_free

        self.n_beamcol = int(n_beamcol)
        self.cnct_beamcols = np.asarray(cnct_beamcols, dtype=np.int32).reshape(self.n_beamcol, 2).copy()
        self.n_quad = int(n_quad)
        self.cnct_quads = np.asarray(cnct_quads, dtype=np.int32).reshape(self.n_quad, 4).copy()
        self.n_truss = int(n_truss)
        if cnct_trusses is None or self.n_truss == 0:
            self.cnct_trusses = np.zeros((0, 2), dtype=np.int32)
        else:
            self.cnct_trusses = np.asarray(cnct_trusses, dtype=np.int32).reshape(self.n_truss, 2).copy()

        for arr in (
            self.known_id,
            self.unknown_id,
            self.dof_to_free,
            self.cnct_beamcols,
            self.cnct_quads,
            self.cnct_trusses,
        ):
            arr.flags.writeable = False

        self._hash = hash(
            (
                self.ndof,
                self.n_beamcol,
                self.n_quad,
                self.n_truss,
                self.known_id.tobytes(),
                self.cnct_beamcols.tobytes(),
                self.cnct_quads.tobytes(),
                self.cnct_trusses.tobytes(),
            )
        )

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _MeshAux):
            return False
        return (
            self.ndof == other.ndof
            and self.n_beamcol == other.n_beamcol
            and self.n_quad == other.n_quad
            and self.n_truss == other.n_truss
            and np.array_equal(self.known_id, other.known_id)
            and np.array_equal(self.cnct_beamcols, other.cnct_beamcols)
            and np.array_equal(self.cnct_quads, other.cnct_quads)
            and np.array_equal(self.cnct_trusses, other.cnct_trusses)
        )


@register_pytree_node_class
class FEMesh:
    """
    Immutable static finite-element mesh topology registered as a static JAX PyTree.

    Because `FEMesh` has no dynamic PyTree leaves, passing it to `@jax.jit`,
    `jax.grad`, or `jax.vmap(..., in_axes=(None, 0))` requires no `static_argnums`.
    """

    def __init__(
        self,
        ndof: int,
        known_id: np.ndarray,
        unknown_id: np.ndarray,
        n_beamcol: int,
        cnct_beamcols: np.ndarray,
        n_quad: int,
        cnct_quads: np.ndarray,
        n_truss: int = 0,
        cnct_trusses: Optional[np.ndarray] = None,
        _aux: Optional[_MeshAux] = None,
    ):
        self._aux = _aux if _aux is not None else _MeshAux(
            ndof=ndof,
            known_id=known_id,
            unknown_id=unknown_id,
            n_beamcol=n_beamcol,
            cnct_beamcols=cnct_beamcols,
            n_quad=n_quad,
            cnct_quads=cnct_quads,
            n_truss=n_truss,
            cnct_trusses=cnct_trusses,
        )

    @property
    def ndof(self) -> int:
        return self._aux.ndof

    @property
    def n_node(self) -> int:
        return self._aux.ndof // 6

    @property
    def known_id(self) -> np.ndarray:
        return self._aux.known_id

    @property
    def unknown_id(self) -> np.ndarray:
        return self._aux.unknown_id

    @property
    def dof_to_free(self) -> np.ndarray:
        return self._aux.dof_to_free

    @property
    def n_beamcol(self) -> int:
        return self._aux.n_beamcol

    @property
    def cnct_beamcols(self) -> np.ndarray:
        return self._aux.cnct_beamcols

    @property
    def n_quad(self) -> int:
        return self._aux.n_quad

    @property
    def cnct_quads(self) -> np.ndarray:
        return self._aux.cnct_quads

    @property
    def n_truss(self) -> int:
        return self._aux.n_truss

    @property
    def cnct_trusses(self) -> np.ndarray:
        return self._aux.cnct_trusses

    def tree_flatten(self):
        return (), self._aux

    @classmethod
    def tree_unflatten(cls, aux_data: _MeshAux, children):
        del children
        return cls(
            ndof=aux_data.ndof,
            known_id=aux_data.known_id,
            unknown_id=aux_data.unknown_id,
            n_beamcol=aux_data.n_beamcol,
            cnct_beamcols=aux_data.cnct_beamcols,
            n_quad=aux_data.n_quad,
            cnct_quads=aux_data.cnct_quads,
            n_truss=aux_data.n_truss,
            cnct_trusses=aux_data.cnct_trusses,
            _aux=aux_data,
        )


class FEParams(NamedTuple):
    """
    Differentiable JAX PyTree holding nodal coordinates, element properties, loads, and BCs.

    Required fields maintain full backward compatibility with 4-argument construction;
    optional fields (`None` by default) become differentiable PyTree leaves when populated.
    """

    crds: jnp.ndarray
    prop_beamcols: jnp.ndarray
    prop_quads: jnp.ndarray
    nodal_loads: jnp.ndarray
    prop_trusses: Optional[jnp.ndarray] = None
    u_known: Optional[jnp.ndarray] = None
    rho_beamcols: Optional[jnp.ndarray] = None
    rho_quads: Optional[jnp.ndarray] = None
    rho_trusses: Optional[jnp.ndarray] = None
    quad_pressures: Optional[jnp.ndarray] = None
    gravity_vec: Optional[jnp.ndarray] = None
    nodal_masses: Optional[jnp.ndarray] = None


def from_model(model) -> Tuple[FEMesh, FEParams]:
    """Extract an immutable `(FEMesh, FEParams)` pair from an existing `JaxSSO.model.Model`."""
    if not getattr(model, "_is_ready", False):
        model.model_ready()

    n_truss = getattr(model, "n_truss", 0)
    mesh = FEMesh(
        ndof=model.ndof,
        known_id=model.known_id,
        unknown_id=model.unknown_id,
        n_beamcol=model.n_beamcol,
        cnct_beamcols=model.cnct_beamcols,
        n_quad=model.n_quad,
        cnct_quads=model.cnct_quads,
        n_truss=n_truss,
        cnct_trusses=getattr(model, "cnct_trusses", None),
    )
    prop_trusses = (
        jnp.asarray(model.prop_trusses, dtype=float) if n_truss > 0 else None
    )
    params = FEParams(
        crds=jnp.asarray(model.crds, dtype=float),
        prop_beamcols=jnp.asarray(model.prop_beamcols, dtype=float),
        prop_quads=jnp.asarray(model.prop_quads, dtype=float),
        nodal_loads=jnp.asarray(model.nodal_loads, dtype=float),
        prop_trusses=prop_trusses,
        u_known=getattr(model, "u_known", None),
        rho_beamcols=getattr(model, "rho_beamcols", None),
        rho_quads=getattr(model, "rho_quads", None),
        rho_trusses=getattr(model, "rho_trusses", None),
        quad_pressures=getattr(model, "quad_pressures", None),
        gravity_vec=getattr(model, "gravity_vec", None),
        nodal_masses=getattr(model, "nodal_masses", None),
    )
    return mesh, params


def _auto_lock_pure_truss_rotations(
    known_dofs: np.ndarray,
    cnct_bc: np.ndarray,
    cnct_qd: np.ndarray,
    cnct_tr: np.ndarray,
) -> np.ndarray:
    """Auto-restrain zero-stiffness rotational DOFs `[rx, ry, rz]` on pure-truss nodes."""
    if cnct_tr.shape[0] == 0:
        return np.unique(known_dofs)

    bending_nodes = set(cnct_bc.ravel().tolist()) | set(cnct_qd.ravel().tolist())
    truss_nodes = set(cnct_tr.ravel().tolist())
    extra = []
    for nid in sorted(truss_nodes - bending_nodes):
        base = int(nid) * 6
        extra.extend((base + 3, base + 4, base + 5))
    if not extra:
        return np.unique(known_dofs)
    return np.unique(np.concatenate([known_dofs, np.asarray(extra, dtype=np.int32)]))


def from_arrays(
    crds,
    known_dofs,
    cnct_beamcols=None,
    prop_beamcols=None,
    cnct_quads=None,
    prop_quads=None,
    nodal_loads=None,
    cnct_trusses=None,
    prop_trusses=None,
    u_known=None,
    rho_beamcols=None,
    rho_quads=None,
    rho_trusses=None,
    quad_pressures=None,
    gravity_vec=None,
    auto_lock_truss_rotations: bool = True,
    nodal_masses=None,
) -> Tuple[FEMesh, FEParams]:
    """Vectorized constructor building `(FEMesh, FEParams)` directly from arrays without loops."""
    crds_arr = jnp.asarray(crds, dtype=float)
    n_node = int(crds_arr.shape[0])
    ndof = 6 * n_node

    if cnct_beamcols is None or len(cnct_beamcols) == 0:
        cnct_bc = np.zeros((0, 2), dtype=np.int32)
        prop_bc = jnp.zeros((0, 6), dtype=float)
    else:
        cnct_bc = np.asarray(cnct_beamcols, dtype=np.int32).reshape(-1, 2)
        prop_bc = jnp.asarray(prop_beamcols, dtype=float).reshape(cnct_bc.shape[0], 6)

    if cnct_quads is None or len(cnct_quads) == 0:
        cnct_qd = np.zeros((0, 4), dtype=np.int32)
        prop_qd = jnp.zeros((0, 5), dtype=float)
    else:
        cnct_qd = np.asarray(cnct_quads, dtype=np.int32).reshape(-1, 4)
        prop_qd = jnp.asarray(prop_quads, dtype=float).reshape(cnct_qd.shape[0], 5)

    if cnct_trusses is None or len(cnct_trusses) == 0:
        cnct_tr = np.zeros((0, 2), dtype=np.int32)
        prop_tr = None
    else:
        cnct_tr = np.asarray(cnct_trusses, dtype=np.int32).reshape(-1, 2)
        prop_tr = jnp.asarray(prop_trusses, dtype=float).reshape(cnct_tr.shape[0], 2)

    user_known = np.unique(np.asarray(known_dofs, dtype=np.int32).ravel())
    if auto_lock_truss_rotations and cnct_tr.shape[0] > 0:
        known_id = _auto_lock_pure_truss_rotations(user_known, cnct_bc, cnct_qd, cnct_tr)
        if u_known is not None and known_id.shape[0] != user_known.shape[0]:
            u_map = jnp.zeros((ndof,), dtype=float).at[user_known].set(jnp.asarray(u_known, dtype=float))
            u_known_arr = u_map[known_id]
        else:
            u_known_arr = None if u_known is None else jnp.asarray(u_known, dtype=float)
    else:
        known_id = user_known
        u_known_arr = None if u_known is None else jnp.asarray(u_known, dtype=float)

    all_indices = np.arange(ndof, dtype=np.int32)
    unknown_id = np.setdiff1d(all_indices, known_id, assume_unique=True)

    loads_arr = (
        jnp.zeros((ndof,), dtype=float)
        if nodal_loads is None
        else jnp.asarray(nodal_loads, dtype=float).reshape(ndof)
    )

    mesh = FEMesh(
        ndof=ndof,
        known_id=known_id,
        unknown_id=unknown_id,
        n_beamcol=cnct_bc.shape[0],
        cnct_beamcols=cnct_bc,
        n_quad=cnct_qd.shape[0],
        cnct_quads=cnct_qd,
        n_truss=cnct_tr.shape[0],
        cnct_trusses=cnct_tr,
    )
    params = FEParams(
        crds=crds_arr,
        prop_beamcols=prop_bc,
        prop_quads=prop_qd,
        nodal_loads=loads_arr,
        prop_trusses=prop_tr,
        u_known=u_known_arr,
        rho_beamcols=None if rho_beamcols is None else jnp.asarray(rho_beamcols, dtype=float),
        rho_quads=None if rho_quads is None else jnp.asarray(rho_quads, dtype=float),
        rho_trusses=None if rho_trusses is None else jnp.asarray(rho_trusses, dtype=float),
        quad_pressures=None if quad_pressures is None else jnp.asarray(quad_pressures, dtype=float),
        gravity_vec=None if gravity_vec is None else jnp.asarray(gravity_vec, dtype=float),
        nodal_masses=None if nodal_masses is None else jnp.asarray(nodal_masses, dtype=float),
    )
    return mesh, params


def select_solver_fn(
    which_solver: str = "sparse",
    enforce_scipy_sparse: bool = True,
    bc_method: str = "partitioned",
):
    """
    Return the linear solver callable matching `(which_solver, bc_method)`.

    Active default: `bc_method='partitioned'` (`'sparse'`, `'cg'`, or `'dense'` SPD free-DOF solvers).
    Legacy compatibility: `bc_method='augmented'` (Lagrange-multiplier saddle-point solvers; uses
    `enforce_scipy_sparse` when `which_solver='sparse'`).
    """
    if bc_method == "partitioned":
        if which_solver == "dense":
            return solver.dense_partitioned_solve
        if which_solver == "sparse":
            return solver.sci_partitioned_solve
        if which_solver == "cg":
            return solver.cg_partitioned_solve
        raise ValueError(f"Unknown solver '{which_solver}'. Expected 'dense', 'sparse', or 'cg'.")
    if bc_method == "augmented":
        if which_solver == "dense":
            return solver.jax_dense_solve
        if which_solver == "sparse":
            if enforce_scipy_sparse or jax.default_backend() != "gpu":
                return solver.sci_sparse_solve
            return solver.jax_sparse_solve
        raise ValueError(f"Solver '{which_solver}' requires bc_method='partitioned'.")
    raise ValueError(f"Unknown bc_method '{bc_method}'. Expected 'partitioned' or 'augmented'.")


def assemble_k(mesh: FEMesh, params: FEParams):
    """Assemble the unaugmented global stiffness matrix in `BCOO` sparse format."""
    return assemblemodel.K_func(
        params.crds,
        mesh.ndof,
        mesh.n_beamcol,
        mesh.cnct_beamcols,
        params.prop_beamcols,
        mesh.n_quad,
        mesh.cnct_quads,
        params.prop_quads,
        n_truss=mesh.n_truss,
        cnct_trusses=mesh.cnct_trusses,
        prop_trusses=params.prop_trusses,
    )


def assemble_m(mesh: FEMesh, params: FEParams, mass_type: str = "consistent"):
    """Assemble the unaugmented global mass matrix in `BCOO` sparse format (`consistent` or `lumped`)."""
    return assemblemodel.M_func(
        params.crds,
        mesh.ndof,
        n_beamcol=mesh.n_beamcol,
        cnct_beamcols=mesh.cnct_beamcols,
        prop_beamcols=params.prop_beamcols,
        rho_beamcols=params.rho_beamcols,
        n_quad=mesh.n_quad,
        cnct_quads=mesh.cnct_quads,
        prop_quads=params.prop_quads,
        rho_quads=params.rho_quads,
        n_truss=mesh.n_truss,
        cnct_trusses=mesh.cnct_trusses,
        prop_trusses=params.prop_trusses,
        rho_trusses=params.rho_trusses,
        nodal_masses=params.nodal_masses,
        mass_type=mass_type,
    )



def assemble_loads(mesh: FEMesh, params: FEParams) -> jnp.ndarray:
    """Assemble total differentiable external loads (point loads + gravity + shell pressure)."""
    return assemblemodel.total_loads_func(
        params.crds,
        mesh.ndof,
        params.nodal_loads,
        n_beamcol=mesh.n_beamcol,
        cnct_beamcols=mesh.cnct_beamcols,
        prop_beamcols=params.prop_beamcols,
        rho_beamcols=params.rho_beamcols,
        n_quad=mesh.n_quad,
        cnct_quads=mesh.cnct_quads,
        prop_quads=params.prop_quads,
        rho_quads=params.rho_quads,
        quad_pressures=params.quad_pressures,
        n_truss=mesh.n_truss,
        cnct_trusses=mesh.cnct_trusses,
        prop_trusses=params.prop_trusses,
        rho_trusses=params.rho_trusses,
        gravity_vec=params.gravity_vec,
    )


def assemble_system(mesh: FEMesh, params: FEParams, bc_method: str = "partitioned"):
    """
    Assemble `(K_uu, b_free)` for `bc_method='partitioned'` (default SPD free-DOF system)
    or `(K_aug, f_aug)` for `bc_method='augmented'` (legacy Lagrange-multiplier saddle-point system).
    """
    loads = assemble_loads(mesh, params)
    if bc_method == "partitioned":
        k_bcoo = assemble_k(mesh, params)
        return assemblemodel.partition_system(
            k_bcoo,
            loads,
            mesh.unknown_id,
            mesh.known_id,
            mesh.dof_to_free,
            u_known=params.u_known,
        )
    if bc_method == "augmented":
        k_bcoo = assemble_k(mesh, params)
        k_aug = assemblemodel.K_aug_func(
            params.crds,
            mesh.ndof,
            mesh.known_id,
            mesh.n_beamcol,
            mesh.cnct_beamcols,
            params.prop_beamcols,
            mesh.n_quad,
            mesh.cnct_quads,
            params.prop_quads,
            n_truss=mesh.n_truss,
            cnct_trusses=mesh.cnct_trusses,
            prop_trusses=params.prop_trusses,
        )
        f_aug = assemblemodel.f_aug_func(loads, mesh.known_id, u_known=params.u_known, K_bcoo=k_bcoo)
        return k_aug, f_aug
    raise ValueError(f"Unknown bc_method '{bc_method}'. Expected 'partitioned' or 'augmented'.")


@partial(jax.jit, static_argnames=("which_solver", "enforce_scipy_sparse", "bc_method"))
def fe_solve(
    mesh: FEMesh,
    params: FEParams,
    which_solver: str = "sparse",
    enforce_scipy_sparse: bool = True,
    bc_method: str = "partitioned",
) -> jnp.ndarray:
    """
    Pure functional forward FEA solve returning global displacements `u` of shape `(ndof,)`.

    Defaults to the partitioned SPD solver (`bc_method='partitioned'`, `which_solver='sparse'`);
    `bc_method='augmented'` and `enforce_scipy_sparse` are retained for legacy compatibility.
    """
    solve_fn = select_solver_fn(which_solver, enforce_scipy_sparse, bc_method=bc_method)
    lhs, rhs = assemble_system(mesh, params, bc_method=bc_method)
    if bc_method == "partitioned":
        u_free = solve_fn(lhs, rhs)
        return assemblemodel.reconstruct_u(
            u_free, mesh.ndof, mesh.unknown_id, mesh.known_id, u_known=params.u_known
        )
    return solve_fn(lhs, rhs)[: mesh.ndof]


@partial(jax.jit, static_argnames=("which_solver", "enforce_scipy_sparse", "bc_method"))
def strain_energy(
    mesh: FEMesh,
    params: FEParams,
    which_solver: str = "sparse",
    enforce_scipy_sparse: bool = True,
    bc_method: str = "partitioned",
) -> jnp.ndarray:
    """Pure functional elastic strain energy `0.5 * u^T K u` (defaults to `bc_method='partitioned'`)."""
    u = fe_solve(
        mesh,
        params,
        which_solver=which_solver,
        enforce_scipy_sparse=enforce_scipy_sparse,
        bc_method=bc_method,
    )
    k_bcoo = assemble_k(mesh, params)
    return 0.5 * jnp.dot(u, assemblemodel.sparse_matvec(k_bcoo, u))
