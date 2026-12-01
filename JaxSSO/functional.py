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
        "n_beamcol",
        "cnct_beamcols",
        "n_quad",
        "cnct_quads",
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
    ):
        self.ndof = int(ndof)
        self.known_id = np.asarray(known_id, dtype=np.int32).copy()
        self.unknown_id = np.asarray(unknown_id, dtype=np.int32).copy()
        self.n_beamcol = int(n_beamcol)
        self.cnct_beamcols = np.asarray(cnct_beamcols, dtype=np.int32).reshape(self.n_beamcol, 2).copy()
        self.n_quad = int(n_quad)
        self.cnct_quads = np.asarray(cnct_quads, dtype=np.int32).reshape(self.n_quad, 4).copy()

        for arr in (self.known_id, self.unknown_id, self.cnct_beamcols, self.cnct_quads):
            arr.flags.writeable = False

        self._hash = hash(
            (
                self.ndof,
                self.n_beamcol,
                self.n_quad,
                self.known_id.tobytes(),
                self.cnct_beamcols.tobytes(),
                self.cnct_quads.tobytes(),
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
            and np.array_equal(self.known_id, other.known_id)
            and np.array_equal(self.cnct_beamcols, other.cnct_beamcols)
            and np.array_equal(self.cnct_quads, other.cnct_quads)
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
            _aux=aux_data,
        )


class FEParams(NamedTuple):
    """
    Differentiable JAX PyTree holding nodal coordinates, element properties, and loads.

    Attributes
    ----------
    crds : jnp.ndarray
        Nodal coordinates of shape `(n_node, 3)`.
    prop_beamcols : jnp.ndarray
        Beam-column properties `[E, G, Iy, Iz, J, A]` of shape `(n_beamcol, 6)`.
    prop_quads : jnp.ndarray
        MITC4 quad properties `[t, E, nu, kx_mod, ky_mod]` of shape `(n_quad, 5)`.
    nodal_loads : jnp.ndarray
        Global external nodal load vector of shape `(ndof,)`.
    """

    crds: jnp.ndarray
    prop_beamcols: jnp.ndarray
    prop_quads: jnp.ndarray
    nodal_loads: jnp.ndarray


def from_model(model) -> Tuple[FEMesh, FEParams]:
    """Extract an immutable `(FEMesh, FEParams)` pair from an existing `JaxSSO.model.Model`."""
    if not getattr(model, "_is_ready", False):
        model.model_ready()

    mesh = FEMesh(
        ndof=model.ndof,
        known_id=model.known_id,
        unknown_id=model.unknown_id,
        n_beamcol=model.n_beamcol,
        cnct_beamcols=model.cnct_beamcols,
        n_quad=model.n_quad,
        cnct_quads=model.cnct_quads,
    )
    params = FEParams(
        crds=jnp.asarray(model.crds, dtype=float),
        prop_beamcols=jnp.asarray(model.prop_beamcols, dtype=float),
        prop_quads=jnp.asarray(model.prop_quads, dtype=float),
        nodal_loads=jnp.asarray(model.nodal_loads, dtype=float),
    )
    return mesh, params


def from_arrays(
    crds,
    known_dofs,
    cnct_beamcols=None,
    prop_beamcols=None,
    cnct_quads=None,
    prop_quads=None,
    nodal_loads=None,
) -> Tuple[FEMesh, FEParams]:
    """Vectorized constructor building `(FEMesh, FEParams)` directly from arrays without loops."""
    crds_arr = jnp.asarray(crds, dtype=float)
    n_node = int(crds_arr.shape[0])
    ndof = 6 * n_node

    known_id = np.unique(np.asarray(known_dofs, dtype=np.int32).ravel())
    all_indices = np.arange(ndof, dtype=np.int32)
    unknown_id = np.setdiff1d(all_indices, known_id, assume_unique=True)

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
    )
    params = FEParams(
        crds=crds_arr,
        prop_beamcols=prop_bc,
        prop_quads=prop_qd,
        nodal_loads=loads_arr,
    )
    return mesh, params


def select_solver_fn(which_solver: str = "sparse", enforce_scipy_sparse: bool = True):
    """Return the linear solver callable matching `which_solver`."""
    if which_solver == "dense":
        return solver.jax_dense_solve
    if which_solver == "sparse":
        if enforce_scipy_sparse or jax.default_backend() != "gpu":
            return solver.sci_sparse_solve
        return solver.jax_sparse_solve
    raise ValueError(f"Unknown solver '{which_solver}'. Expected 'dense' or 'sparse'.")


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
    )


def assemble_system(mesh: FEMesh, params: FEParams):
    """Assemble the augmented saddle-point system `(K_aug, f_aug)`."""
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
    )
    f_aug = assemblemodel.f_aug_func(params.nodal_loads, mesh.known_id)
    return k_aug, f_aug


@partial(jax.jit, static_argnames=("which_solver", "enforce_scipy_sparse"))
def fe_solve(
    mesh: FEMesh,
    params: FEParams,
    which_solver: str = "sparse",
    enforce_scipy_sparse: bool = True,
) -> jnp.ndarray:
    """Pure functional forward FEA solve returning global displacements `u` of shape `(ndof,)`."""
    k_aug, f_aug = assemble_system(mesh, params)
    solve_fn = select_solver_fn(which_solver, enforce_scipy_sparse)
    return solve_fn(k_aug, f_aug)[: mesh.ndof]


@partial(jax.jit, static_argnames=("which_solver", "enforce_scipy_sparse"))
def strain_energy(
    mesh: FEMesh,
    params: FEParams,
    which_solver: str = "sparse",
    enforce_scipy_sparse: bool = True,
) -> jnp.ndarray:
    """Pure functional total strain energy `0.5 * f^T u`."""
    u = fe_solve(mesh, params, which_solver=which_solver, enforce_scipy_sparse=enforce_scipy_sparse)
    return 0.5 * jnp.dot(params.nodal_loads, u)
