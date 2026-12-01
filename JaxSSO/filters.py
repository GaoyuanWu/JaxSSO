"""
Differentiable spatial filters, Helmholtz manifold filters, and material interpolation utilities
for shape, size, and topology optimization in JaxSSO.
"""

from functools import partial
from typing import NamedTuple, Union

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse
from scipy.spatial import cKDTree

from . import solver


class HelmholtzOperator(NamedTuple):
    """
    Discrete manifold Helmholtz filter operator `(lhs, mass)` solving:
        lhs @ x_tilde = mass * x,   where lhs = diag(mass) + r^2 * K_laplacian

    Registered automatically as a JAX PyTree (`NamedTuple`):
    - `lhs` (`sparse.BCOO`) is symmetric positive definite (SPD).
    - Constant fields `x = c * ones` are preserved to machine precision (`K_laplacian @ ones = 0`).
    - Domain-integrated quantity `sum(mass * x_tilde) == sum(mass * x)` is strictly conserved.
    """

    lhs: sparse.BCOO
    mass: jnp.ndarray


def build_kernel_filter(coords, radius: float) -> sparse.BCOO:
    """
    Build a row-normalized linear cone filter matrix `W` in sparse `BCOO` format:
        w_ij = max(0, radius - ||x_i - x_j||),   W_ij = w_ij / sum_k w_ik

    Uses `scipy.spatial.cKDTree` at setup time so memory and work scale as `O(N * k_neighbors)`
    instead of `O(N^2)`. Matrix-vector products `W @ x` are natively differentiable in JAX.

    Parameters
    ----------
    coords : array-like of shape `(N, D)`
        Coordinates of element centroids or design nodes.
    radius : float
        Filter cutoff radius (`radius > 0`).

    Returns
    -------
    W : jax.experimental.sparse.BCOO of shape `(N, N)`
    """
    if radius <= 0.0:
        raise ValueError(f"Filter radius must be positive, got {radius}.")

    pts = np.asarray(coords, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    n_pts = pts.shape[0]
    if n_pts == 0:
        return sparse.BCOO(
            (jnp.zeros((0,), dtype=float), jnp.zeros((0, 2), dtype=jnp.int32)),
            shape=(0, 0),
        )

    tree = cKDTree(pts)
    dist_coo = tree.sparse_distance_matrix(tree, max_distance=float(radius), output_type="coo_matrix")

    rows = np.asarray(dist_coo.row, dtype=np.int32)
    cols = np.asarray(dist_coo.col, dtype=np.int32)
    dists = np.asarray(dist_coo.data, dtype=float)
    weights = np.maximum(0.0, float(radius) - dists)

    row_sums = np.zeros((n_pts,), dtype=float)
    np.add.at(row_sums, rows, weights)
    norm_weights = weights / np.maximum(row_sums[rows], 1e-30)

    indices = jnp.asarray(np.stack([rows, cols], axis=1), dtype=jnp.int32)
    data = jnp.asarray(norm_weights, dtype=float)
    return sparse.BCOO((data, indices), shape=(n_pts, n_pts))


def apply_filter(filter_matrix: sparse.BCOO, values: jnp.ndarray) -> jnp.ndarray:
    """Apply a sparse `BCOO` filter matrix `W @ values`."""
    return filter_matrix @ values


def build_helmholtz_operator(crds, cnct, radius: float) -> HelmholtzOperator:
    """
    Build a symmetric positive-definite discrete manifold Helmholtz PDE operator:
        (M + r^2 K) x_tilde = M x,   where r = radius / (2 * sqrt(3))

    Supports both:
    - 1D bar/beam networks in 3D (`cnct` of shape `(n_ele, 2)`): linear 1D FEM Laplacian & lumped length.
    - 2D curved shell manifolds in 3D (`cnct` of shape `(n_quad, 4)`): 2x2 Gauss surface-metric
      Laplacian & lumped area, avoiding Euclidean jump-across-folds artifacts.
    """
    if radius <= 0.0:
        raise ValueError(f"Helmholtz radius must be positive, got {radius}.")

    pts = np.asarray(crds, dtype=float)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected nodal coordinates of shape (N, 2) or (N, 3), got {pts.shape}.")
    if pts.shape[1] == 2:
        pts = np.hstack([pts, np.zeros((pts.shape[0], 1), dtype=float)])

    n_pts = pts.shape[0]
    cnct_arr = np.asarray(cnct, dtype=np.int32)
    r_eff_sq = (float(radius) / (2.0 * np.sqrt(3.0))) ** 2

    if cnct_arr.ndim != 2 or cnct_arr.shape[0] == 0:
        idx = jnp.stack([jnp.arange(n_pts, dtype=jnp.int32)] * 2, axis=1)
        ones = jnp.ones((n_pts,), dtype=float)
        return HelmholtzOperator(lhs=sparse.BCOO((ones, idx), shape=(n_pts, n_pts)), mass=ones)

    mass = np.zeros((n_pts,), dtype=float)

    if cnct_arr.shape[1] == 2:
        u = cnct_arr[:, 0]
        v = cnct_arr[:, 1]
        lengths = np.linalg.norm(pts[v] - pts[u], axis=1)
        valid = lengths > 1e-12
        u = u[valid]
        v = v[valid]
        lengths = lengths[valid]

        np.add.at(mass, u, 0.5 * lengths)
        np.add.at(mass, v, 0.5 * lengths)
        mass_safe = np.where(mass > 0.0, mass, 1.0)

        k_edge = r_eff_sq / lengths
        diag_k = np.zeros((n_pts,), dtype=float)
        np.add.at(diag_k, u, k_edge)
        np.add.at(diag_k, v, k_edge)

        rows = np.concatenate([np.arange(n_pts, dtype=np.int32), u, v])
        cols = np.concatenate([np.arange(n_pts, dtype=np.int32), v, u])
        vals = np.concatenate([mass_safe + diag_k, -k_edge, -k_edge])

    elif cnct_arr.shape[1] == 4:
        # 2x2 Gauss quadrature on curved 3D quadrilateral manifold elements
        n_q = cnct_arr.shape[0]
        xq = pts[cnct_arr]  # (n_q, 4, 3)
        gp = 1.0 / np.sqrt(3.0)
        gauss_pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

        k_ele = np.zeros((n_q, 4, 4), dtype=float)
        m_ele = np.zeros((n_q, 4), dtype=float)

        for xi, eta in gauss_pts:
            N = 0.25 * np.array(
                [
                    (1.0 - xi) * (1.0 - eta),
                    (1.0 + xi) * (1.0 - eta),
                    (1.0 + xi) * (1.0 + eta),
                    (1.0 - xi) * (1.0 + eta),
                ],
                dtype=float,
            )
            dN = 0.25 * np.array(
                [
                    [-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)],
                    [-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)],
                ],
                dtype=float,
            )  # (2, 4)

            # Tangent vectors J_a = sum_k dN_{a,k} X_k -> (n_q, 2, 3)
            J = np.einsum("ak,qkd->qad", dN, xq)
            g11 = np.sum(J[:, 0, :] * J[:, 0, :], axis=1)
            g12 = np.sum(J[:, 0, :] * J[:, 1, :], axis=1)
            g22 = np.sum(J[:, 1, :] * J[:, 1, :], axis=1)
            det_g = np.maximum(g11 * g22 - g12 * g12, 1e-24)
            dA = np.sqrt(det_g)

            G_inv = np.zeros((n_q, 2, 2), dtype=float)
            G_inv[:, 0, 0] = g22 / det_g
            G_inv[:, 0, 1] = -g12 / det_g
            G_inv[:, 1, 0] = -g12 / det_g
            G_inv[:, 1, 1] = g11 / det_g

            # Surface stiffness at Gauss point: (dN^T G^{-1} dN) * dA -> (n_q, 4, 4)
            k_gp = np.einsum("ai,qab,bj,q->qij", dN, G_inv, dN, dA)
            k_ele += k_gp
            m_ele += dA[:, None] * N[None, :]

        np.add.at(mass, cnct_arr.ravel(), m_ele.ravel())
        mass_safe = np.where(mass > 0.0, mass, 1.0)

        ii = np.repeat(cnct_arr, 4, axis=1).ravel()
        jj = np.tile(cnct_arr, (1, 4)).ravel()
        rows = np.concatenate([np.arange(n_pts, dtype=np.int32), ii])
        cols = np.concatenate([np.arange(n_pts, dtype=np.int32), jj])
        vals = np.concatenate([mass_safe, (r_eff_sq * k_ele).ravel()])
    else:
        raise ValueError(f"Unsupported connectivity width {cnct_arr.shape[1]}; expected 2 or 4.")

    lhs = sparse.BCOO(
        (jnp.asarray(vals, dtype=float), jnp.asarray(np.stack([rows, cols], axis=1), dtype=jnp.int32)),
        shape=(n_pts, n_pts),
    )
    return HelmholtzOperator(lhs=lhs, mass=jnp.asarray(mass_safe, dtype=float))


@partial(jax.jit, static_argnames=("which_solver",))
def helmholtz_filter(
    operator: Union[HelmholtzOperator, sparse.BCOO],
    values: jnp.ndarray,
    which_solver: str = "sparse",
) -> jnp.ndarray:
    """
    Apply discrete PDE Helmholtz smoothing by solving the SPD linear system:
        lhs @ x_tilde = mass * values   (or `H @ x_tilde = values` if a raw `BCOO` is passed).

    Differentiable in reverse-mode AD via cached SuperLU (`'sparse'`), `'cg'`, or `'dense'`.
    """
    if isinstance(operator, HelmholtzOperator):
        lhs = operator.lhs
        rhs = operator.mass * values
    else:
        lhs = operator
        rhs = values

    if which_solver == "sparse":
        return solver.sci_partitioned_solve(lhs, rhs)
    if which_solver == "cg":
        return solver.cg_partitioned_solve(lhs, rhs)
    if which_solver == "dense":
        return solver.dense_partitioned_solve(lhs, rhs)
    raise ValueError(f"Unknown solver '{which_solver}'. Expected 'sparse', 'cg', or 'dense'.")


def simp(rho: jnp.ndarray, E0: float = 1.0, Emin: float = 1e-9, penalty: float = 3.0) -> jnp.ndarray:
    """Modified SIMP stiffness interpolation: `E(rho) = Emin + rho^p * (E0 - Emin)`."""
    return Emin + (rho ** penalty) * (E0 - Emin)


def ramp(rho: jnp.ndarray, E0: float = 1.0, Emin: float = 1e-9, q: float = 3.0) -> jnp.ndarray:
    """RAMP stiffness interpolation (non-zero sensitivity at `rho = 0`): `Emin + rho / (1 + q*(1 - rho)) * (E0 - Emin)`."""
    return Emin + (rho / (1.0 + q * (1.0 - rho))) * (E0 - Emin)


def heaviside_projection(rho: jnp.ndarray, beta: float = 8.0, eta: float = 0.5) -> jnp.ndarray:
    """Smooth threshold Heaviside projection pushing intermediate densities toward `{0, 1}`."""
    num = jnp.tanh(beta * eta) + jnp.tanh(beta * (rho - eta))
    den = jnp.tanh(beta * eta) + jnp.tanh(beta * (1.0 - eta))
    return num / den
