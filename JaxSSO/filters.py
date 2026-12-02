"""
Differentiable spatial kernel filters and material interpolation utilities
for shape, size, and topology optimization in JaxSSO.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse
from scipy.spatial import cKDTree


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
