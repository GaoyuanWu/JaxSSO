"""
Differentiable Structural Dynamics for JaxSSO (Plan 4).

Provides:
- Generalized SPD/SPSD modal analysis (`modal_solve`, `modal_solve_free`) with custom VJP
  supporting both natural-frequency sensitivities (zero extra linear solves) and mode-shape
  sensitivities (bordered deflated adjoint).
- Implicit Newmark-beta direct transient integration (`newmark_solve`, `newmark_solve_free`)
  with a single-factorization custom-VJP discrete adjoint reusing the cached effective dynamic
  stiffness factorization `K_hat` across all forward and backward time steps.
- Modal superposition transient solver (`modal_transient_solve`), modal mass participation
  diagnostics (`modal_participation`), Rayleigh damping utilities (`rayleigh_coefficients`,
  `rayleigh_damping`), seismic base-excitation loading (`seismic_loads`), and smooth KS
  minimum-eigenvalue aggregation (`ks_min_eigenvalue`).
"""

from functools import partial
from typing import Dict, NamedTuple, Optional, Tuple, Union

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.experimental import sparse
import numpy as np
from scipy.linalg import cholesky as scipy_cholesky, eigh as scipy_eigh, solve_triangular as scipy_solve_triangular
from scipy.sparse import bmat as scipy_bmat, csc_matrix as scipy_csc_matrix, csr_matrix as scipy_csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh as scipy_eigsh, splu as splu_scipy

from . import assemblemodel, functional
from .functional import FEMesh, FEParams
from .solver import _get_lu_factor, _splu_spd, _store_lu_factor, _wrap_bcoo_cotangent


class ModalResult(NamedTuple):
    """Modal analysis result container."""

    omegas_sq: jnp.ndarray       # (n_modes,) squared natural frequencies omega_k^2 [rad^2/s^2]
    omegas: jnp.ndarray          # (n_modes,) natural circular frequencies omega_k [rad/s]
    frequencies_hz: jnp.ndarray  # (n_modes,) cyclic natural frequencies f_k = omega_k / (2*pi) [Hz]
    periods: jnp.ndarray         # (n_modes,) natural periods T_k = 2*pi / omega_k [s]
    modes_free: jnp.ndarray      # (n_free, n_modes) M_uu-orthonormal free-DOF eigenvectors
    modes: jnp.ndarray           # (ndof, n_modes) full global-DOF mode shapes


class TransientResult(NamedTuple):
    """Transient time-history integration result container."""

    t: jnp.ndarray      # (n_steps,) time vector [s]
    u: jnp.ndarray      # (n_steps, ndof) global nodal displacements (relative to supports under seismic motion)
    v: jnp.ndarray      # (n_steps, ndof) global nodal velocities
    a: jnp.ndarray      # (n_steps, ndof) global nodal relative accelerations
    a_abs: jnp.ndarray  # (n_steps, ndof) global nodal absolute accelerations (a + Gamma @ a_g)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _bcoo_to_sym_dense(mat: sparse.BCOO) -> jnp.ndarray:
    n = mat.shape[0]
    rows = mat.indices[:, 0]
    cols = mat.indices[:, 1]
    dense = jnp.zeros((n, n), dtype=mat.data.dtype).at[rows, cols].add(mat.data)
    return 0.5 * (dense + dense.T)


def _sparse_matvec_t(mat: sparse.BCOO, x: jnp.ndarray) -> jnp.ndarray:
    rows = mat.indices[:, 0]
    cols = mat.indices[:, 1]
    return jnp.zeros((mat.shape[1],), dtype=x.dtype).at[cols].add(mat.data * x[rows])


def _contract_time_bcoo(
    lam_all: jnp.ndarray,
    x_all: jnp.ndarray,
    rows: jnp.ndarray,
    cols: jnp.ndarray,
) -> jnp.ndarray:
    """Compute `-sum_t lam_all[t, rows] * x_all[t, cols]` in O(nnz) memory without (T, nnz) allocation."""
    def body(acc, pair):
        lt, xt = pair
        return acc - lt[rows] * xt[cols], None

    grad_data, _ = jax.lax.scan(
        body,
        jnp.zeros((rows.shape[0],), dtype=lam_all.dtype),
        (lam_all, x_all),
    )
    return grad_data


def _normalize_mode_signs_jax(modes: jnp.ndarray) -> jnp.ndarray:
    """Fix eigenvector column signs deterministically with index tie-breaking for antisymmetric modes."""
    n = modes.shape[0]
    if n == 0 or modes.shape[1] == 0:
        return modes
    tie_break = 1.0 + 1e-6 * (jnp.arange(n, dtype=modes.dtype) / max(n, 1))[:, None]
    idx = jnp.argmax(jnp.abs(modes) * tie_break, axis=0)
    cols = jnp.arange(modes.shape[1])
    peak_vals = modes[idx, cols]
    signs = jnp.where(peak_vals < 0.0, -1.0, 1.0)
    return modes * signs[None, :]


def _normalize_mode_signs_np(modes: np.ndarray) -> np.ndarray:
    n = modes.shape[0]
    if n == 0 or modes.shape[1] == 0:
        return modes
    out = modes.copy()
    tie_break = 1.0 + 1e-6 * (np.arange(n, dtype=out.dtype) / max(n, 1))
    for k in range(out.shape[1]):
        idx = int(np.argmax(np.abs(out[:, k]) * tie_break))
        if out[idx, k] < 0.0:
            out[:, k] = -out[:, k]
    return out


# ---------------------------------------------------------------------------
# Rayleigh Damping & Smooth Frequency Aggregation Utilities
# ---------------------------------------------------------------------------

def rayleigh_coefficients(
    omega_1: Union[float, jnp.ndarray],
    omega_2: Union[float, jnp.ndarray],
    zeta_1: Union[float, jnp.ndarray],
    zeta_2: Optional[Union[float, jnp.ndarray]] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute differentiable Rayleigh damping coefficients `(alpha_m, beta_k)` for `C = alpha_m M + beta_k K`
    matching target damping ratios `(zeta_1, zeta_2)` at reference circular frequencies `(omega_1, omega_2)`.
    If `zeta_2` is omitted, uses equal damping `zeta_2 = zeta_1`.
    """
    w1 = jnp.asarray(omega_1, dtype=float)
    w2 = jnp.asarray(omega_2, dtype=float)
    z1 = jnp.asarray(zeta_1, dtype=float)
    z2 = z1 if zeta_2 is None else jnp.asarray(zeta_2, dtype=float)

    denom = w2 * w2 - w1 * w1
    denom_safe = jnp.where(jnp.abs(denom) > 1e-12, denom, 1.0)
    beta_k = jnp.where(
        jnp.abs(denom) > 1e-12,
        2.0 * (z2 * w2 - z1 * w1) / denom_safe,
        z1 / jnp.maximum(w1, 1e-12),
    )
    alpha_m = 2.0 * w1 * z1 - beta_k * w1 * w1
    return alpha_m, beta_k


def rayleigh_damping(
    M_bcoo: sparse.BCOO,
    K_bcoo: sparse.BCOO,
    alpha_m: Union[float, jnp.ndarray],
    beta_k: Union[float, jnp.ndarray],
) -> sparse.BCOO:
    """Assemble proportional Rayleigh damping matrix `C = alpha_m * M + beta_k * K` in BCOO format."""
    data = jnp.concatenate([alpha_m * M_bcoo.data, beta_k * K_bcoo.data], axis=0)
    indices = jnp.concatenate([M_bcoo.indices, K_bcoo.indices], axis=0)
    return sparse.BCOO((data, indices), shape=K_bcoo.shape)


def ks_min_eigenvalue(omegas_sq: jnp.ndarray, rho_ks: float = 50.0) -> jnp.ndarray:
    """
    Smooth, scale-normalized Kreisselmeier-Steinhauser lower-bound approximation to `min(omegas_sq)`.
    Uses a smooth RMS scale factor `s = sqrt(mean(lam^2))` (differentiated consistently) and an exact
    algebraic log-sum-exp shift so derivatives remain C^inf exact even at repeated eigenvalues.
    """
    lam = jnp.asarray(omegas_sq, dtype=float)
    scale = jnp.sqrt(jnp.mean(lam * lam) + 1e-30)
    u = lam / scale
    u_shift = jax.lax.stop_gradient(jnp.min(u))
    ks_u = u_shift - (1.0 / rho_ks) * jnp.log(jnp.sum(jnp.exp(-rho_ks * (u - u_shift))))
    return scale * ks_u


# ---------------------------------------------------------------------------
# Differentiable Generalized Modal Solver: K_uu phi = omega^2 M_uu phi
# ---------------------------------------------------------------------------

def _solve_modes_dense_jax(K_uu: sparse.BCOO, M_uu: sparse.BCOO, n_modes: int):
    """Pure-JAX generalized SPD/SPSD eigensolver factoring K_uu = L_K L_K^T (handles semi-definite M_uu)."""
    K_sym = _bcoo_to_sym_dense(K_uu)
    M_sym = _bcoo_to_sym_dense(M_uu)
    L_K = jnp.linalg.cholesky(K_sym)
    # A = L_K^{-1} M_sym L_K^{-T} has eigenvalues mu_k = 1 / omega_k^2 >= 0
    W = jax.scipy.linalg.solve_triangular(L_K, M_sym, lower=True)
    A = jax.scipy.linalg.solve_triangular(L_K, W.T, lower=True).T
    A = 0.5 * (A + A.T)
    mu_all, y_all = jnp.linalg.eigh(A)
    mu = mu_all[::-1][:n_modes]
    y = y_all[:, ::-1][:, :n_modes]
    omegas_sq = 1.0 / jnp.maximum(mu, 1e-30)
    modes_raw = jax.scipy.linalg.solve_triangular(L_K.T, y, lower=False)
    modes = modes_raw * jnp.sqrt(omegas_sq)[None, :]
    modes = _normalize_mode_signs_jax(modes)
    return omegas_sq, modes


def _solve_modes_sparse_host(K_uu: sparse.BCOO, M_uu: sparse.BCOO, n_modes: int):
    """SciPy shift-invert ARPACK eigensolver (`sigma=0`, SuperLU on K_uu) wrapped in `jax.pure_callback`."""
    n_free = K_uu.shape[0]

    def host_cb(k_data, k_idx, m_data, m_idx):
        ki = np.asarray(k_idx)
        mi = np.asarray(m_idx)
        K_raw = scipy_csc_matrix((np.asarray(k_data), (ki[:, 0], ki[:, 1])), shape=(n_free, n_free))
        M_raw = scipy_csc_matrix((np.asarray(m_data), (mi[:, 0], mi[:, 1])), shape=(n_free, n_free))
        K_csc = 0.5 * (K_raw + K_raw.T)
        M_csc = 0.5 * (M_raw + M_raw.T)

        # Use dense Cholesky reduction for small systems or when requesting nearly all modes
        if n_free <= 64 or n_modes >= n_free - 2:
            K_d = K_csc.toarray()
            M_d = M_csc.toarray()
            L_K = scipy_cholesky(K_d, lower=True)
            W = scipy_solve_triangular(L_K, M_d, lower=True)
            A = scipy_solve_triangular(L_K, W.T, lower=True).T
            A = 0.5 * (A + A.T)
            mu_all, y_all = scipy_eigh(A)
            mu = mu_all[::-1][:n_modes]
            y = y_all[:, ::-1][:, :n_modes]
            lam = 1.0 / np.maximum(mu, 1e-30)
            phi = scipy_solve_triangular(L_K.T, y, lower=False) * np.sqrt(lam)[None, :]
            phi = _normalize_mode_signs_np(phi)
            return np.asarray(lam, dtype=np.float64), np.asarray(phi, dtype=np.float64)

        lu_K = splu_scipy(K_csc)
        op_inv = LinearOperator((n_free, n_free), matvec=lu_K.solve, dtype=np.float64)
        v0 = np.ones(n_free, dtype=np.float64)
        vals, vecs = scipy_eigsh(
            K_csc,
            k=n_modes,
            M=M_csc,
            sigma=0.0,
            which="LM",
            OPinv=op_inv,
            v0=v0,
            tol=1e-14,
        )
        order = np.argsort(np.real(vals))
        lam = np.real(vals[order]).astype(np.float64)
        phi = np.real(vecs[:, order]).astype(np.float64)
        # Enforce exact M-unit normalization and deterministic column signs
        for k in range(n_modes):
            pk = phi[:, k]
            norm_m = float(np.sqrt(max(pk @ (M_csc @ pk), 1e-30)))
            phi[:, k] = pk / norm_m
        phi = _normalize_mode_signs_np(phi)
        return lam, phi

    out_shapes = (
        jax.ShapeDtypeStruct((n_modes,), K_uu.data.dtype),
        jax.ShapeDtypeStruct((n_free, n_modes), K_uu.data.dtype),
    )
    return jax.pure_callback(
        host_cb,
        out_shapes,
        K_uu.data,
        K_uu.indices,
        M_uu.data,
        M_uu.indices,
        vmap_method="sequential",
    )


@partial(jax.custom_vjp, nondiff_argnums=(2, 3))
def _modal_solve_free_impl(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    n_modes: int,
    which_solver: str,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    if which_solver == "dense":
        return _solve_modes_dense_jax(K_uu, M_uu, n_modes)
    if which_solver == "sparse":
        return _solve_modes_sparse_host(K_uu, M_uu, n_modes)
    raise ValueError(f"Unknown modal solver '{which_solver}'. Expected 'sparse' or 'dense'.")


def _modal_solve_free_fwd(K_uu: sparse.BCOO, M_uu: sparse.BCOO, n_modes: int, which_solver: str):
    omegas_sq, modes = _modal_solve_free_impl(K_uu, M_uu, n_modes, which_solver)
    return (omegas_sq, modes), (K_uu, M_uu, omegas_sq, modes)


def _compute_eigvec_adjoints_dense(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    omegas_sq: jnp.ndarray,
    modes: jnp.ndarray,
    g_modes: jnp.ndarray,
) -> jnp.ndarray:
    K_sym = _bcoo_to_sym_dense(K_uu)
    M_sym = _bcoo_to_sym_dense(M_uu)
    k_scale = jnp.maximum(jnp.mean(jnp.abs(jnp.diag(K_sym))), 1.0)

    def solve_one(lk, pk, gk):
        c_k = jnp.dot(pk, gk)
        Mpk = M_sym @ pk
        gk_perp = gk - c_k * Mpk
        alpha_b = k_scale / jnp.maximum(jnp.dot(Mpk, Mpk), 1e-30)
        B_op = (K_sym - lk * M_sym) + alpha_b * jnp.outer(Mpk, Mpk)
        return jnp.linalg.solve(B_op, gk_perp)

    psi_cols = jax.vmap(solve_one, in_axes=(0, 1, 1), out_axes=1)(omegas_sq, modes, g_modes)
    return psi_cols


def _compute_eigvec_adjoints_sparse(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    omegas_sq: jnp.ndarray,
    modes: jnp.ndarray,
    g_modes: jnp.ndarray,
) -> jnp.ndarray:
    n_free, n_modes = modes.shape

    def host_bwd_cb(k_data, k_idx, m_data, m_idx, lam_arr, phi_arr, g_phi_arr):
        ki = np.asarray(k_idx)
        mi = np.asarray(m_idx)
        K_raw = scipy_csc_matrix((np.asarray(k_data), (ki[:, 0], ki[:, 1])), shape=(n_free, n_free))
        M_raw = scipy_csc_matrix((np.asarray(m_data), (mi[:, 0], mi[:, 1])), shape=(n_free, n_free))
        K_csc = 0.5 * (K_raw + K_raw.T)
        M_csc = 0.5 * (M_raw + M_raw.T)
        k_scale = max(float(np.mean(np.abs(K_csc.diagonal()))), 1.0)
        lam_np = np.asarray(lam_arr)
        phi_np = np.asarray(phi_arr)
        g_np = np.asarray(g_phi_arr)
        psi_np = np.zeros_like(phi_np)

        for k in range(n_modes):
            gk = g_np[:, k]
            if np.linalg.norm(gk) == 0.0:
                continue
            pk = phi_np[:, k]
            lk = float(lam_np[k])
            c_k = float(np.dot(pk, gk))
            Mpk = M_csc @ pk
            gk_perp = gk - c_k * Mpk
            # Exact sparse Schur complement of (K - lk M + alpha_b Mpk Mpk^T) psi = gk_perp
            # scaled to K's diagonal magnitude so SuperLU pivoting is well-conditioned:
            alpha_b = k_scale / max(float(np.dot(Mpk, Mpk)), 1e-30)
            s_ab = np.sqrt(alpha_b)
            col_vec = scipy_csc_matrix((s_ab * Mpk).reshape(n_free, 1))
            corner = scipy_csc_matrix(np.array([[-1.0]], dtype=np.float64))
            bordered = scipy_bmat(
                [[K_csc - lk * M_csc, col_vec], [col_vec.T, corner]],
                format="csc",
            )
            rhs = np.concatenate([gk_perp, np.zeros(1, dtype=gk.dtype)])
            sol = splu_scipy(bordered).solve(rhs)
            psi_np[:, k] = sol[:n_free]
        return psi_np.astype(phi_np.dtype)

    return jax.pure_callback(
        host_bwd_cb,
        jax.ShapeDtypeStruct(modes.shape, modes.dtype),
        K_uu.data,
        K_uu.indices,
        M_uu.data,
        M_uu.indices,
        omegas_sq,
        modes,
        g_modes,
        vmap_method="sequential",
    )


def _modal_solve_free_bwd(n_modes: int, which_solver: str, res, g):
    del n_modes
    K_uu, M_uu, omegas_sq, modes = res
    g_lam, g_modes = g

    has_mode_grad = jnp.any(g_modes != 0.0)
    if which_solver == "dense":
        psi = jax.lax.cond(
            has_mode_grad,
            lambda _: _compute_eigvec_adjoints_dense(K_uu, M_uu, omegas_sq, modes, g_modes),
            lambda _: jnp.zeros_like(modes),
            operand=None,
        )
    else:
        psi = jax.lax.cond(
            has_mode_grad,
            lambda _: _compute_eigvec_adjoints_sparse(K_uu, M_uu, omegas_sq, modes, g_modes),
            lambda _: jnp.zeros_like(modes),
            operand=None,
        )

    c_vec = jnp.sum(modes * g_modes, axis=0)  # (n_modes,)

    Kr = K_uu.indices[:, 0]
    Kc = K_uu.indices[:, 1]
    grad_K_data = jnp.sum(
        g_lam[None, :] * modes[Kr, :] * modes[Kc, :]
        - 0.5 * (psi[Kr, :] * modes[Kc, :] + modes[Kr, :] * psi[Kc, :]),
        axis=1,
    )

    Mr = M_uu.indices[:, 0]
    Mc = M_uu.indices[:, 1]
    grad_M_data = jnp.sum(
        -(g_lam * omegas_sq + 0.5 * c_vec)[None, :] * modes[Mr, :] * modes[Mc, :]
        + 0.5 * omegas_sq[None, :] * (psi[Mr, :] * modes[Mc, :] + modes[Mr, :] * psi[Mc, :]),
        axis=1,
    )

    return _wrap_bcoo_cotangent(K_uu, grad_K_data), _wrap_bcoo_cotangent(M_uu, grad_M_data)


_modal_solve_free_impl.defvjp(_modal_solve_free_fwd, _modal_solve_free_bwd)


def modal_solve_free(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    n_modes: int = 6,
    which_solver: str = "sparse",
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Differentiable generalized eigensolver on free DOFs:
        `K_uu phi_k = omegas_sq[k] M_uu phi_k`, `phi_k^T M_uu phi_j = delta_{kj}`.

    Returns `(omegas_sq, modes_free)` with shapes `(n_modes,)` and `(n_free, n_modes)`.
    """
    n_free = int(K_uu.shape[0])
    m = int(n_modes)
    if m <= 0:
        raise ValueError(f"n_modes must be positive, got {n_modes}.")
    if m > n_free:
        raise ValueError(f"Requested n_modes={m} exceeds number of free DOFs n_free={n_free}.")
    return _modal_solve_free_impl(K_uu, M_uu, m, which_solver)


# ---------------------------------------------------------------------------
# Differentiable Implicit Newmark-beta Direct Transient Solver
# ---------------------------------------------------------------------------

def _newmark_constants(dt: float, beta: float, gamma: float):
    c0 = 1.0 / (beta * dt * dt)
    c1 = gamma / (beta * dt)
    c2 = 1.0 / (beta * dt)
    c3 = 1.0 / (2.0 * beta) - 1.0
    c4 = gamma / beta - 1.0
    c5 = dt * (gamma / (2.0 * beta) - 1.0)
    c6 = dt * (1.0 - gamma)
    c7 = gamma * dt
    return c0, c1, c2, c3, c4, c5, c6, c7


def _newmark_dense_primal(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    f_free: jnp.ndarray,
    dt: float,
    alpha_m: jnp.ndarray,
    beta_k: jnp.ndarray,
    u0: jnp.ndarray,
    v0: jnp.ndarray,
    beta: float,
    gamma: float,
):
    c0, c1, c2, c3, c4, c5, c6, c7 = _newmark_constants(dt, beta, gamma)
    n_free = K_uu.shape[0]
    Kr, Kc = K_uu.indices[:, 0], K_uu.indices[:, 1]
    Mr, Mc = M_uu.indices[:, 0], M_uu.indices[:, 1]
    K_d = jnp.zeros((n_free, n_free), dtype=K_uu.data.dtype).at[Kr, Kc].add(K_uu.data)
    M_d = jnp.zeros((n_free, n_free), dtype=M_uu.data.dtype).at[Mr, Mc].add(M_uu.data)

    diag_M = jnp.diag(M_d)
    is_singular_M = jnp.min(jnp.abs(diag_M)) <= 1e-30 * jnp.maximum(jnp.max(jnp.abs(diag_M)), 1.0)
    eps_k = jax.lax.stop_gradient(
        jnp.where(
            is_singular_M,
            1e-12 * jnp.trace(M_d) / jnp.maximum(jnp.trace(K_d), 1e-30),
            0.0,
        )
    )
    M_reg = M_d + eps_k * K_d
    r0 = f_free[0] - (alpha_m * (M_d @ v0) + beta_k * (K_d @ v0)) - (K_d @ u0)
    a0 = jnp.linalg.solve(M_reg, r0)

    if f_free.shape[0] == 1:
        return u0[None, :], v0[None, :], a0[None, :], eps_k, jnp.int64(0)

    K_hat = (1.0 + beta_k * c1) * K_d + (c0 + alpha_m * c1) * M_d
    lu_piv = jax.scipy.linalg.lu_factor(K_hat)

    def step(carry, f_next):
        u_n, v_n, a_n = carry
        p_m = (c0 + alpha_m * c1) * u_n + (c2 + alpha_m * c4) * v_n + (c3 + alpha_m * c5) * a_n
        p_k = beta_k * (c1 * u_n + c4 * v_n + c5 * a_n)
        rhs = f_next + (M_d @ p_m) + (K_d @ p_k)
        u_next = jax.scipy.linalg.lu_solve(lu_piv, rhs, trans=0)
        a_next = c0 * (u_next - u_n) - c2 * v_n - c3 * a_n
        v_next = v_n + c6 * a_n + c7 * a_next
        return (u_next, v_next, a_next), (u_next, v_next, a_next)

    _, (u_rest, v_rest, a_rest) = jax.lax.scan(step, (u0, v0, a0), f_free[1:])
    u_all = jnp.concatenate([u0[None, :], u_rest], axis=0)
    v_all = jnp.concatenate([v0[None, :], v_rest], axis=0)
    a_all = jnp.concatenate([a0[None, :], a_rest], axis=0)
    return u_all, v_all, a_all, eps_k, jnp.int64(0)


def _newmark_sparse_primal(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    f_free: jnp.ndarray,
    dt: float,
    alpha_m: jnp.ndarray,
    beta_k: jnp.ndarray,
    u0: jnp.ndarray,
    v0: jnp.ndarray,
    beta: float,
    gamma: float,
):
    c0, c1, c2, c3, c4, c5, c6, c7 = _newmark_constants(dt, beta, gamma)
    n_steps, n_free = f_free.shape

    def fwd_cb(k_data, k_idx, m_data, m_idx, f_arr, am_val, bk_val, u0_arr, v0_arr):
        ki = np.asarray(k_idx)
        mi = np.asarray(m_idx)
        K_csc = scipy_csc_matrix((np.asarray(k_data), (ki[:, 0], ki[:, 1])), shape=(n_free, n_free))
        M_csc = scipy_csc_matrix((np.asarray(m_data), (mi[:, 0], mi[:, 1])), shape=(n_free, n_free))
        K_csr = K_csc.tocsr()
        M_csr = M_csc.tocsr()

        f_np = np.asarray(f_arr, dtype=np.float64)
        am = float(np.asarray(am_val))
        bk = float(np.asarray(bk_val))
        u_n = np.asarray(u0_arr, dtype=np.float64).copy()
        v_n = np.asarray(v0_arr, dtype=np.float64).copy()

        diag_m = M_csc.diagonal()
        max_dm = float(np.max(np.abs(diag_m))) if n_free > 0 else 1.0
        if n_free > 0 and float(np.min(np.abs(diag_m))) <= 1e-30 * max(max_dm, 1.0):
            tr_m = float(np.sum(diag_m))
            tr_k = float(np.sum(K_csc.diagonal()))
            eps_k = 1e-12 * tr_m / max(tr_k, 1e-30)
            M_reg_csc = M_csc + eps_k * K_csc
        else:
            eps_k = 0.0
            M_reg_csc = M_csc

        try:
            lu_M = _splu_spd(M_reg_csc)
        except RuntimeError:
            tr_m = float(np.sum(diag_m))
            tr_k = float(np.sum(K_csc.diagonal()))
            eps_k = max(1e-12 * tr_m / max(tr_k, 1e-30), 1e-12)
            M_reg_csc = M_csc + eps_k * K_csc
            lu_M = _splu_spd(M_reg_csc)

        r0 = f_np[0] - (am * (M_csr @ v_n) + bk * (K_csr @ v_n)) - (K_csr @ u_n)
        a_n = np.asarray(lu_M.solve(r0), dtype=np.float64)

        K_hat_csc = (1.0 + bk * c1) * K_csc + (c0 + am * c1) * M_csc
        lu_K_hat = _splu_spd(K_hat_csc)

        u_hist = np.empty((n_steps, n_free), dtype=np.float64)
        v_hist = np.empty((n_steps, n_free), dtype=np.float64)
        a_hist = np.empty((n_steps, n_free), dtype=np.float64)
        u_hist[0] = u_n
        v_hist[0] = v_n
        a_hist[0] = a_n

        ca_u = c0 + am * c1
        ca_v = c2 + am * c4
        ca_a = c3 + am * c5
        cb_u = bk * c1
        cb_v = bk * c4
        cb_a = bk * c5

        for t_idx in range(1, n_steps):
            p_m = ca_u * u_n + ca_v * v_n + ca_a * a_n
            p_k = cb_u * u_n + cb_v * v_n + cb_a * a_n
            rhs = f_np[t_idx] + (M_csr @ p_m) + (K_csr @ p_k)
            u_next = np.asarray(lu_K_hat.solve(rhs), dtype=np.float64)
            a_next = c0 * (u_next - u_n) - c2 * v_n - c3 * a_n
            v_next = v_n + c6 * a_n + c7 * a_next
            u_hist[t_idx] = u_next
            v_hist[t_idx] = v_next
            a_hist[t_idx] = a_next
            u_n, v_n, a_n = u_next, v_next, a_next

        tok = _store_lu_factor((lu_K_hat, lu_M, K_csr, M_csr))
        return u_hist, v_hist, a_hist, np.float64(eps_k), tok

    out_types = (
        jax.ShapeDtypeStruct((n_steps, n_free), f_free.dtype),
        jax.ShapeDtypeStruct((n_steps, n_free), f_free.dtype),
        jax.ShapeDtypeStruct((n_steps, n_free), f_free.dtype),
        jax.ShapeDtypeStruct((), f_free.dtype),
        jax.ShapeDtypeStruct((), jnp.int64),
    )
    return jax.pure_callback(
        fwd_cb,
        out_types,
        K_uu.data,
        K_uu.indices,
        M_uu.data,
        M_uu.indices,
        f_free,
        alpha_m,
        beta_k,
        u0,
        v0,
        vmap_method="sequential",
    )


@partial(jax.custom_vjp, nondiff_argnums=(3, 8, 9, 10))
def _newmark_solve_free_impl(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    f_free: jnp.ndarray,
    dt: float,
    alpha_m: jnp.ndarray,
    beta_k: jnp.ndarray,
    u0: jnp.ndarray,
    v0: jnp.ndarray,
    beta: float,
    gamma: float,
    which_solver: str,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    if which_solver == "dense":
        u_all, v_all, a_all, _, _ = _newmark_dense_primal(
            K_uu, M_uu, f_free, dt, alpha_m, beta_k, u0, v0, beta, gamma
        )
        return u_all, v_all, a_all
    if which_solver == "sparse":
        u_all, v_all, a_all, _, _ = _newmark_sparse_primal(
            K_uu, M_uu, f_free, dt, alpha_m, beta_k, u0, v0, beta, gamma
        )
        return u_all, v_all, a_all
    raise ValueError(f"Unknown transient solver '{which_solver}'. Expected 'sparse' or 'dense'.")


def _newmark_solve_free_fwd(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    f_free: jnp.ndarray,
    dt: float,
    alpha_m: jnp.ndarray,
    beta_k: jnp.ndarray,
    u0: jnp.ndarray,
    v0: jnp.ndarray,
    beta: float,
    gamma: float,
    which_solver: str,
):
    if which_solver == "dense":
        u_all, v_all, a_all, eps_k, tok = _newmark_dense_primal(
            K_uu, M_uu, f_free, dt, alpha_m, beta_k, u0, v0, beta, gamma
        )
    elif which_solver == "sparse":
        u_all, v_all, a_all, eps_k, tok = _newmark_sparse_primal(
            K_uu, M_uu, f_free, dt, alpha_m, beta_k, u0, v0, beta, gamma
        )
    else:
        raise ValueError(f"Unknown transient solver '{which_solver}'. Expected 'sparse' or 'dense'.")
    res = (K_uu, M_uu, alpha_m, beta_k, u_all, v_all, a_all, eps_k, tok)
    return (u_all, v_all, a_all), res


def _newmark_solve_free_bwd(dt: float, beta: float, gamma: float, which_solver: str, res, g):
    K_uu, M_uu, alpha_m, beta_k, u_all, v_all, a_all, eps_k, tok = res
    u_bar, v_bar, a_bar = g
    c0, c1, c2, c3, c4, c5, c6, c7 = _newmark_constants(dt, beta, gamma)
    n_steps, n_free = u_all.shape

    if which_solver == "dense":
        Kr, Kc = K_uu.indices[:, 0], K_uu.indices[:, 1]
        Mr, Mc = M_uu.indices[:, 0], M_uu.indices[:, 1]
        K_d = jnp.zeros((n_free, n_free), dtype=K_uu.data.dtype).at[Kr, Kc].add(K_uu.data)
        M_d = jnp.zeros((n_free, n_free), dtype=M_uu.data.dtype).at[Mr, Mc].add(M_uu.data)
        M_reg = M_d + eps_k * K_d

        if n_steps == 1:
            g_u_0, g_v_0, g_a_0 = u_bar[0], v_bar[0], a_bar[0]
            lam_0 = jnp.linalg.solve(M_reg.T, g_a_0)
            lam_all = lam_0[None, :]
        else:
            K_hat = (1.0 + beta_k * c1) * K_d + (c0 + alpha_m * c1) * M_d
            lu_piv = jax.scipy.linalg.lu_factor(K_hat)

            def bwd_step(carry, bars_prev):
                g_u_m, g_v_m, g_a_m = carry
                u_bar_n, v_bar_n, a_bar_n = bars_prev
                mu_v = g_v_m
                mu_a = g_a_m + c7 * mu_v
                g_u_tilde = g_u_m + c0 * mu_a
                lam_m = jax.scipy.linalg.lu_solve(lu_piv, g_u_tilde, trans=1)
                q_m = M_d.T @ lam_m
                q_k = K_d.T @ lam_m
                g_u_n = u_bar_n - c0 * mu_a + (c0 + alpha_m * c1) * q_m + beta_k * c1 * q_k
                g_v_n = v_bar_n + mu_v - c2 * mu_a + (c2 + alpha_m * c4) * q_m + beta_k * c4 * q_k
                g_a_n = a_bar_n + c6 * mu_v - c3 * mu_a + (c3 + alpha_m * c5) * q_m + beta_k * c5 * q_k
                return (g_u_n, g_v_n, g_a_n), lam_m

            init_carry = (u_bar[-1], v_bar[-1], a_bar[-1])
            rev_bars = (u_bar[:-1][::-1], v_bar[:-1][::-1], a_bar[:-1][::-1])
            (g_u_0, g_v_0, g_a_0), lam_rev = jax.lax.scan(bwd_step, init_carry, rev_bars)
            lam_0 = jnp.linalg.solve(M_reg.T, g_a_0)
            lam_all = jnp.concatenate([lam_0[None, :], lam_rev[::-1]], axis=0)
    else:
        def bwd_cb(token_val, k_data, k_idx, m_data, m_idx, am_val, bk_val, eps_val, ub_arr, vb_arr, ab_arr):
            am = float(np.asarray(am_val))
            bk = float(np.asarray(bk_val))
            ek = float(np.asarray(eps_val))
            cached = _get_lu_factor(int(np.asarray(token_val)))
            if cached is not None:
                lu_K_hat, lu_M, K_csr, M_csr = cached
                K_T_csr = K_csr.T.tocsr()
                M_T_csr = M_csr.T.tocsr()
            else:
                ki = np.asarray(k_idx)
                mi = np.asarray(m_idx)
                K_csc = scipy_csc_matrix((np.asarray(k_data), (ki[:, 0], ki[:, 1])), shape=(n_free, n_free))
                M_csc = scipy_csc_matrix((np.asarray(m_data), (mi[:, 0], mi[:, 1])), shape=(n_free, n_free))
                lu_M = _splu_spd(M_csc + ek * K_csc)
                lu_K_hat = _splu_spd((1.0 + bk * c1) * K_csc + (c0 + am * c1) * M_csc)
                K_T_csr = K_csc.T.tocsr()
                M_T_csr = M_csc.T.tocsr()

            ub = np.asarray(ub_arr, dtype=np.float64)
            vb = np.asarray(vb_arr, dtype=np.float64)
            ab = np.asarray(ab_arr, dtype=np.float64)

            lam_np = np.empty((n_steps, n_free), dtype=np.float64)
            g_u = ub[-1].copy()
            g_v = vb[-1].copy()
            g_a = ab[-1].copy()

            ca_u = c0 + am * c1
            ca_v = c2 + am * c4
            ca_a = c3 + am * c5
            cb_u = bk * c1
            cb_v = bk * c4
            cb_a = bk * c5

            for m_idx in range(n_steps - 1, 0, -1):
                mu_v = g_v
                mu_a = g_a + c7 * mu_v
                g_u_tilde = g_u + c0 * mu_a
                lam_m = np.asarray(lu_K_hat.solve(g_u_tilde, trans="T"), dtype=np.float64)
                lam_np[m_idx] = lam_m
                q_m = M_T_csr @ lam_m
                q_k = K_T_csr @ lam_m
                n_idx = m_idx - 1
                g_u = ub[n_idx] - c0 * mu_a + ca_u * q_m + cb_u * q_k
                g_v = vb[n_idx] + mu_v - c2 * mu_a + ca_v * q_m + cb_v * q_k
                g_a = ab[n_idx] + c6 * mu_v - c3 * mu_a + ca_a * q_m + cb_a * q_k

            lam_0 = np.asarray(lu_M.solve(g_a, trans="T"), dtype=np.float64)
            lam_np[0] = lam_0
            return lam_np, g_u, g_v

        out_bwd_types = (
            jax.ShapeDtypeStruct((n_steps, n_free), u_all.dtype),
            jax.ShapeDtypeStruct((n_free,), u_all.dtype),
            jax.ShapeDtypeStruct((n_free,), u_all.dtype),
        )
        lam_all, g_u_0, g_v_0 = jax.pure_callback(
            bwd_cb,
            out_bwd_types,
            tok,
            K_uu.data,
            K_uu.indices,
            M_uu.data,
            M_uu.indices,
            alpha_m,
            beta_k,
            eps_k,
            u_bar,
            v_bar,
            a_bar,
            vmap_method="sequential",
        )
        lam_0 = lam_all[0]

    Kr, Kc = K_uu.indices[:, 0], K_uu.indices[:, 1]
    Mr, Mc = M_uu.indices[:, 0], M_uu.indices[:, 1]

    grad_K_data = _contract_time_bcoo(lam_all, u_all + beta_k * v_all, Kr, Kc) - eps_k * (
        lam_0[Kr] * a_all[0, Kc]
    )
    grad_M_data = _contract_time_bcoo(lam_all, a_all + alpha_m * v_all, Mr, Mc)

    Mv_all = jax.vmap(lambda vt: assemblemodel.sparse_matvec(M_uu, vt))(v_all)
    Kv_all = jax.vmap(lambda vt: assemblemodel.sparse_matvec(K_uu, vt))(v_all)
    grad_alpha = -jnp.sum(lam_all * Mv_all)
    grad_beta = -jnp.sum(lam_all * Kv_all)

    grad_f = lam_all
    Kt_lam0 = _sparse_matvec_t(K_uu, lam_0)
    Mt_lam0 = _sparse_matvec_t(M_uu, lam_0)
    grad_u0 = g_u_0 - Kt_lam0
    grad_v0 = g_v_0 - (alpha_m * Mt_lam0 + beta_k * Kt_lam0)

    return (
        _wrap_bcoo_cotangent(K_uu, grad_K_data),
        _wrap_bcoo_cotangent(M_uu, grad_M_data),
        grad_f,
        grad_alpha,
        grad_beta,
        grad_u0,
        grad_v0,
    )


_newmark_solve_free_impl.defvjp(_newmark_solve_free_fwd, _newmark_solve_free_bwd)


def newmark_solve_free(
    K_uu: sparse.BCOO,
    M_uu: sparse.BCOO,
    f_free: jnp.ndarray,
    dt: float,
    alpha_m: Union[float, jnp.ndarray] = 0.0,
    beta_k: Union[float, jnp.ndarray] = 0.0,
    u0: Optional[jnp.ndarray] = None,
    v0: Optional[jnp.ndarray] = None,
    beta: float = 0.25,
    gamma: float = 0.5,
    which_solver: str = "sparse",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Differentiable implicit Newmark-beta transient solver on free DOFs:
        `M_uu a(t) + (alpha_m M_uu + beta_k K_uu) v(t) + K_uu u(t) = f_free(t)`.

    Factorizes the effective dynamic stiffness `K_hat` once and reuses it across all `n_steps`
    forward and adjoint steps.
    """
    f_arr = jnp.asarray(f_free, dtype=K_uu.data.dtype)
    if f_arr.ndim != 2:
        raise ValueError(f"f_free must have shape (n_steps, n_free), got {f_arr.shape}.")
    n_steps, n_free = f_arr.shape
    if n_free != K_uu.shape[0]:
        raise ValueError(f"f_free second dim {n_free} != K_uu size {K_uu.shape[0]}.")
    if n_steps == 0 or n_free == 0:
        empty = jnp.zeros((n_steps, n_free), dtype=f_arr.dtype)
        return empty, empty, empty

    u0_arr = jnp.zeros((n_free,), dtype=f_arr.dtype) if u0 is None else jnp.asarray(u0, dtype=f_arr.dtype)
    v0_arr = jnp.zeros((n_free,), dtype=f_arr.dtype) if v0 is None else jnp.asarray(v0, dtype=f_arr.dtype)
    am_arr = jnp.asarray(alpha_m, dtype=f_arr.dtype)
    bk_arr = jnp.asarray(beta_k, dtype=f_arr.dtype)
    return _newmark_solve_free_impl(
        K_uu,
        M_uu,
        f_arr,
        float(dt),
        am_arr,
        bk_arr,
        u0_arr,
        v0_arr,
        float(beta),
        float(gamma),
        which_solver,
    )


# ---------------------------------------------------------------------------
# High-Level Stateless PyTree Dynamics APIs (`FEMesh`, `FEParams`)
# ---------------------------------------------------------------------------

def modal_solve(
    mesh: FEMesh,
    params: FEParams,
    n_modes: int = 6,
    mass_type: str = "consistent",
    which_solver: str = "sparse",
) -> ModalResult:
    """
    Compute the lowest `n_modes` natural frequencies, periods, and M-orthonormal mode shapes
    for `(mesh, params)`. Fully differentiable via `jax.grad` / `jax.value_and_grad`.
    """
    K_bcoo = functional.assemble_k(mesh, params)
    M_bcoo = functional.assemble_m(mesh, params, mass_type=mass_type)
    K_uu = assemblemodel.partition_matrix(K_bcoo, mesh.unknown_id, mesh.dof_to_free)
    M_uu = assemblemodel.partition_matrix(M_bcoo, mesh.unknown_id, mesh.dof_to_free)

    omegas_sq, modes_free = modal_solve_free(K_uu, M_uu, n_modes=n_modes, which_solver=which_solver)
    omegas = jnp.sqrt(jnp.maximum(omegas_sq, 0.0))
    frequencies_hz = omegas / (2.0 * jnp.pi)
    periods = (2.0 * jnp.pi) / jnp.maximum(omegas, 1e-30)

    modes_full = jnp.zeros((mesh.ndof, int(n_modes)), dtype=modes_free.dtype)
    if mesh.unknown_id.shape[0] > 0:
        modes_full = modes_full.at[mesh.unknown_id, :].set(modes_free)

    return ModalResult(
        omegas_sq=omegas_sq,
        omegas=omegas,
        frequencies_hz=frequencies_hz,
        periods=periods,
        modes_free=modes_free,
        modes=modes_full,
    )


def modal_participation(
    mesh: FEMesh,
    params: FEParams,
    modal_res: ModalResult,
    mass_type: str = "consistent",
) -> Dict[str, jnp.ndarray]:
    """
    Compute 3D seismic modal participation factors `Gamma_k` (`(n_modes, 3)`), effective modal
    masses `M_eff` (`(n_modes, 3)`), total translational mass `(3,)`, and mass participation ratios.
    """
    M_bcoo = functional.assemble_m(mesh, params, mass_type=mass_type)
    gamma_mat = assemblemodel.seismic_influence_matrix(mesh.ndof, dtype=params.crds.dtype)
    # M @ Gamma captures both free-DOF and consistent-mass boundary coupling M_uk Gamma_k
    M_gamma = jax.vmap(lambda col: assemblemodel.sparse_matvec(M_bcoo, col), in_axes=1, out_axes=1)(gamma_mat)
    total_trans_mass = jnp.sum(gamma_mat * M_gamma, axis=0)  # (3,)
    M_gamma_u = M_gamma[mesh.unknown_id, :]  # (n_free, 3)

    # Since modes_free are M_uu-orthonormal, participation factor is Phi^T (M Gamma)_u
    participation_factors = modal_res.modes_free.T @ M_gamma_u  # (n_modes, 3)
    effective_masses = participation_factors ** 2  # (n_modes, 3)
    mass_ratios = effective_masses / jnp.maximum(total_trans_mass[None, :], 1e-30)
    cumulative_ratios = jnp.cumsum(mass_ratios, axis=0)

    return {
        "participation_factors": participation_factors,
        "effective_masses": effective_masses,
        "total_translational_mass": total_trans_mass,
        "mass_ratios": mass_ratios,
        "cumulative_mass_ratios": cumulative_ratios,
    }


def _normalize_ground_accel(ground_accel: jnp.ndarray, dtype) -> jnp.ndarray:
    ag = jnp.asarray(ground_accel, dtype=dtype)
    if ag.ndim == 2 and ag.shape[1] == 3:
        return ag
    raise ValueError(
        f"ground_accel must have shape (n_steps, 3) for [ag_x, ag_y, ag_z], got {ag.shape}."
    )


def seismic_loads(
    mesh: FEMesh,
    params: FEParams,
    ground_accel: jnp.ndarray,
    mass_type: str = "consistent",
) -> jnp.ndarray:
    """
    Assemble effective seismic inertial force history `f_seismic(t) = -(M @ Gamma) @ a_g(t)`
    of shape `(n_steps, ndof)` for uniform 3D ground acceleration `ground_accel` of shape `(n_steps, 3)`.
    Exact for both consistent and lumped mass matrices and differentiable wrt geometry, properties,
    densities, and `ground_accel`.
    """
    ag = _normalize_ground_accel(ground_accel, params.crds.dtype)
    M_bcoo = functional.assemble_m(mesh, params, mass_type=mass_type)
    gamma_mat = assemblemodel.seismic_influence_matrix(mesh.ndof, dtype=params.crds.dtype)
    M_gamma = jax.vmap(lambda col: assemblemodel.sparse_matvec(M_bcoo, col), in_axes=1, out_axes=1)(gamma_mat)
    return -(ag @ M_gamma.T)  # (n_steps, ndof)


def _prepare_dynamic_loads_and_ag(
    mesh: FEMesh,
    params: FEParams,
    f_t: Optional[jnp.ndarray],
    ground_accel: Optional[jnp.ndarray],
    mass_type: str,
) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    if f_t is None and ground_accel is None:
        raise ValueError("At least one of `f_t` or `ground_accel` must be provided.")

    dtype = params.crds.dtype
    ag_norm = None if ground_accel is None else _normalize_ground_accel(ground_accel, dtype)

    if f_t is not None:
        f_arr = jnp.asarray(f_t, dtype=dtype)
        if f_arr.ndim != 2 or f_arr.shape[1] != mesh.ndof:
            raise ValueError(f"f_t must have shape (n_steps, {mesh.ndof}), got {f_arr.shape}.")
    else:
        f_arr = jnp.zeros((ag_norm.shape[0], mesh.ndof), dtype=dtype)

    if ag_norm is not None:
        if ag_norm.shape[0] != f_arr.shape[0]:
            raise ValueError(
                f"ground_accel length {ag_norm.shape[0]} != f_t length {f_arr.shape[0]}."
            )
        f_arr = f_arr + seismic_loads(mesh, params, ag_norm, mass_type=mass_type)

    return f_arr, ag_norm


def _reconstruct_transient_result(
    mesh: FEMesh,
    dt: float,
    u_free: jnp.ndarray,
    v_free: jnp.ndarray,
    a_free: jnp.ndarray,
    ag_norm: Optional[jnp.ndarray],
) -> TransientResult:
    n_steps = u_free.shape[0]
    t_vec = jnp.arange(n_steps, dtype=u_free.dtype) * float(dt)

    def to_full(vec_t):
        return assemblemodel.reconstruct_u(vec_t, mesh.ndof, mesh.unknown_id, mesh.known_id)

    u_full = jax.vmap(to_full)(u_free)
    v_full = jax.vmap(to_full)(v_free)
    a_full = jax.vmap(to_full)(a_free)

    if ag_norm is not None:
        gamma_mat = assemblemodel.seismic_influence_matrix(mesh.ndof, dtype=u_free.dtype)
        a_abs = a_full + (ag_norm @ gamma_mat.T)
    else:
        a_abs = a_full

    return TransientResult(t=t_vec, u=u_full, v=v_full, a=a_full, a_abs=a_abs)


def newmark_solve(
    mesh: FEMesh,
    params: FEParams,
    dt: float,
    f_t: Optional[jnp.ndarray] = None,
    ground_accel: Optional[jnp.ndarray] = None,
    alpha_m: Union[float, jnp.ndarray] = 0.0,
    beta_k: Union[float, jnp.ndarray] = 0.0,
    u0: Optional[jnp.ndarray] = None,
    v0: Optional[jnp.ndarray] = None,
    mass_type: str = "consistent",
    beta: float = 0.25,
    gamma: float = 0.5,
    which_solver: str = "sparse",
) -> TransientResult:
    """
    High-level differentiable Newmark-beta transient dynamic solver for `(mesh, params)`.

    Accepts external nodal load history `f_t` (`(n_steps, ndof)`), 3D earthquake base
    acceleration `ground_accel` (`(n_steps, 3)`), or both simultaneously. Initial conditions
    `u0` and `v0` may be passed in either full `(ndof,)` or free `(n_free,)` coordinates.
    """
    f_full, ag_norm = _prepare_dynamic_loads_and_ag(mesh, params, f_t, ground_accel, mass_type)
    K_bcoo = functional.assemble_k(mesh, params)
    M_bcoo = functional.assemble_m(mesh, params, mass_type=mass_type)
    K_uu = assemblemodel.partition_matrix(K_bcoo, mesh.unknown_id, mesh.dof_to_free)
    M_uu = assemblemodel.partition_matrix(M_bcoo, mesh.unknown_id, mesh.dof_to_free)

    f_free = f_full[:, mesh.unknown_id]
    n_free = int(mesh.unknown_id.shape[0])

    def _slice_ic(ic):
        if ic is None:
            return None
        arr = jnp.asarray(ic, dtype=params.crds.dtype)
        if arr.shape == (mesh.ndof,):
            return arr[mesh.unknown_id]
        if arr.shape == (n_free,):
            return arr
        raise ValueError(f"Initial condition shape {arr.shape} must be ({mesh.ndof},) or ({n_free},).")

    u0_free = _slice_ic(u0)
    v0_free = _slice_ic(v0)

    u_free, v_free, a_free = newmark_solve_free(
        K_uu,
        M_uu,
        f_free,
        dt=dt,
        alpha_m=alpha_m,
        beta_k=beta_k,
        u0=u0_free,
        v0=v0_free,
        beta=beta,
        gamma=gamma,
        which_solver=which_solver,
    )
    return _reconstruct_transient_result(mesh, dt, u_free, v_free, a_free, ag_norm)


def modal_transient_solve(
    mesh: FEMesh,
    params: FEParams,
    dt: float,
    f_t: Optional[jnp.ndarray] = None,
    ground_accel: Optional[jnp.ndarray] = None,
    n_modes: int = 12,
    modal_damping: Union[float, jnp.ndarray] = 0.05,
    alpha_m: Optional[Union[float, jnp.ndarray]] = None,
    beta_k: Optional[Union[float, jnp.ndarray]] = None,
    u0: Optional[jnp.ndarray] = None,
    v0: Optional[jnp.ndarray] = None,
    mass_type: str = "consistent",
    beta: float = 0.25,
    gamma: float = 0.5,
    which_solver: str = "sparse",
) -> TransientResult:
    """
    Differentiable modal-superposition transient solver projecting the equations of motion
    onto the lowest `n_modes` M-orthonormal modes:
        `q_dd_k + 2 * zeta_k * omega_k * q_d_k + omega_k^2 * q_k = phi_k^T f_u(t)`.

    If `alpha_m` or `beta_k` is provided, modal damping ratios are derived from Rayleigh damping
    `zeta_k = 0.5 * (alpha_m / omega_k + beta_k * omega_k)`; otherwise `modal_damping` (scalar or
    `(n_modes,)` vector) is used directly.
    """
    f_full, ag_norm = _prepare_dynamic_loads_and_ag(mesh, params, f_t, ground_accel, mass_type)
    modal_res = modal_solve(
        mesh, params, n_modes=n_modes, mass_type=mass_type, which_solver=which_solver
    )
    omegas_sq = modal_res.omegas_sq
    omegas = modal_res.omegas
    Phi = modal_res.modes_free  # (n_free, m)
    n_free, m = Phi.shape

    if alpha_m is not None or beta_k is not None:
        am = 0.0 if alpha_m is None else jnp.asarray(alpha_m, dtype=params.crds.dtype)
        bk = 0.0 if beta_k is None else jnp.asarray(beta_k, dtype=params.crds.dtype)
        zetas = 0.5 * (am / jnp.maximum(omegas, 1e-30) + bk * omegas)
    else:
        z_arr = jnp.asarray(modal_damping, dtype=params.crds.dtype)
        zetas = jnp.broadcast_to(z_arr, (m,))

    f_free = f_full[:, mesh.unknown_id]
    f_modal = f_free @ Phi  # (n_steps, m)

    if u0 is None and v0 is None:
        q0 = jnp.zeros((m,), dtype=params.crds.dtype)
        qd0 = jnp.zeros((m,), dtype=params.crds.dtype)
    else:
        M_bcoo = functional.assemble_m(mesh, params, mass_type=mass_type)
        M_uu = assemblemodel.partition_matrix(M_bcoo, mesh.unknown_id, mesh.dof_to_free)
        u0_arr = (
            jnp.zeros((n_free,), dtype=params.crds.dtype)
            if u0 is None
            else (jnp.asarray(u0)[mesh.unknown_id] if jnp.asarray(u0).shape == (mesh.ndof,) else jnp.asarray(u0))
        )
        v0_arr = (
            jnp.zeros((n_free,), dtype=params.crds.dtype)
            if v0 is None
            else (jnp.asarray(v0)[mesh.unknown_id] if jnp.asarray(v0).shape == (mesh.ndof,) else jnp.asarray(v0))
        )
        q0 = Phi.T @ assemblemodel.sparse_matvec(M_uu, u0_arr)
        qd0 = Phi.T @ assemblemodel.sparse_matvec(M_uu, v0_arr)

    c_modal = 2.0 * zetas * omegas
    qdd0 = f_modal[0] - c_modal * qd0 - omegas_sq * q0

    if f_modal.shape[0] == 1:
        q_all = q0[None, :]
        qd_all = qd0[None, :]
        qdd_all = qdd0[None, :]
    else:
        c0, c1, c2, c3, c4, c5, c6, c7 = _newmark_constants(float(dt), float(beta), float(gamma))
        k_hat_modal = omegas_sq + c1 * c_modal + c0  # diagonal (m,)!

        def step_modal(carry, fm_next):
            q_n, qd_n, qdd_n = carry
            rhs = (
                fm_next
                + (c0 * q_n + c2 * qd_n + c3 * qdd_n)
                + c_modal * (c1 * q_n + c4 * qd_n + c5 * qdd_n)
            )
            q_next = rhs / k_hat_modal
            qdd_next = c0 * (q_next - q_n) - c2 * qd_n - c3 * qdd_n
            qd_next = qd_n + c6 * qdd_n + c7 * qdd_next
            return (q_next, qd_next, qdd_next), (q_next, qd_next, qdd_next)

        _, (q_rest, qd_rest, qdd_rest) = jax.lax.scan(step_modal, (q0, qd0, qdd0), f_modal[1:])
        q_all = jnp.concatenate([q0[None, :], q_rest], axis=0)
        qd_all = jnp.concatenate([qd0[None, :], qd_rest], axis=0)
        qdd_all = jnp.concatenate([qdd0[None, :], qdd_rest], axis=0)

    u_free = q_all @ Phi.T
    v_free = qd_all @ Phi.T
    a_free = qdd_all @ Phi.T
    return _reconstruct_transient_result(mesh, dt, u_free, v_free, a_free, ag_norm)
