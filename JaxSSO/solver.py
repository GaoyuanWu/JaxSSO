'''
This modules take 'model' object as input and solve the linear system Ax=b ([K]{u}={f}).



            
There are multiple choices for solving linear system Ax=b from Jax.

*Dense solver:
    1. jnp.linalg.solve (fully developed)
*Sparse solver:
    1. jax.experimental.sparse.linalg.spsolve
        It is sparse-direct solver, not iterative.
        However, it is still under developement so it does not support all functionalities (such as AD)
    2.  TODO: jax.scipy.sparse.linalg.bicgstab/cg/gmres
        It is sparse-iterative solver. Performance needs tuning parameters.
        It is fully developed by Jax.
        Used by Jax-FEM: https://github.com/tianjuxue/jax-am/blob/main/jax_am/fem/solver.py

*Disscussion on the CUDA GPU backend
CPU sparse solve may be faster than GPU. From Jax-FDM:https://github.com/arpastrana/jax_fdm/blob/main/src/jax_fdm/equilibrium/sparse.py

'''
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from jax import vmap,jit
from jax.experimental import sparse

from collections import OrderedDict
from functools import partial
import threading

from scipy.sparse.linalg import spsolve as spsolve_scipy, splu as splu_scipy
from scipy.sparse import csr_matrix as scipy_csr_matrix, csc_matrix as scipy_csc_matrix

#------------------------------------------
# Helper functions
#------------------------------------------
@partial(jit,static_argnums=(2,))
def convert_BCOO_to_CSR(bcoo_matrix,nse,ndof_aug):
    '''
    Convert matrix in BCOO format to jax.experimental.sparse.CSR,
    with the help of vmap.
    '''

    data = bcoo_matrix.data
    row_indices = bcoo_matrix.indices[:,0]
    col_indices = bcoo_matrix.indices[:,1]


    coo_sorted_indices = jnp.argsort(row_indices,kind='stable') # sorted indices of arrays, using rows as references
    row_indices_sorted = jnp.take(row_indices,coo_sorted_indices) #sorted rows
    col_indices_sorted = jnp.take(col_indices,coo_sorted_indices) #sorted cols
    data_sorted = jnp.take(data,coo_sorted_indices) #sorted datas

    def find_indptr_i(arr,i):
        return jnp.nonzero(arr==i,size=1)[0][0]
    

    finding_arr = jnp.arange(ndof_aug,dtype=jnp.int32) #find the first occurence of [0,1,...,ndof-1] 
    indptr_incom = vmap(find_indptr_i,in_axes=(None,0))(row_indices_sorted,finding_arr)
    indptr = jnp.append(indptr_incom,nse)
    indptr = indptr.astype('int32')
    col_indices_sorted = col_indices_sorted.astype('int32')

    return sparse.CSR((data_sorted,col_indices_sorted,indptr),
               shape=(ndof_aug,ndof_aug))

#------------------------------------------
# Solvers: dense & direct
#------------------------------------------

def jax_dense_solve(K_aug,f_aug):
    '''
    Direct dense solving of Ax=b using jnp.linalg.solve

    Parameters:
    K_aug:
        jax.experimental.BCOO format of the augmented stiffness matrix
    
    f_aug:
        ndarray, RHS of the (augmented) linear system

    Returns:
    u:
        1darray of the discplacement vector corresponding to the dofs of the system
    '''
    #Solving FEA, entended dimension

    
    return jnp.linalg.solve(K_aug.todense(), f_aug)

#------------------------------------------
# Solvers: sparse & direct from jax, GPU friendly
#------------------------------------------

# Customized vjp coz using the adjoint method, coz jax doesn't yet supported AD for 
# jax.experiment.sparse.linalg.spsolve

@jax.custom_vjp
def jax_sparse_solve(K_aug, f_aug):
    '''

    Direct sparse solving of Ax=b using the experimental module of jax.
    jax.experimental.sparse.linalg.spsolve.
    Support GPU.
    Need to define custom 'vjp' to enable the auto-diff functionality.

    Parameters:
    K_aug:
        jax.experimental.BCOO format of the augmented stiffness matrix
    
    f_aug:
        ndarray, RHS of the (augmented) linear system

        
    Returns:
    u:
        1darray of the discplacement vector corresponding to the dofs of the system, augmented.
    '''
    K_aug_bcsr = sparse.BCSR.from_bcoo(K_aug) #Convert to BCSR
    return sparse.linalg.spsolve(K_aug_bcsr.data,K_aug_bcsr.indices,K_aug_bcsr.indptr,f_aug)


def jax_sparse_solve_fwd(K_aug, f_aug):
    """
    Forward pass of jax_sparse_solve.
    """
    u_aug = jax_sparse_solve(K_aug, f_aug)


    return u_aug, (u_aug, K_aug, f_aug)


def jax_sparse_solve_bwd(res, g):
    """
    Backward pass of jax_sparse_solve.

    "g" is the partial derivative with respect to "u_aug", i.e., the primal output of the function "jax_sparse_solve"
    "lambda" is the langrangian multiplier, also the solution to the adjoint equation. We solve the adjoint eq. for lambda.
    Linear system: f(K,f)= Ku-f=0
    vjp= -lambda.T * partial_f/partial_params, where params are (K,f)
    To calculate this vjp, simply call jax.vjp for f(K,f) @ primal = (K,f) and tangent = lambda
    
    """
    u_aug, K_aug, f_aug = res

    # Solve adjoint system for lambda
    # A.T @ lambda = g
    lam = jax_sparse_solve(K_aug.T, g)
    #lam = jax_dense_solve(K_aug.T, g) #see if the "batch for spsolve" error dissappears. It did, but raised other errors (pytree structure not match of input and output)

    # the implicit constraint function for implicit differentiation
    def f_Ax_b(params):
        K_aug, f_aug = params
        return -1*(K_aug@u_aug - f_aug)

    params = (K_aug, f_aug)

    # Call vjp of residual_fn to compute gradient wrt params
    f_primal,vjp_f = jax.vjp(f_Ax_b, params) #Get the function vjp for f_Ax_b @ (K_aug, f_aug)

    return vjp_f(lam)[0] #Call it @ lamdba, index [0] is nothing but matching the pytree structure, as vjp_f(lam) returns (res,)

jax_sparse_solve.defvjp(jax_sparse_solve_fwd, jax_sparse_solve_bwd) #Register vjp for backward mode AD

#------------------------------------------
# Solvers: sparse & direct from scipy
#------------------------------------------

# Customized vjp coz using the adjoint method, coz scipy doesn't supported AD

@jax.custom_vjp
def sci_sparse_solve(K_aug, f_aug):
    '''
    Direct sparse solving of Ax=b using pure scipy.
    scipy.sparse.linalg.spsolve.
    Support CPU (via host callback) and composes with vmap via sequential batching.
    Need to define custom 'vjp' to enable the auto-diff functionality.

    Parameters:
    K_aug:
        jax.experimental.BCOO format of the augmented stiffness matrix
    
    f_aug:
        ndarray, RHS of the (augmented) linear system
        
    Returns:
    u:
        1darray of the discplacement vector corresponding to the dofs of the system, augmented.
    '''
    K_aug_nrow, K_aug_ncol = K_aug.shape

    def callback(data, indices, indptr, _b):
        _A = scipy_csr_matrix((np.asarray(data), np.asarray(indices), np.asarray(indptr)), shape=(K_aug_nrow, K_aug_ncol))
        sol = spsolve_scipy(_A, np.asarray(_b))
        return np.asarray(sol, dtype=np.asarray(_b).dtype)

    K_aug_bcsr = sparse.BCSR.from_bcoo(K_aug) #Convert to BCSR
    result_shape = jax.ShapeDtypeStruct(f_aug.shape, f_aug.dtype)
    u = jax.pure_callback(
        callback,
        result_shape,
        K_aug_bcsr.data,
        K_aug_bcsr.indices,
        K_aug_bcsr.indptr,
        f_aug,
        vmap_method="sequential",
    )
    return u

def sci_sparse_solve_fwd(K_aug, f_aug):
    """
    Forward pass of sci_sparse_solve.
    """
    u_aug = sci_sparse_solve(K_aug, f_aug)

    return u_aug, (u_aug, K_aug, f_aug)


def sci_sparse_solve_bwd(res, g):
    """
    Backward pass of jax_sparse_solve.

    "g" is the partial derivative with respect to "u_aug", i.e., the primal output of the function "jax_sparse_solve"
    "lambda" is the langrangian multiplier, also the solution to the adjoint equation. We solve the adjoint eq. for lambda.
    Linear system: f(K,f)= Ku-f=0
    vjp= -lambda.T * partial_f/partial_params, where params are (K,f)
    To calculate this vjp, simply call jax.vjp for f(K,f) @ primal = (K,f) and tangent = lambda
    
    """
    u_aug, K_aug, f_aug = res

    # Solve adjoint system for lambda
    # A.T @ lambda = g
    lam = sci_sparse_solve(K_aug.T, g)

     # the implicit constraint function for implicit differentiation
    def f_Ax_b(params):
        K_aug, f_aug = params
        return -1*(K_aug@u_aug - f_aug)

    params = (K_aug, f_aug)

    # Call vjp of residual_fn to compute gradient wrt params
    f_primal,vjp_f = jax.vjp(f_Ax_b, params) #Get the function vjp for f_Ax_b @ (K_aug, f_aug)

    return vjp_f(lam)[0] #Call it @ lamdba

sci_sparse_solve.defvjp(sci_sparse_solve_fwd, sci_sparse_solve_bwd) #Register vjp for backward mode AD


#------------------------------------------
# Partitioned SPD Solvers (K_uu u_u = b_u)
#------------------------------------------

_LU_CACHE = OrderedDict()
_LU_LOCK = threading.Lock()
_LU_NEXT_TOKEN = 0
_LU_CACHE_MAXSIZE = 32


def _store_lu_factor(lu_obj) -> np.int64:
    """Store a SciPy SuperLU factorization in a bounded LRU cache and return an int64 lookup token."""
    global _LU_NEXT_TOKEN
    with _LU_LOCK:
        _LU_NEXT_TOKEN += 1
        tok = _LU_NEXT_TOKEN
        _LU_CACHE[tok] = lu_obj
        while len(_LU_CACHE) > _LU_CACHE_MAXSIZE:
            _LU_CACHE.popitem(last=False)
    return np.int64(tok)


def _get_lu_factor(tok: int):
    """Retrieve a cached SuperLU factorization by token if still resident."""
    with _LU_LOCK:
        lu = _LU_CACHE.get(int(tok))
        if lu is not None:
            _LU_CACHE.move_to_end(int(tok))
        return lu


def _wrap_bcoo_cotangent(K_uu: sparse.BCOO, grad_data: jnp.ndarray) -> sparse.BCOO:
    """Wrap data cotangent into a BCOO PyTree with proper non-differentiable index tangents."""
    _, vjp_data = jax.vjp(lambda K: K.data, K_uu)
    return vjp_data(grad_data)[0]


def dense_partitioned_solve(K_uu: sparse.BCOO, b_free: jnp.ndarray) -> jnp.ndarray:
    """Direct dense solve on the free-DOF stiffness matrix K_uu without BCOO deduplication overhead."""
    n_free = K_uu.shape[0]
    if n_free == 0:
        return jnp.zeros((0,), dtype=b_free.dtype)
    rows = K_uu.indices[:, 0]
    cols = K_uu.indices[:, 1]
    K_dense = jnp.zeros((n_free, n_free), dtype=K_uu.data.dtype).at[rows, cols].add(K_uu.data)
    return jnp.linalg.solve(K_dense, b_free)


def _splu_spd(mat):
    """Factorize an SPD (or nearly symmetric) sparse CSC matrix using SuperLU SymmetricMode."""
    return splu_scipy(
        mat,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.001,
        options={"SymmetricMode": True},
    )


def _sci_lu_primal_and_token(K_uu: sparse.BCOO, b_free: jnp.ndarray):
    """Factorize K_uu via SuperLU on host, solve K_uu u = b_free, and return (u_free, cache_token)."""
    n_free = K_uu.shape[0]
    if n_free == 0:
        return jnp.zeros((0,), dtype=b_free.dtype), jnp.int64(0)

    def fwd_cb(data, indices, b):
        idx = np.asarray(indices)
        mat = scipy_csc_matrix(
            (np.asarray(data), (idx[:, 0], idx[:, 1])),
            shape=(n_free, n_free),
        )
        lu = _splu_spd(mat)
        sol = np.asarray(lu.solve(np.asarray(b)), dtype=np.asarray(b).dtype)
        tok = _store_lu_factor(lu)
        return sol, tok

    out_types = (
        jax.ShapeDtypeStruct(b_free.shape, b_free.dtype),
        jax.ShapeDtypeStruct((), jnp.int64),
    )
    return jax.pure_callback(
        fwd_cb,
        out_types,
        K_uu.data,
        K_uu.indices,
        b_free,
        vmap_method="sequential",
    )


@jax.custom_vjp
def sci_partitioned_solve(K_uu: sparse.BCOO, b_free: jnp.ndarray) -> jnp.ndarray:
    """
    Sparse direct solve of K_uu u_u = b_u using SciPy SuperLU (`splu` in SymmetricMode).
    Caches the forward LU factorization and reuses it (`trans='T'`) in the backward adjoint solve,
    cutting forward+backward factorization cost in half while avoiding BCOO sort/BCSR conversion.
    """
    u_free, _ = _sci_lu_primal_and_token(K_uu, b_free)
    return u_free


def _sci_partitioned_solve_fwd(K_uu: sparse.BCOO, b_free: jnp.ndarray):
    u_free, tok = _sci_lu_primal_and_token(K_uu, b_free)
    return u_free, (u_free, K_uu, tok)


def _sci_partitioned_solve_bwd(res, g: jnp.ndarray):
    u_free, K_uu, tok = res
    n_free = K_uu.shape[0]
    if n_free == 0:
        grad_data = jnp.zeros_like(K_uu.data)
        return _wrap_bcoo_cotangent(K_uu, grad_data), jnp.zeros_like(g)

    def bwd_cb(token_val, data, indices, rhs_g):
        lu = _get_lu_factor(int(np.asarray(token_val)))
        if lu is None:
            idx = np.asarray(indices)
            mat = scipy_csc_matrix(
                (np.asarray(data), (idx[:, 0], idx[:, 1])),
                shape=(n_free, n_free),
            )
            lu = _splu_spd(mat)
        lam_np = lu.solve(np.asarray(rhs_g), trans="T")
        return np.asarray(lam_np, dtype=np.asarray(rhs_g).dtype)

    lam = jax.pure_callback(
        bwd_cb,
        jax.ShapeDtypeStruct(g.shape, g.dtype),
        tok,
        K_uu.data,
        K_uu.indices,
        g,
        vmap_method="sequential",
    )
    rows = K_uu.indices[:, 0]
    cols = K_uu.indices[:, 1]
    grad_data = -lam[rows] * u_free[cols]
    return _wrap_bcoo_cotangent(K_uu, grad_data), lam


sci_partitioned_solve.defvjp(_sci_partitioned_solve_fwd, _sci_partitioned_solve_bwd)


def _cg_solve_raw(data: jnp.ndarray, rows: jnp.ndarray, cols: jnp.ndarray, rhs: jnp.ndarray, n_free: int, transpose: bool = False) -> jnp.ndarray:
    """Jacobi-preconditioned Conjugate Gradient using scatter-add sparse matvec."""
    if n_free == 0:
        return jnp.zeros((0,), dtype=rhs.dtype)

    diag = jnp.zeros((n_free,), dtype=data.dtype).at[rows].add(jnp.where(rows == cols, data, 0.0))
    inv_diag = jnp.where(jnp.abs(diag) > 1e-30, 1.0 / diag, 1.0)
    precond = lambda r: inv_diag * r

    if transpose:
        mv = lambda x: jnp.zeros_like(x).at[cols].add(data * x[rows])
    else:
        mv = lambda x: jnp.zeros_like(x).at[rows].add(data * x[cols])

    maxiter = max(4 * n_free, 500)
    sol, _ = jax.scipy.sparse.linalg.cg(mv, rhs, M=precond, tol=1e-12, atol=0.0, maxiter=maxiter)
    return sol


@jax.custom_vjp
def cg_partitioned_solve(K_uu: sparse.BCOO, b_free: jnp.ndarray) -> jnp.ndarray:
    """
    Native JAX Jacobi-preconditioned Conjugate Gradient solver for SPD K_uu u_u = b_u.
    Runs 100% natively on GPU, TPU, and CPU and composes with jit, grad, and vmap.
    """
    return _cg_solve_raw(K_uu.data, K_uu.indices[:, 0], K_uu.indices[:, 1], b_free, K_uu.shape[0], transpose=False)


def _cg_partitioned_solve_fwd(K_uu: sparse.BCOO, b_free: jnp.ndarray):
    u_free = cg_partitioned_solve(K_uu, b_free)
    return u_free, (u_free, K_uu)


def _cg_partitioned_solve_bwd(res, g: jnp.ndarray):
    u_free, K_uu = res
    rows = K_uu.indices[:, 0]
    cols = K_uu.indices[:, 1]
    lam = _cg_solve_raw(K_uu.data, rows, cols, g, K_uu.shape[0], transpose=True)
    grad_data = -lam[rows] * u_free[cols]
    return _wrap_bcoo_cotangent(K_uu, grad_data), lam


cg_partitioned_solve.defvjp(_cg_partitioned_solve_fwd, _cg_partitioned_solve_bwd)



