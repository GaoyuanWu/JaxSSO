"""
Global finite element system assembly for JaxSSO (`K u = f` and mass matrix `M`).

Assembly routines are organized into three groups:
1. Active / Recommended (`bc_method='partitioned'`, default):
   - `K_func` / `model_K`: Global unaugmented stiffness assembly (`BeamCol`, `Quad`, `Truss`) in `BCOO` format.
   - `M_func` / `model_M`: Global consistent or lumped mass matrix assembly in `BCOO` format.
   - `total_loads_func` / `model_total_loads`: Differentiable point, gravity, and surface-pressure load assembly.
   - `partition_system` / `partition_matrix` / `reconstruct_u`: `O(nnz)` free-DOF partitioning (`K_uu u_u = f_u - K_uk u_k`).
2. Legacy (`bc_method='augmented'`):
   - `K_aug`, `f_aug`, `K_aug_func`, `f_aug_func`, `model_K_aug`, `model_f_aug`:
     Lagrange-multiplier saddle-point assembly retained for backward compatibility.
3. Experimental / Unused:
   - `K_beamcol_cus`, `K_beamcol_jvp_fwd`: Prototype custom forward-mode JVP assembly (unused by active AD paths).
"""
#%%
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from .element import BeamCol, Quad, Truss
from jax import vmap,jit,custom_jvp,jacfwd
from jax.experimental import sparse
from functools import partial

#%%
#---------------------------------------------------------------------
# Experimental / Unused: custom sparse forward-mode JVP prototype for K
#---------------------------------------------------------------------

# Customize jvp for functions
K_beamcol_cus = custom_jvp(BeamCol.K_beamcol_jvp,nondiff_argnums=(2,3,4)) #customized jvp 

@K_beamcol_cus.defjvp
def K_beamcol_jvp_fwd(cnct,ndof,n_bc,primals,tangents):
    """
    [Experimental / Unused] Custom forward-mode JVP prototype for `BeamCol` sparse stiffness assembly.

    Active optimization and sensitivity pipelines use standard `BeamCol.K_beamcol` (`vmap`) paired
    with implicit reverse-mode `@jax.custom_vjp` solvers in `JaxSSO.solver`.

    Parameters:
    ----------
    node_crds:
        ndarray storing nodal coordinates, shape of `(n_node, 3)`.
    prop:
        ndarray storing sectional properties, shape of `(n_beamcol, 6)`.
    cnct:
        ndarray storing connectivity matrix, shape of `(n_beamcol, 2)`.
    ndof:
        number of DOFs in the system, int.
    n_bc:
        number of beam-column elements in the system, int.

    Returns:
    ------
    K:
        `jax.experimental.sparse.BCOO` matrix.
    """
    node_crds,prop = primals
    node_crds_dot,prop_dot= tangents
    primal_out = K_beamcol_cus(node_crds,prop,cnct,ndof,n_bc) #Forward primal call
    
    # 1D array of sectional properties
    Es = prop[:,0] # Young's modulus
    Gs = prop[:,1] # Shear modulus
    Iys = prop[:,2] # Moment of inertia
    Izs = prop[:,3] # Moment of inertia
    Js = prop[:,4] # Polar moment of inertia
    As = prop[:,5] # Sectional area

    # Connectivity matrix
    i_nodeTags = cnct[:,0] # i-node tags
    j_nodeTags = cnct[:,1] # j-node tags

    # Convert nodal coordinates to beamcol coordinates
    i_crds = node_crds[i_nodeTags,:] #shape of (n_beamcol,3)
    j_crds = node_crds[j_nodeTags,:] #shape of (n_beamcol,3)
    e_crds = jnp.hstack((i_crds,j_crds)) #shape of (n_beamcol,6)


    d_eleK_d_ele = jacfwd(BeamCol.element_K_beamcol,argnums=(0,1,2,3,4,5,6)) #function, take jacobian of elemental stiffness matrix
    vmap_d_eleK_d_ele = vmap(d_eleK_d_ele) #vmapped

    dK_e_crds,dK_Es,dK_Gs,dK_Iys,dK_Izs,dK_Js,dK_As = vmap_d_eleK_d_ele(e_crds,Es,Gs,Iys,Izs,Js,As)  #Tuple of 7, each element of tuple is shape of (n_beamcol,12,12,6) for e_crds or (n_beamcol,12,12)
    

    #Transforming data from dK_e_crds into a BCOO matrix
    dcrds_indices = vmap(BeamCol.dK_dcrds_indices)(i_nodeTags,j_nodeTags) #shape(n_beamcol,864,4), the indices of where the contribution to K is from
    dK_e_crds = (dK_e_crds.reshape(-1,864)).reshape(-1,order='F')  #data for BCOO
    dcrds_indices = dcrds_indices.reshape(-1,4,order='F') #indices for BCOO
    dK_d_node_crds = sparse.BCOO((dK_e_crds,dcrds_indices),shape=(ndof,ndof,int(ndof/6),3)) #derivatives of K wrt nodal coordinates

    #Trnsforming all the other data into a BCOO matrix for Prop
    dK_prop = jnp.stack((dK_Es,dK_Gs,dK_Iys,dK_Izs,dK_Js,dK_As),axis=3) #shape of (n_beamcol,12,12,6),stack the data
    dK_prop = (dK_prop.reshape(-1,864)).reshape(-1,order='F') #data for BCOO
    dprop_indices = vmap(BeamCol.dK_dprop_indices)(jnp.arange(n_bc,dtype=jnp.int32),i_nodeTags,j_nodeTags) #shape(n_beamcol,864,4), the indices of where the contribution to K is from
    dprop_indices = dprop_indices.reshape(-1,4,order='F') #indices for BCOO
    
    dK_d_prop = sparse.BCOO((dK_prop,dprop_indices),shape=(ndof,ndof,n_bc,6)) #derivatives of K wrt element properties

    #jvp for all
    dK_d_node_crds = dK_d_node_crds.reshape(ndof,ndof,3*int(ndof/6))#reshape
    dK_d_prop = dK_d_prop.reshape(ndof,ndof,n_bc*6)#reshape
    node_crds_dot = node_crds_dot.reshape(3*int(ndof/6))#reshape
    prop_dot = prop_dot.reshape(n_bc*6)#reshape

    tangent_out = dK_d_node_crds@node_crds_dot +  dK_d_prop@prop_dot
    primal_out = primal_out.sort_indices()
    primal_out = primal_out.sum_duplicates(nse=144*n_bc)
    return primal_out, sparse.BCOO.fromdense(tangent_out,nse=144*n_bc)#TODO:AttributeError: 'UndefinedPrimal' object has no attribute 'ndim'


#%%
#---------------------------------------------------------------------
# Stiffness Assembly & Legacy Augmented BC Helpers
#---------------------------------------------------------------------
@partial(jit,static_argnums=(2,3,4))
def K_aug(known_dofs,K_BCOO,ndof,ncons,k_nse):
    """
    [Legacy] Build the Lagrange-multiplier augmented stiffness matrix `K_aug` (`bc_method='augmented'`).

    Retained for backward compatibility; prefer `partition_system` (`bc_method='partitioned'`).
    References:
    1. https://ethz.ch/content/dam/ethz/special-interest/baug/ibk/structural-mechanics-dam/education/femI/Presentation.pdf
    2. https://github.com/tianjuxue/jax-am/blob/main/jax_am/fem/solver.py

    Parameters
    ----------
    known_dofs: 1D array
        Indices of constrained DOFs with imposed boundary conditions.
    K_BCOO: jax.experimental.sparse.BCOO
        Unaugmented global stiffness matrix in `BCOO` format.
    ndof: int
        Total number of DOFs in the system.
    ncons: int
        Number of constrained DOFs (`len(known_dofs)`).
    k_nse: int
        Number of stored entries in `K_BCOO` (`144*n_beamcol + 576*n_quad + 36*n_truss + 1`).

    Returns
    -------
    K_aug_BCOO: jax.experimental.sparse.BCOO
    """
    data = jnp.array([0.])
    indices = jnp.array([[0,0]],dtype='int32') 
    zero_BCOO = sparse.BCOO((data,indices),shape=(ncons,ncons)) #zero entries


    mean_abs = jnp.mean(jnp.abs(K_BCOO.data))
    bc_scale = jax.lax.stop_gradient(jnp.where(mean_abs > 0.0, mean_abs, 1.0))
    data_V = jnp.repeat(bc_scale, ncons)
    rows = jnp.arange(ncons,dtype=jnp.int32)
    known_dofs_i32 = jnp.asarray(known_dofs, dtype=jnp.int32)
    indices_V = jnp.vstack([rows.T,known_dofs_i32.T]).T 
    V_bcoo = sparse.BCOO((data_V,indices_V),shape=(ncons,ndof)) #constraint entries

    K_aug_row_1 = sparse.bcoo_concatenate((K_BCOO,V_bcoo.T),dimension=1)
    K_aug_row_2 = sparse.bcoo_concatenate((V_bcoo,zero_BCOO),dimension=1)
    K_aug_BCOO = sparse.bcoo_concatenate((K_aug_row_1,K_aug_row_2),dimension=0)
    
    K_aug_BCOO = K_aug_BCOO.sort_indices() #Sort indices
    nse = k_nse + 2*ncons + 1 #nse of the augmented stiffness matrix
    K_aug_BCOO_sum_dup = sparse.bcoo_sum_duplicates(K_aug_BCOO,nse) #Get rid of the duplicates (we specify nse to activate the jax functionalities.
    return K_aug_BCOO_sum_dup


@partial(jit,static_argnums=(1))
def f_aug(loads,ncons):
    """
    [Legacy] Build the homogeneous Lagrange-multiplier augmented RHS vector `[loads, 0]` (`bc_method='augmented'`).

    Retained for backward compatibility; prefer `partition_system` (`bc_method='partitioned'`).
    References:
    1. https://ethz.ch/content/dam/ethz/special-interest/baug/ibk/structural-mechanics-dam/education/femI/Presentation.pdf
    2. https://github.com/tianjuxue/jax-am/blob/main/jax_am/fem/solver.py

    Parameters
    ----------
    loads: 1D array of shape `(ndof,)`
        Global external load vector.
    ncons: int
        Number of constrained DOFs.

    Returns
    -------
    f_aug_dense: jnp.ndarray of shape `(ndof + ncons,)`
    """
    #Load vector @ unknown indices
    f_aug_dense = jnp.concatenate((loads, jnp.zeros(ncons, dtype=loads.dtype))) #augmented loading vector

    return f_aug_dense

def K_func(
    node_crds,
    ndof,
    n_beamcol,
    cnct_beamcols,
    prop_beamcols,
    n_quad,
    cnct_quads,
    prop_quads,
    n_truss=0,
    cnct_trusses=None,
    prop_trusses=None,
):
    """
    [Active] Assemble the unaugmented global stiffness matrix `K` in `sparse.BCOO` format
    across all `BeamCol`, `Quad`, and `Truss` elements.
    """

    #Initial stiffness in bcoo format
    data = jnp.array([0.], dtype=node_crds.dtype)
    indices = jnp.array([[0,0]],dtype='int32')
    K = sparse.BCOO((data,indices),shape=(ndof,ndof))

    #Go over different element types
    if n_beamcol>0:
        K = K + BeamCol.K_beamcol(node_crds,prop_beamcols,cnct_beamcols,ndof)
    if n_quad>0:
        K = K + Quad.K_quad(node_crds,prop_quads,cnct_quads,ndof)
    if n_truss>0 and cnct_trusses is not None and prop_trusses is not None:
        K = K + Truss.K_truss(node_crds,prop_trusses,cnct_trusses,ndof)
    
    return K


def K_aug_func(
    node_crds,
    ndof,
    known_dofs,
    n_beamcol,
    cnct_beamcols,
    prop_beamcols,
    n_quad,
    cnct_quads,
    prop_quads,
    n_truss=0,
    cnct_trusses=None,
    prop_trusses=None,
):
    """
    [Legacy] Assemble the Lagrange-multiplier augmented stiffness matrix `K_aug` (`bc_method='augmented'`).
    """

    #Preparation
    ncons = known_dofs.shape[0]
    k_nse = n_beamcol*12*12 #Beamcols
    k_nse += n_quad*24*24 #Quads
    k_nse += n_truss*6*6 #Trusses (translational DOFs)
    k_nse += 1 #initialization entry in model_K

    #Stiffness matrix
    K_bcoo = K_func(
        node_crds,
        ndof,
        n_beamcol,
        cnct_beamcols,
        prop_beamcols,
        n_quad,
        cnct_quads,
        prop_quads,
        n_truss=n_truss,
        cnct_trusses=cnct_trusses,
        prop_trusses=prop_trusses,
    )
    K_aug_res = K_aug(known_dofs,K_bcoo,ndof,ncons,k_nse) #augmented
    return K_aug_res


def f_aug_func(loads, known_dofs, u_known=None, K_bcoo=None):
    """
    [Legacy] Assemble the Lagrange-multiplier augmented RHS vector `f_aug` (`bc_method='augmented'`),
    supporting optional non-zero prescribed displacements `u_known`.
    """
    ncons = known_dofs.shape[0]
    if u_known is None:
        return f_aug(loads, ncons)
    scale = 1.0
    if K_bcoo is not None:
        mean_abs = jnp.mean(jnp.abs(K_bcoo.data))
        scale = jax.lax.stop_gradient(jnp.where(mean_abs > 0.0, mean_abs, 1.0))
    rhs_bc = scale * jnp.asarray(u_known, dtype=loads.dtype)
    return jnp.concatenate((loads, rhs_bc))


def sparse_matvec(K_bcoo: sparse.BCOO, x: jnp.ndarray) -> jnp.ndarray:
    """Fast scatter-add matrix-vector product `K @ x` without requiring sorted/deduplicated BCOO indices."""
    rows = K_bcoo.indices[:, 0]
    cols = K_bcoo.indices[:, 1]
    return jnp.zeros((K_bcoo.shape[0],), dtype=x.dtype).at[rows].add(K_bcoo.data * x[cols])


def partition_matrix(
    A_bcoo: sparse.BCOO,
    unknown_id: np.ndarray,
    dof_to_free: np.ndarray,
) -> sparse.BCOO:
    """
    Extract free-DOF submatrix `A_uu` of shape `(n_free, n_free)` from global `A_bcoo`
    in O(nnz) time with static BCOO array shapes for JAX `jit` and `vmap`.
    """
    n_free = int(unknown_id.shape[0])
    if n_free == 0:
        return sparse.BCOO(
            (jnp.zeros((0,), dtype=A_bcoo.data.dtype), jnp.zeros((0, 2), dtype=jnp.int32)),
            shape=(0, 0),
        )
    dof_map = jnp.asarray(dof_to_free, dtype=jnp.int32)
    fr = dof_map[A_bcoo.indices[:, 0]]
    fc = dof_map[A_bcoo.indices[:, 1]]
    is_uu = (fr >= 0) & (fc >= 0)
    data_uu = jnp.where(is_uu, A_bcoo.data, 0.0)
    idx_uu = jnp.where(is_uu[:, None], jnp.stack([fr, fc], axis=1), 0)
    return sparse.BCOO((data_uu, idx_uu), shape=(n_free, n_free))


def partition_system(
    K_bcoo: sparse.BCOO,
    loads: jnp.ndarray,
    unknown_id: np.ndarray,
    known_id: np.ndarray,
    dof_to_free: np.ndarray,
    u_known=None,
):
    """
    Partition global system `K u = f` into free-DOF SPD system `K_uu u_u = f_u - K_uk u_k`.
    Operates directly on sparse BCOO entries in O(nnz) time with static shapes for JAX jit/vmap.
    """
    ndof = K_bcoo.shape[0]
    n_free = int(unknown_id.shape[0])
    K_uu = partition_matrix(K_bcoo, unknown_id, dof_to_free)
    if n_free == 0:
        return K_uu, jnp.zeros((0,), dtype=loads.dtype)

    if u_known is not None and known_id.shape[0] > 0:
        u_bar = jnp.zeros((ndof,), dtype=loads.dtype).at[known_id].set(jnp.asarray(u_known, dtype=loads.dtype))
        Ku_bar = sparse_matvec(K_bcoo, u_bar)
        b_free = loads[unknown_id] - Ku_bar[unknown_id]
    else:
        b_free = loads[unknown_id]

    return K_uu, b_free


def reconstruct_u(
    u_free: jnp.ndarray,
    ndof: int,
    unknown_id: np.ndarray,
    known_id: np.ndarray,
    u_known=None,
) -> jnp.ndarray:
    """Reassemble full displacement vector `u` of shape `(ndof,)` from free and prescribed DOFs."""
    u = jnp.zeros((ndof,), dtype=u_free.dtype)
    if unknown_id.shape[0] > 0:
        u = u.at[unknown_id].set(u_free)
    if u_known is not None and known_id.shape[0] > 0:
        u = u.at[known_id].set(jnp.asarray(u_known, dtype=u_free.dtype))
    return u


def total_loads_func(
    node_crds,
    ndof: int,
    nodal_loads: jnp.ndarray,
    n_beamcol: int = 0,
    cnct_beamcols=None,
    prop_beamcols=None,
    rho_beamcols=None,
    n_quad: int = 0,
    cnct_quads=None,
    prop_quads=None,
    rho_quads=None,
    quad_pressures=None,
    n_truss: int = 0,
    cnct_trusses=None,
    prop_trusses=None,
    rho_trusses=None,
    gravity_vec=None,
) -> jnp.ndarray:
    """
    Assemble total differentiable external load vector:
        f_total(crds, props) = nodal_loads + f_gravity(crds, props, rhos, g) + f_pressure(crds, pressures)
    """
    f_tot = jnp.asarray(nodal_loads, dtype=node_crds.dtype)
    g_vec = (
        jnp.zeros((3,), dtype=node_crds.dtype)
        if gravity_vec is None
        else jnp.asarray(gravity_vec, dtype=node_crds.dtype)
    )

    if n_beamcol > 0 and rho_beamcols is not None and gravity_vec is not None:
        f_tot = f_tot + BeamCol.f_gravity_beamcol(
            node_crds, prop_beamcols, jnp.asarray(rho_beamcols, dtype=node_crds.dtype), cnct_beamcols, ndof, g_vec
        )

    if n_truss > 0 and rho_trusses is not None and gravity_vec is not None:
        f_tot = f_tot + Truss.f_gravity_truss(
            node_crds, prop_trusses, jnp.asarray(rho_trusses, dtype=node_crds.dtype), cnct_trusses, ndof, g_vec
        )

    if n_quad > 0 and (
        (rho_quads is not None and gravity_vec is not None) or quad_pressures is not None
    ):
        rhos_q = (
            jnp.zeros((n_quad,), dtype=node_crds.dtype)
            if rho_quads is None
            else jnp.asarray(rho_quads, dtype=node_crds.dtype)
        )
        press_q = (
            jnp.zeros((n_quad,), dtype=node_crds.dtype)
            if quad_pressures is None
            else jnp.asarray(quad_pressures, dtype=node_crds.dtype)
        )
        f_tot = f_tot + Quad.f_body_pressure_quad(
            node_crds, prop_quads, rhos_q, press_q, cnct_quads, ndof, g_vec
        )

    return f_tot


#---------------------------------------------------------------------
# Helper for 'model' objects
#---------------------------------------------------------------------
        
def model_K(model):
    """[Active] Given a prepared `Model`, return the unaugmented global stiffness matrix in `BCOO` format."""
    return K_func(
        model.crds,
        model.ndof,
        model.n_beamcol,
        model.cnct_beamcols,
        model.prop_beamcols,
        model.n_quad,
        model.cnct_quads,
        model.prop_quads,
        n_truss=getattr(model, "n_truss", 0),
        cnct_trusses=getattr(model, "cnct_trusses", None),
        prop_trusses=getattr(model, "prop_trusses", None),
    )


def model_total_loads(model):
    """[Active] Given a prepared `Model`, return the total nodal + gravity + surface-pressure load vector."""
    return total_loads_func(
        model.crds,
        model.ndof,
        model.nodal_loads,
        n_beamcol=model.n_beamcol,
        cnct_beamcols=model.cnct_beamcols,
        prop_beamcols=model.prop_beamcols,
        rho_beamcols=getattr(model, "rho_beamcols", None),
        n_quad=model.n_quad,
        cnct_quads=model.cnct_quads,
        prop_quads=model.prop_quads,
        rho_quads=getattr(model, "rho_quads", None),
        quad_pressures=getattr(model, "quad_pressures", None),
        n_truss=getattr(model, "n_truss", 0),
        cnct_trusses=getattr(model, "cnct_trusses", None),
        prop_trusses=getattr(model, "prop_trusses", None),
        rho_trusses=getattr(model, "rho_trusses", None),
        gravity_vec=getattr(model, "gravity_vec", None),
    )


def model_K_aug(model):
    """[Legacy] Given a prepared `Model`, return the augmented stiffness matrix `K_aug` (`bc_method='augmented'`)."""
    return K_aug_func(
        model.crds,
        model.ndof,
        model.known_id,
        model.n_beamcol,
        model.cnct_beamcols,
        model.prop_beamcols,
        model.n_quad,
        model.cnct_quads,
        model.prop_quads,
        n_truss=getattr(model, "n_truss", 0),
        cnct_trusses=getattr(model, "cnct_trusses", None),
        prop_trusses=getattr(model, "prop_trusses", None),
    )


def model_f_aug(model, K_bcoo=None):
    """[Legacy] Given a prepared `Model`, return the augmented RHS vector `f_aug` (`bc_method='augmented'`)."""
    loads = model_total_loads(model)
    u_known = getattr(model, "u_known", None)
    return f_aug_func(loads, model.known_id, u_known=u_known, K_bcoo=K_bcoo)


def _normalize_nodal_masses(nodal_masses, ndof: int, dtype) -> jnp.ndarray:
    """
    Normalize nodal mass specification to a 1D diagonal vector of shape `(ndof,)`:
    - `(ndof,)` or `(n_node, 6)`: per-DOF `[mx, my, mz, Irx, Iry, Irz]`
    - `(n_node, 3)`: per-node translational `[mx, my, mz]` (zero added rotary inertia)
    - `(n_node,)`: per-node isotropic translational mass `m` on `(ux, uy, uz)`
    """
    n_node = ndof // 6
    m_arr = jnp.asarray(nodal_masses, dtype=dtype)
    if m_arr.shape == (ndof,):
        return m_arr
    if m_arr.shape == (n_node, 6):
        return m_arr.reshape(ndof)
    if m_arr.shape == (n_node, 3):
        zeros_rot = jnp.zeros((n_node, 3), dtype=dtype)
        return jnp.hstack((m_arr, zeros_rot)).reshape(ndof)
    if m_arr.shape == (n_node,):
        trans = jnp.repeat(m_arr[:, None], 3, axis=1)
        zeros_rot = jnp.zeros((n_node, 3), dtype=dtype)
        return jnp.hstack((trans, zeros_rot)).reshape(ndof)
    raise ValueError(
        f"Invalid nodal_masses shape {m_arr.shape} for ndof={ndof} (n_node={n_node}). "
        "Expected (ndof,), (n_node, 6), (n_node, 3), or (n_node,)."
    )


def M_func(
    node_crds,
    ndof: int,
    n_beamcol: int = 0,
    cnct_beamcols=None,
    prop_beamcols=None,
    rho_beamcols=None,
    n_quad: int = 0,
    cnct_quads=None,
    prop_quads=None,
    rho_quads=None,
    n_truss: int = 0,
    cnct_trusses=None,
    prop_trusses=None,
    rho_trusses=None,
    nodal_masses=None,
    mass_type: str = "consistent",
) -> sparse.BCOO:
    """
    Assemble the unaugmented global mass matrix `M(crds, props, rhos)` in `sparse.BCOO` format.
    Supports `mass_type='consistent'` and `mass_type='lumped'` across `BeamCol`, `Quad`, `Truss`,
    plus optional concentrated `nodal_masses`.
    """
    if mass_type not in ("consistent", "lumped"):
        raise ValueError(f"Unknown mass_type '{mass_type}'. Expected 'consistent' or 'lumped'.")

    data_parts = [jnp.array([0.0], dtype=node_crds.dtype)]
    idx_parts = [jnp.array([[0, 0]], dtype=jnp.int32)]

    if n_beamcol > 0 and cnct_beamcols is not None and prop_beamcols is not None and rho_beamcols is not None:
        m_bc = BeamCol.M_beamcol(
            node_crds,
            prop_beamcols,
            jnp.asarray(rho_beamcols, dtype=node_crds.dtype),
            cnct_beamcols,
            ndof,
            mass_type,
        )
        data_parts.append(m_bc.data)
        idx_parts.append(m_bc.indices)

    if n_quad > 0 and cnct_quads is not None and prop_quads is not None and rho_quads is not None:
        m_qd = Quad.M_quad(
            node_crds,
            prop_quads,
            jnp.asarray(rho_quads, dtype=node_crds.dtype),
            cnct_quads,
            ndof,
            mass_type,
        )
        data_parts.append(m_qd.data)
        idx_parts.append(m_qd.indices)

    if n_truss > 0 and cnct_trusses is not None and prop_trusses is not None and rho_trusses is not None:
        m_tr = Truss.M_truss(
            node_crds,
            prop_trusses,
            jnp.asarray(rho_trusses, dtype=node_crds.dtype),
            cnct_trusses,
            ndof,
            mass_type,
        )
        data_parts.append(m_tr.data)
        idx_parts.append(m_tr.indices)

    if nodal_masses is not None:
        diag_m = _normalize_nodal_masses(nodal_masses, ndof, node_crds.dtype)
        dof_arange = jnp.arange(ndof, dtype=jnp.int32)
        diag_idx = jnp.stack([dof_arange, dof_arange], axis=1)
        data_parts.append(diag_m)
        idx_parts.append(diag_idx)

    return sparse.BCOO(
        (jnp.concatenate(data_parts, axis=0), jnp.concatenate(idx_parts, axis=0)),
        shape=(ndof, ndof),
    )


def seismic_influence_matrix(ndof: int, dtype=jnp.float64) -> jnp.ndarray:
    """
    Return the `(ndof, 3)` rigid-body ground-translation influence matrix `Gamma`
    mapping 3D ground motion `[ug_x, ug_y, ug_z]` to global nodal DOFs.
    """
    n_node = ndof // 6
    gamma_node = jnp.zeros((6, 3), dtype=dtype).at[0:3, 0:3].set(jnp.eye(3, dtype=dtype))
    return jnp.tile(gamma_node, (n_node, 1))


def model_M(model, mass_type: str = "consistent") -> sparse.BCOO:
    """Given a prepared `Model`, return the unaugmented global mass matrix in `BCOO` format."""
    if not getattr(model, "_is_ready", False):
        model.model_ready()
    return M_func(
        model.crds,
        model.ndof,
        n_beamcol=model.n_beamcol,
        cnct_beamcols=model.cnct_beamcols,
        prop_beamcols=model.prop_beamcols,
        rho_beamcols=getattr(model, "rho_beamcols", None),
        n_quad=model.n_quad,
        cnct_quads=model.cnct_quads,
        prop_quads=model.prop_quads,
        rho_quads=getattr(model, "rho_quads", None),
        n_truss=getattr(model, "n_truss", 0),
        cnct_trusses=getattr(model, "cnct_trusses", None),
        prop_trusses=getattr(model, "prop_trusses", None),
        rho_trusses=getattr(model, "rho_trusses", None),
        nodal_masses=getattr(model, "nodal_masses", None),
        mass_type=mass_type,
    )



