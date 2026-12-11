"""
Differentiable 3D finite element formulations for JaxSSO (6 DOFs per node: `[ux, uy, uz, rx, ry, rz]`):
    1. `BeamCol`: 3D Euler-Bernoulli beam-column element (stiffness, consistent/HRZ-lumped mass, gravity loads).
    2. `Truss`: 3D pin-jointed axial bar element (reference-axis-free stiffness, mass, gravity loads).
    3. `Quad`: 4-node quadrilateral Mindlin-Reissner shell element based on MITC4 theory
       (membrane + bending/shear stiffness, mass, body gravity & normal surface pressure loads).

References
---------
1. Bathe, K. J. (2006). Finite element procedures. Klaus-Jurgen Bathe.
2. "A First Course in the Finite Element Method, 4th Edition", Daryl L. Logan
3. "Finite Element Analysis Fundamentals", Richard H. Gallagher
4. PyNite: An open-source FEA solver for python; https://github.com/JWock82/PyNite
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from functools import partial
from jax import jit, vmap, jacfwd
from jax.experimental import sparse


def _safe_norm(v, axis=None):
    """Euclidean norm with exact forward values and finite (zero) AD gradient at v = 0."""
    sq = jnp.sum(v * v, axis=axis)
    return jnp.where(sq > 0.0, jnp.sqrt(jnp.where(sq > 0.0, sq, 1.0)), 0.0)


#%%
class BeamCol():
    """
    3D Euler-Bernoulli beam-column element (2 nodes, 12 DOFs).

    Parameters
    -----
    eleTag: int
        Tag/index of this element.
    i_nodeTag, j_nodeTag: int
        Start (`i`) and end (`j`) node tags.
    E: float
        Young's modulus.
    G: float
        Shear modulus.
    Iy, Iz: float
        Second moments of area about the local `y` and `z` axes.
    J: float
        Saint-Venant torsional constant of the cross-section.
    A: float
        Cross-sectional area.
    rho: float, optional
        Material mass density for self-weight and structural dynamics (default `0.0`).
    """
        
    def __init__(self, eleTag, i_nodeTag, j_nodeTag, E, G, Iy, Iz, J, A, rho=0.0):
        
        #Inputs, Children of Pytree
        self.dofs = 2 * 6 #number of dofs of this element
        self.eleTag = eleTag    # Element tag
        self.i_nodeTag = i_nodeTag # i-node tag
        self.j_nodeTag = j_nodeTag
        self.E = E  # The modulus of elasticity of the element
        self.G = G  # The shear modulus of the element
        self.Iy = Iy  # The y-axis moment of inertia
        self.Iz = Iz  # The z-axis moment of inertia
        self.J = J  # The torsional constant
        self.A = A  # The cross-sectional area
        self.rho = rho  # Material mass density (for self-weight / dynamics)
    
    @staticmethod
    def T(crds):
        '''
        Returns the transformation matrix between local and global axis.
        Uses global Y as the default roll reference axis (matching PyNite / Logan):
            - General case (Cxz > 0): local x along member (i -> j), local y in X-Z plane, local z = x cross y.
            - Y-aligned case (Cxz == 0): right-handed orthonormal triad [[0, Cy, 0], [-Cy, 0, 0], [0, 0, 1]].
        Reference: http://www.gcg.ufjf.br/pub/doc132.pdf and https://www.engissol.com/Downloads/Technical%20Notes%20and%20examples.pdf
        '''
        x1, y1, z1, x2, y2, z2 = crds
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        length = _safe_norm(jnp.array([dx, dy, dz]))
        length_safe = jnp.where(length > 0.0, length, 1.0)
        zero_entry = 0.0
        one_entry = 1.0

        # Projections of member axis
        Cx = dx / length_safe
        Cy = dy / length_safe
        Cz = dz / length_safe
        ex = jnp.array([Cx, Cy, Cz])
        Cxz = _safe_norm(jnp.array([Cx, Cz]))
        Cxz_safe = jnp.where(Cxz > 1e-12, Cxz, 1.0)
        Cxy = _safe_norm(jnp.array([Cx, Cy]))
        Cxy_safe = jnp.where(Cxy > 1e-12, Cxy, 1.0)
        sin_alpha = zero_entry
        cos_alpha = one_entry

        # Smooth Gram-Schmidt triad near global Y (Cxz <= 1e-4) anchored to global +Z reference:
        # evaluates to [[0, Cy, 0], [-Cy, 0, 0], [0, 0, 1]] at Cx = Cz = 0 while preserving exact dT/d(x,y,z).
        ey_y0 = jnp.array([-Cy / Cxy_safe, Cx / Cxy_safe, zero_entry])
        ez_y0 = jnp.cross(ex, ey_y0)
        ey_y = cos_alpha * ey_y0 + sin_alpha * ez_y0
        ez_y = -sin_alpha * ey_y0 + cos_alpha * ez_y0

        dirCos = jnp.where(
            Cxz <= 1e-4,
            jnp.stack([ex, ey_y, ez_y], axis=0),
            jnp.array([
                [Cx, Cy, Cz],
                [-(Cx * Cy * sin_alpha - Cz * cos_alpha) / Cxz_safe, Cxz * sin_alpha, -(Cy * Cz * sin_alpha + Cx * cos_alpha) / Cxz_safe],
                [(-Cx * Cy * cos_alpha - Cz * sin_alpha) / Cxz_safe, Cxz * cos_alpha, (-Cy * Cz * cos_alpha + Cx * sin_alpha) / Cxz_safe],
            ]),
        )

        # Build the transformation matrix
        transMatrix = jnp.zeros((12, 12))
        transMatrix = transMatrix.at[0:3, 0:3].set(dirCos)
        transMatrix = transMatrix.at[3:6, 3:6].set(dirCos)
        transMatrix = transMatrix.at[6:9, 6:9].set(dirCos)
        transMatrix = transMatrix.at[9:12, 9:12].set(dirCos)
        return transMatrix
    
    @staticmethod
    def K_local(crds,E,G,Iy,Iz,J,A):
        '''
        Return the element's stiffness matrix WITHOUT coordinate transformation
        '''
        x1,y1,z1,x2,y2,z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1])) #length
        zeros_entry = 0.0 #zero entry in the matrix
        k = jnp.array([[A*E/L,  zeros_entry,             zeros_entry,             zeros_entry,      zeros_entry,            zeros_entry,            -A*E/L, zeros_entry,             zeros_entry,             zeros_entry,      zeros_entry,            zeros_entry],
                        [zeros_entry,      12*E*Iz/L**3,  zeros_entry,             zeros_entry,      zeros_entry,            6*E*Iz/L**2,  zeros_entry,      -12*E*Iz/L**3, zeros_entry,             zeros_entry,      zeros_entry,            6*E*Iz/L**2],
                        [zeros_entry,      zeros_entry,             12*E*Iy/L**3,  zeros_entry,      -6*E*Iy/L**2, zeros_entry,            zeros_entry,      zeros_entry,             -12*E*Iy/L**3, zeros_entry,      -6*E*Iy/L**2, zeros_entry],
                        [zeros_entry,      zeros_entry,             zeros_entry,             G*J/L,  zeros_entry,            zeros_entry,            zeros_entry,      zeros_entry,             zeros_entry,             -G*J/L, zeros_entry,            zeros_entry],
                        [zeros_entry,      zeros_entry,             -6*E*Iy/L**2,  zeros_entry,      4*E*Iy/L,     zeros_entry,            zeros_entry,      zeros_entry,             6*E*Iy/L**2,   zeros_entry,      2*E*Iy/L,     zeros_entry],
                        [zeros_entry,      6*E*Iz/L**2,   zeros_entry,             zeros_entry,      zeros_entry,            4*E*Iz/L,     zeros_entry,      -6*E*Iz/L**2,  zeros_entry,             zeros_entry,      zeros_entry,            2*E*Iz/L],
                        [-A*E/L, zeros_entry,             zeros_entry,             zeros_entry,      zeros_entry,            zeros_entry,            A*E/L,  zeros_entry,             zeros_entry,             zeros_entry,      zeros_entry,            zeros_entry],
                        [zeros_entry,      -12*E*Iz/L**3, zeros_entry,             zeros_entry,      zeros_entry,            -6*E*Iz/L**2, zeros_entry,      12*E*Iz/L**3,  zeros_entry,             zeros_entry,      zeros_entry,            -6*E*Iz/L**2],
                        [zeros_entry,      zeros_entry,             -12*E*Iy/L**3, zeros_entry,      6*E*Iy/L**2,  zeros_entry,            zeros_entry,      zeros_entry,             12*E*Iy/L**3,  zeros_entry,      6*E*Iy/L**2,  zeros_entry],
                        [zeros_entry,      zeros_entry,             zeros_entry,             -G*J/L, zeros_entry,            zeros_entry,            zeros_entry,      zeros_entry,             zeros_entry,             G*J/L,  zeros_entry,            zeros_entry],
                        [zeros_entry,      zeros_entry,             -6*E*Iy/L**2,  zeros_entry,      2*E*Iy/L,     zeros_entry,            zeros_entry,      zeros_entry,             6*E*Iy/L**2,   zeros_entry,      4*E*Iy/L,     zeros_entry],
                        [zeros_entry,      6*E*Iz/L**2,   zeros_entry,             zeros_entry,      zeros_entry,            2*E*Iz/L,     zeros_entry,      -6*E*Iz/L**2,  zeros_entry,             zeros_entry,      zeros_entry,            4*E*Iz/L]])
    
        return k
    
    @staticmethod
    def element_K_beamcol(crds,E,G,Iy,Iz,J,A):
        '''
        Given the attributes of a beam-column. Return element's stiffness matrix in global coordinate system.
        '''
        ele_K_local = BeamCol.K_local(crds,E,G,Iy,Iz,J,A) # Element's stiffness matrix, before coordinate transformation
        ele_T = BeamCol.T(crds) # Orthogonal coordinate transformation matrix (T^-1 = T.T)
        ele_K_global = ele_T.T @ ele_K_local @ ele_T
        return ele_K_global
    
    @staticmethod
    def element_K_beamcol_indices(i_nodeTag,j_nodeTag):
        '''
        Given the node tags of a beam-column, return the corresponding indices (rows, columns) of this beam column in the global stiffness matrix.
        '''
        offsets = jnp.arange(6, dtype=jnp.int32)
        i_tag = jnp.asarray(i_nodeTag, dtype=jnp.int32)
        j_tag = jnp.asarray(j_nodeTag, dtype=jnp.int32)
        indices_dof = jnp.hstack((i_tag * 6 + offsets, j_tag * 6 + offsets)) #indices representing the dofs of this beamcol
        rows,cols = jnp.meshgrid(indices_dof,indices_dof,indexing='ij')#rows and columns
        indices = jnp.vstack((rows.ravel(),cols.ravel())).T #indices in global stiffness matrix
        return indices


    #--------------------------------------------
    # The following methods are 'vmapped' (vectorized)
    # that are used to output attributes for ALL beamcolumns in the system
    #--------------------------------------------
    
    @staticmethod
    @jit
    def K_local_beamcol(node_crds,prop,cnct):
        '''
        Return ndarray that stores the local stiffness matrix of ALL beam-columns.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        prop:
            ndarray storing all sectional properties, shape 0 is n_beamcol

        cnct:
            ndarray storing the connectivity matrix, shape of (n_beamcol,2)

        
        Returns:
        ------
        k_local: ndarray of shape (n_beamcol,12,12)
        '''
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

        return vmap(BeamCol.K_local,in_axes=(0,0,0,0,0,0,0,))(e_crds,Es,Gs,Iys,Izs,Js,As) # Element's stiffness matrix, before coordinate trnasformation

    @staticmethod
    @jit
    def T_beamcol(node_crds,cnct):
        '''
        Return ndarray that stores all the coordinate transformation matrix of all beam-columns.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        cnct:
            ndarray storing the connectivity matrix, shape of (n_beamcol,2)

        
        Returns:
        ------
        T: ndarray of shape (n_beamcol,12,12)
        '''
        # Connectivity matrix
        i_nodeTags = cnct[:,0] # i-node tags
        j_nodeTags = cnct[:,1] # j-node tags

        # Convert nodal coordinates to beamcol coordinates
        i_crds = node_crds[i_nodeTags,:] #shape of (n_beamcol,3)
        j_crds = node_crds[j_nodeTags,:] #shape of (n_beamcol,3)
        e_crds = jnp.hstack((i_crds,j_crds)) #shape of (n_beamcol,6)

        return vmap(BeamCol.T,in_axes=(0))(e_crds)

    @staticmethod
    @partial(jit,static_argnums=(3))
    def K_beamcol(node_crds,prop,cnct,ndof):
        '''
        Return the global stiffness contribution of beam-columns in JAX's sparse BCOO format.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        prop:
            ndarray storing all sectional properties, shape 0 is n_beamcol

        cnct:
            ndarray storing the connectivity matrix, shape of (n_beamcol,2)
        
        ndof:
            number of dof in the system, int
        
        Returns:
        ------
        K:
            jax.experimental.sparse.BCOO matrix
        '''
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

        data = jnp.ravel(vmap(BeamCol.element_K_beamcol)(e_crds,Es,Gs,Iys,Izs,Js,As))  #Get the stiffness values, raveled
        data = data.reshape(-1) # re-dimension the data to 1darray (144*n_beamcol,)
        indices = vmap(BeamCol.element_K_beamcol_indices)(i_nodeTags,j_nodeTags) # Get the indices
        indices = indices.reshape(-1,2) #re-dimension to 2darray of shape (144*n_beamcol,2)
        K= sparse.BCOO((data,indices),shape=(ndof,ndof))
        return K
    
    
    #@partial(jit,static_argnums=(3,4))
    @staticmethod
    def K_beamcol_jvp(node_crds,prop,cnct,ndof,n_bc):
        """
        [Experimental / Unused] Deduplicated `BeamCol` sparse stiffness assembly helper for `assemblemodel.K_beamcol_cus`.

        Active solver and AD pipelines use `BeamCol.K_beamcol` directly without `BCOO` sorting/deduplication.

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

        data = jnp.ravel(vmap(BeamCol.element_K_beamcol)(e_crds,Es,Gs,Iys,Izs,Js,As))  #Get the stiffness values, raveled
        data = data.reshape(-1) # re-dimension the data to 1darray (144*n_beamcol,)
        indices = vmap(BeamCol.element_K_beamcol_indices)(i_nodeTags,j_nodeTags) # Get the indices
        indices = indices.reshape(-1,2) #re-dimension to 2darray of shape (144*n_beamcol,2)
        K= sparse.BCOO((data,indices),shape=(ndof,ndof))
        K = K.sort_indices()
        K = K.sum_duplicates(nse=144*n_bc)
        return K
    
    @staticmethod
    def dK_dcrds_indices(i_nodeTag,j_nodeTag):
        """
        [Experimental / Unused] Return `(864, 4)` `BCOO` tensor indices of `dK/d(crds)` for `K_beamcol_jvp_fwd`.
        """
        K_indices = BeamCol.element_K_beamcol_indices(i_nodeTag,j_nodeTag) # Shape of (144,2), each row contains row & col info in the K matrix
        expand_K_indices = jnp.repeat(K_indices,6,axis=0) #expand the indices array for 6 coordinates of each element, shape of (864,2)
        node_indices = jnp.hstack((jnp.repeat(i_nodeTag,3),jnp.repeat(j_nodeTag,3))) #Shape of (6,), tags for nodal coordinates
        xyz_id = jnp.hstack((jnp.arange(3,dtype=jnp.int32),jnp.arange(3,dtype=jnp.int32))) #Shape of (6,), xyz identifier
        params_indices = jnp.vstack((jnp.tile(node_indices,144).T,jnp.tile(xyz_id,144).T)).T #shape of (864,2), indices for the dk_dcrds parameters
        return jnp.hstack((expand_K_indices,params_indices)) #shape of (864,4)

    @staticmethod
    def dK_dprop_indices(ele_i,i_nodeTag,j_nodeTag):
        """
        [Experimental / Unused] Return `(864, 4)` `BCOO` tensor indices of `dK/d(prop)` for `K_beamcol_jvp_fwd`.
        """
        K_indices = BeamCol.element_K_beamcol_indices(i_nodeTag,j_nodeTag) # Shape of (144,2), each row contains row & col info in the K matrix
        expand_K_indices = jnp.repeat(K_indices,6,axis=0) #expand the indices array for 6 coordinates of each element, shape of (864,2)
        ele_indices = jnp.repeat(ele_i,6) #Shape of (6,), tags for element
        prop_id = jnp.arange(6,dtype=jnp.int32) #Shape of (6,), property identifier
        params_indices = jnp.vstack((jnp.tile(ele_indices,144).T,jnp.tile(prop_id,144).T)).T #shape of (864,2), indices for the dk_dcrds parameters
        return jnp.hstack((expand_K_indices,params_indices)) #shape of (864,4)

    @staticmethod
    def element_gravity_beamcol(crds, A, rho, gravity_vec):
        """Consistent work-equivalent 12-DOF global nodal load vector for a BeamCol under gravity_vec."""
        x1, y1, z1, x2, y2, z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1]))
        ele_T = BeamCol.T(crds)
        R = ele_T[0:3, 0:3]
        q_global = rho * A * gravity_vec  # force per unit length in global coordinates
        qx, qy, qz = R @ q_global
        f_local = jnp.array([
            0.5 * qx * L,
            0.5 * qy * L,
            0.5 * qz * L,
            0.0,
            -qz * L**2 / 12.0,
            qy * L**2 / 12.0,
            0.5 * qx * L,
            0.5 * qy * L,
            0.5 * qz * L,
            0.0,
            qz * L**2 / 12.0,
            -qy * L**2 / 12.0,
        ])
        return ele_T.T @ f_local

    @staticmethod
    @partial(jit, static_argnums=(4,))
    def f_gravity_beamcol(node_crds, prop, rhos, cnct, ndof, gravity_vec):
        """Assemble global consistent self-weight vector of shape (ndof,) for all BeamCol elements."""
        As = prop[:, 5]
        i_tags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_tags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        e_crds = jnp.hstack((node_crds[i_tags, :], node_crds[j_tags, :]))
        f_ele = vmap(BeamCol.element_gravity_beamcol, in_axes=(0, 0, 0, None))(e_crds, As, rhos, gravity_vec)
        offsets = jnp.arange(6, dtype=jnp.int32)
        dof_idx = jnp.hstack((i_tags[:, None] * 6 + offsets[None, :], j_tags[:, None] * 6 + offsets[None, :]))
        return jnp.zeros((ndof,), dtype=node_crds.dtype).at[dof_idx.ravel()].add(f_ele.ravel())

    @staticmethod
    def M_local(crds, Iy, Iz, A, rho, mass_type="consistent"):
        """
        Return 12x12 local mass matrix of a 3D Euler-Bernoulli beam-column element.
        Supports `mass_type='consistent'` (Przemieniecki) and `mass_type='lumped'` (HRZ diagonal lumping),
        using geometric polar inertia `Ip = Iy + Iz` for torsional inertia and matching `K_local` sign conventions.
        """
        if mass_type not in ("consistent", "lumped"):
            raise ValueError(f"Unknown mass_type '{mass_type}'. Expected 'consistent' or 'lumped'.")
        x1, y1, z1, x2, y2, z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1]))
        m_tot = rho * A * L
        Ip = Iy + Iz

        if mass_type == "lumped":
            m_tr = 0.5 * m_tot
            m_tor = 0.5 * rho * Ip * L
            m_rot = m_tot * (L ** 2) / 78.0
            diag = jnp.array(
                [m_tr, m_tr, m_tr, m_tor, m_rot, m_rot, m_tr, m_tr, m_tr, m_tor, m_rot, m_rot],
                dtype=crds.dtype,
            )
            return jnp.diag(diag)

        c = m_tot / 420.0
        mt = rho * Ip * L / 6.0
        z = jnp.array(0.0, dtype=crds.dtype)
        L2 = L * L
        m = jnp.array([
            [140.0 * c, z, z, z, z, z, 70.0 * c, z, z, z, z, z],
            [z, 156.0 * c, z, z, z, 22.0 * L * c, z, 54.0 * c, z, z, z, -13.0 * L * c],
            [z, z, 156.0 * c, z, -22.0 * L * c, z, z, z, 54.0 * c, z, 13.0 * L * c, z],
            [z, z, z, 2.0 * mt, z, z, z, z, z, mt, z, z],
            [z, z, -22.0 * L * c, z, 4.0 * L2 * c, z, z, z, -13.0 * L * c, z, -3.0 * L2 * c, z],
            [z, 22.0 * L * c, z, z, z, 4.0 * L2 * c, z, 13.0 * L * c, z, z, z, -3.0 * L2 * c],
            [70.0 * c, z, z, z, z, z, 140.0 * c, z, z, z, z, z],
            [z, 54.0 * c, z, z, z, 13.0 * L * c, z, 156.0 * c, z, z, z, -22.0 * L * c],
            [z, z, 54.0 * c, z, -13.0 * L * c, z, z, z, 156.0 * c, z, 22.0 * L * c, z],
            [z, z, z, mt, z, z, z, z, z, 2.0 * mt, z, z],
            [z, z, 13.0 * L * c, z, -3.0 * L2 * c, z, z, z, 22.0 * L * c, z, 4.0 * L2 * c, z],
            [z, -13.0 * L * c, z, z, z, -3.0 * L2 * c, z, -22.0 * L * c, z, z, z, 4.0 * L2 * c],
        ], dtype=crds.dtype)
        return m

    @staticmethod
    def element_M_beamcol(crds, Iy, Iz, A, rho, mass_type="consistent"):
        """Return 12x12 global mass matrix of a 3D beam-column element."""
        ele_M_local = BeamCol.M_local(crds, Iy, Iz, A, rho, mass_type=mass_type)
        ele_T = BeamCol.T(crds)
        return ele_T.T @ ele_M_local @ ele_T

    @staticmethod
    @partial(jit, static_argnums=(4, 5))
    def M_beamcol(node_crds, prop, rhos, cnct, ndof, mass_type="consistent"):
        """Return global mass matrix contribution of all BeamCol elements in sparse BCOO format."""
        Iys = prop[:, 2]
        Izs = prop[:, 3]
        As = prop[:, 5]
        i_nodeTags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_nodeTags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        e_crds = jnp.hstack((node_crds[i_nodeTags, :], node_crds[j_nodeTags, :]))
        elem_fn = partial(BeamCol.element_M_beamcol, mass_type=mass_type)
        data = vmap(elem_fn)(e_crds, Iys, Izs, As, rhos).reshape(-1)
        indices = vmap(BeamCol.element_K_beamcol_indices)(i_nodeTags, j_nodeTags).reshape(-1, 2)
        return sparse.BCOO((data, indices), shape=(ndof, ndof))

#%%
class Truss():
    '''
    A class for a 3D pin-jointed truss (axial bar) element embedded in a 6-DOF/node model.

    Parameters
    -----
    eleTag: int
        The tag of this element

    i_nodeTag, j_nodeTag: int
        The tags of the i-node and j-node

    E: float
        Young's modulus

    A: float
        Area of cross section

    rho: float, optional
        Material mass density (default 0.0)
    '''
        
    def __init__(self, eleTag, i_nodeTag, j_nodeTag, E, A, rho=0.0):
        
        self.dofs = 2 * 6 #number of dofs of this element
        self.eleTag = eleTag    # Element tag
        self.i_nodeTag = i_nodeTag # i-node tag
        self.j_nodeTag = j_nodeTag
        self.E = E  # The modulus of elasticity of the element
        self.A = A  # The cross-sectional area
        self.rho = rho  # Material mass density

    @staticmethod
    def T(crds):
        """
        [Auxiliary] Return 12x12 local-to-global coordinate transformation matrix for a 3D truss bar.

        Note: Active `K_truss` and `M_truss` assembly uses the reference-axis-free 6x6 formulations
        `element_K_truss_trans` and `element_M_truss_trans` rather than `T^T K_local T`.
        """
        x1, y1, z1, x2, y2, z2 = crds
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        length = _safe_norm(jnp.array([dx, dy, dz]))
        length_safe = jnp.where(length > 0.0, length, 1.0)
        zero_entry = 0.0
        one_entry = 1.0

        Cx = dx / length_safe
        Cy = dy / length_safe
        Cz = dz / length_safe
        ex = jnp.array([Cx, Cy, Cz])
        Cxz = _safe_norm(jnp.array([Cx, Cz]))
        Cxz_safe = jnp.where(Cxz > 1e-12, Cxz, 1.0)
        Cxy = _safe_norm(jnp.array([Cx, Cy]))
        Cxy_safe = jnp.where(Cxy > 1e-12, Cxy, 1.0)
        sin_alpha = zero_entry
        cos_alpha = one_entry

        ey_y0 = jnp.array([-Cy / Cxy_safe, Cx / Cxy_safe, zero_entry])
        ez_y0 = jnp.cross(ex, ey_y0)
        ey_y = cos_alpha * ey_y0 + sin_alpha * ez_y0
        ez_y = -sin_alpha * ey_y0 + cos_alpha * ez_y0

        dirCos = jnp.where(
            Cxz <= 1e-4,
            jnp.stack([ex, ey_y, ez_y], axis=0),
            jnp.array([
                [Cx, Cy, Cz],
                [(-Cx * Cy * cos_alpha - Cz * sin_alpha) / Cxz_safe, Cxz * cos_alpha, (-Cy * Cz * cos_alpha + Cx * sin_alpha) / Cxz_safe],
                [(Cx * Cy * sin_alpha - Cz * cos_alpha) / Cxz_safe, -Cxz * sin_alpha, (Cy * Cz * sin_alpha + Cx * cos_alpha) / Cxz_safe],
            ]),
        )

        # Build the transformation matrix
        transMatrix = jnp.zeros((12, 12))
        transMatrix = transMatrix.at[0:3, 0:3].set(dirCos)
        transMatrix = transMatrix.at[3:6, 3:6].set(dirCos)
        transMatrix = transMatrix.at[6:9, 6:9].set(dirCos)
        transMatrix = transMatrix.at[9:12, 9:12].set(dirCos)
        return transMatrix

    @staticmethod
    def K_local(crds, E, A):
        """Return 12x12 local axial stiffness matrix of a 3D truss bar."""
        x1, y1, z1, x2, y2, z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1]))
        L_safe = jnp.where(L > 0.0, L, 1.0)
        k_ax = E * A / L_safe
        k = jnp.zeros((12, 12))
        k = k.at[0, 0].set(k_ax)
        k = k.at[0, 6].set(-k_ax)
        k = k.at[6, 0].set(-k_ax)
        k = k.at[6, 6].set(k_ax)
        return k

    @staticmethod
    def element_K_truss_trans(crds, E, A):
        """
        Return 6x6 global translational stiffness matrix ([ux_i, uy_i, uz_i, ux_j, uy_j, uz_j]).
        Reference-axis-free outer product (EA / L) * [e e^T, -e e^T; -e e^T, e e^T], C^inf smooth everywhere.
        """
        x1, y1, z1, x2, y2, z2 = crds
        dvec = jnp.array([x2 - x1, y2 - y1, z2 - z1])
        L = _safe_norm(dvec)
        L_safe = jnp.where(L > 0.0, L, 1.0)
        e = dvec / L_safe
        k3 = (E * A / L_safe) * jnp.outer(e, e)
        return jnp.block([[k3, -k3], [-k3, k3]])

    @staticmethod
    def element_K_truss(crds, E, A):
        """Return full 12x12 global stiffness matrix of a 3D truss bar."""
        k6 = Truss.element_K_truss_trans(crds, E, A)
        k12 = jnp.zeros((12, 12), dtype=k6.dtype)
        k12 = k12.at[0:3, 0:3].set(k6[0:3, 0:3])
        k12 = k12.at[0:3, 6:9].set(k6[0:3, 3:6])
        k12 = k12.at[6:9, 0:3].set(k6[3:6, 0:3])
        k12 = k12.at[6:9, 6:9].set(k6[3:6, 3:6])
        return k12

    @staticmethod
    def element_K_truss_indices(i_nodeTag, j_nodeTag):
        """Return (36, 2) global stiffness indices for the 6 translational DOFs of a truss element."""
        offsets = jnp.arange(3, dtype=jnp.int32)
        i_tag = jnp.asarray(i_nodeTag, dtype=jnp.int32)
        j_tag = jnp.asarray(j_nodeTag, dtype=jnp.int32)
        indices_dof = jnp.hstack((i_tag * 6 + offsets, j_tag * 6 + offsets))
        rows, cols = jnp.meshgrid(indices_dof, indices_dof, indexing="ij")
        return jnp.vstack((rows.ravel(), cols.ravel())).T

    @staticmethod
    @partial(jit, static_argnums=(3,))
    def K_truss(node_crds, prop, cnct, ndof):
        """Return global stiffness contribution of all Truss elements in sparse BCOO format (36*n_truss entries)."""
        Es = prop[:, 0]
        As = prop[:, 1]
        i_nodeTags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_nodeTags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        e_crds = jnp.hstack((node_crds[i_nodeTags, :], node_crds[j_nodeTags, :]))
        data = vmap(Truss.element_K_truss_trans)(e_crds, Es, As).reshape(-1)
        indices = vmap(Truss.element_K_truss_indices)(i_nodeTags, j_nodeTags).reshape(-1, 2)
        return sparse.BCOO((data, indices), shape=(ndof, ndof))

    @staticmethod
    def element_gravity_truss(crds, A, rho, gravity_vec):
        """Consistent 6-DOF translational nodal load vector [fi_xyz, fj_xyz] for a Truss under gravity_vec."""
        x1, y1, z1, x2, y2, z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1]))
        half_w = 0.5 * rho * A * L * gravity_vec
        return jnp.hstack((half_w, half_w))

    @staticmethod
    @partial(jit, static_argnums=(4,))
    def f_gravity_truss(node_crds, prop, rhos, cnct, ndof, gravity_vec):
        """Assemble global self-weight vector of shape (ndof,) for all Truss elements."""
        As = prop[:, 1]
        i_tags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_tags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        e_crds = jnp.hstack((node_crds[i_tags, :], node_crds[j_tags, :]))
        f_ele = vmap(Truss.element_gravity_truss, in_axes=(0, 0, 0, None))(e_crds, As, rhos, gravity_vec)
        offsets = jnp.arange(3, dtype=jnp.int32)
        dof_idx = jnp.hstack((i_tags[:, None] * 6 + offsets[None, :], j_tags[:, None] * 6 + offsets[None, :]))
        return jnp.zeros((ndof,), dtype=node_crds.dtype).at[dof_idx.ravel()].add(f_ele.ravel())

    @staticmethod
    def element_M_truss_trans(crds, A, rho, mass_type="consistent"):
        """
        Return 6x6 global translational mass matrix ([ux_i, uy_i, uz_i, ux_j, uy_j, uz_j]).
        Isotropic in 3D space (R^T I_3 R = I_3), C^inf smooth everywhere without reference-axis branching.
        """
        if mass_type not in ("consistent", "lumped"):
            raise ValueError(f"Unknown mass_type '{mass_type}'. Expected 'consistent' or 'lumped'.")
        x1, y1, z1, x2, y2, z2 = crds
        L = _safe_norm(jnp.array([x2 - x1, y2 - y1, z2 - z1]))
        m_tot = rho * A * L
        I3 = jnp.eye(3, dtype=crds.dtype)
        if mass_type == "lumped":
            return 0.5 * m_tot * jnp.eye(6, dtype=crds.dtype)
        return (m_tot / 6.0) * jnp.block([[2.0 * I3, I3], [I3, 2.0 * I3]])

    @staticmethod
    def element_M_truss(crds, A, rho, mass_type="consistent"):
        """Return full 12x12 global mass matrix of a 3D truss bar."""
        m6 = Truss.element_M_truss_trans(crds, A, rho, mass_type=mass_type)
        m12 = jnp.zeros((12, 12), dtype=m6.dtype)
        m12 = m12.at[0:3, 0:3].set(m6[0:3, 0:3])
        m12 = m12.at[0:3, 6:9].set(m6[0:3, 3:6])
        m12 = m12.at[6:9, 0:3].set(m6[3:6, 0:3])
        m12 = m12.at[6:9, 6:9].set(m6[3:6, 3:6])
        return m12

    @staticmethod
    @partial(jit, static_argnums=(4, 5))
    def M_truss(node_crds, prop, rhos, cnct, ndof, mass_type="consistent"):
        """Return global mass matrix contribution of all Truss elements in sparse BCOO format (36*n_truss entries)."""
        As = prop[:, 1]
        i_nodeTags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_nodeTags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        e_crds = jnp.hstack((node_crds[i_nodeTags, :], node_crds[j_nodeTags, :]))
        elem_fn = partial(Truss.element_M_truss_trans, mass_type=mass_type)
        data = vmap(elem_fn)(e_crds, As, rhos).reshape(-1)
        indices = vmap(Truss.element_K_truss_indices)(i_nodeTags, j_nodeTags).reshape(-1, 2)
        return sparse.BCOO((data, indices), shape=(ndof, ndof))
    
#%%
class Quad():
    """
    4-node quadrilateral Mindlin-Reissner shell element based on MITC4 theory (24 DOFs).

    Parameters
    -----
    eleTag: int
        Tag/index of this element.
    i_nodeTag, j_nodeTag, m_nodeTag, n_nodeTag: int
        Node tags of the four corner nodes (counter-clockwise).
    t: float
        Shell thickness.
    E: float
        Young's modulus.
    nu: float
        Poisson's ratio.
    kx_mod: float, optional
        Orthotropic membrane stiffness modification factor along local `x` (default `1.0`).
    ky_mod: float, optional
        Orthotropic membrane stiffness modification factor along local `y` (default `1.0`).
    rho: float, optional
        Material mass density for self-weight and structural dynamics (default `0.0`).
    """
    def __init__(self, eleTag, i_nodeTag, j_nodeTag, m_nodeTag, n_nodeTag, 
                t, E, nu, kx_mod=1.0, ky_mod=1.0, rho=0.0):
        
        #Inputs
        self.dofs = 4*6 #numbder of dofs of this element
        self.eleTag = eleTag    # Element tag
        self.i_nodeTag = i_nodeTag #i-node's tag
        self.j_nodeTag = j_nodeTag #j-node's tag
        self.m_nodeTag = m_nodeTag #m-node's tag
        self.n_nodeTag = n_nodeTag #n-node's tag
        self.t = t # The thickness of the element
        self.E = E  # The modulus of elasticity of the element
        self.nu = nu  # The Poisson's ratio
        self.kx_mod = kx_mod  # The stiffness modification
        self.ky_mod = ky_mod  # The stiffness modification
        self.rho = rho  # Material mass density
    
    
    @staticmethod 
    def A(crds):
        '''
        Return the surface area of this shell element based on the coordinate
        '''
        #Area of this shell
        X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3,X4,Y4,Z4 = crds

        edge_12 = jnp.array([X2 - X1, Y2 - Y1, Z2 - Z1]).T
        edge_14 = jnp.array([X4 - X1, Y4 - Y1, Z4 - Z1]).T
        edge_32 = jnp.array([X2 - X3, Y2 - Y3, Z2 - Z3]).T
        edge_34 = jnp.array([X4 - X3, Y4 - Y3, Z4 - Z3]).T
        
        
        area_1 = _safe_norm(jnp.cross(edge_12, edge_14)) * 0.5
        area_2 = _safe_norm(jnp.cross(edge_34, edge_32)) * 0.5
        return area_1+area_2
    @staticmethod
    def loc_crds(crds):
        """
        [Active] Compute local 2D nodal coordinates and unit normals using diagonal `3 -> 1` as local `x`.

        Aligning the local `x`-axis with the `3 -> 1` diagonal (origin at node 3) prevents natural
        coordinates (`r` or `s`) from becoming parallel to local `x`, avoiding `alpha == 0` / `beta == 0`
        derivative singularities in `B_gamma_MITC4` during reverse-mode AD.
        """

        # The vector from node 3 to other nodes
        # Node 3 is the origin of local coordinate
        X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3,X4,Y4,Z4 = crds

        vector_32 = jnp.array([X2 - X3, Y2 - Y3, Z2 - Z3]).T
        vector_31 = jnp.array([X1 - X3, Y1 - Y3, Z1 - Z3]).T
        vector_34 = jnp.array([X4 - X3, Y4 - Y3, Z4 - Z3]).T
        vector_42 = jnp.array([X2 - X4, Y2 - Y4, Z2 - Z4]).T

        # Define the plate's local x, y, and z axes
        x_axis = vector_31
        z_axis = jnp.cross(x_axis, vector_42)
        z_axis_tri1 = jnp.cross(x_axis,vector_32) #normal based on node 1,2,3
        z_axis_tri2 = jnp.cross(vector_34,x_axis) #normal based on node 1,3,4
        y_axis = jnp.cross(z_axis, x_axis)

        # Convert the x and y axes into unit vectors
        x_axis = x_axis/_safe_norm(x_axis)
        y_axis = y_axis/_safe_norm(y_axis)
        z_axis = z_axis/_safe_norm(z_axis)
        z_axis_tri1 = z_axis_tri1/_safe_norm(z_axis_tri1) #normal based on node 1,2,3
        z_axis_tri2 = z_axis_tri2/_safe_norm(z_axis_tri2) #normal based on node 1,3,4

        # Calculate the local (x, y) coordinates for each node
        # Node 3 of this element is the origin
        x1_loc = jnp.dot(vector_31, x_axis)
        x2_loc = jnp.dot(vector_32, x_axis)
        x3_loc = 0.
        x4_loc = jnp.dot(vector_34, x_axis)
        y1_loc = jnp.dot(vector_31, y_axis)
        y2_loc = jnp.dot(vector_32, y_axis)
        y3_loc = 0.
        y4_loc = jnp.dot(vector_34, y_axis)
        new_xys = jnp.array([x1_loc,y1_loc,x2_loc,y2_loc,x3_loc,y3_loc,x4_loc,y4_loc]) #New local x and y
        normal = z_axis
        normal_tri1 = z_axis_tri1
        normal_tri2 = z_axis_tri2
        return new_xys,normal,normal_tri1,normal_tri2
    
    @staticmethod
    def loc_crds_old(crds):
        """
        [Legacy / Unused] Conventional edge-aligned (`3 -> 4`) local coordinate calculation.

        Superseded by `Quad.loc_crds` because edge alignment causes AD non-differentiability
        when the natural `r` or `s` axis coincides with the local `x`-axis.
        """

        # The vector from node 3 to other nodes
        X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3,X4,Y4,Z4 = crds

        # Vectors
        vector_32 = jnp.array([X2 - X3, Y2 - Y3, Z2 - Z3]).T
        vector_31 = jnp.array([X1 - X3, Y1 - Y3, Z1 - Z3]).T
        vector_34 = jnp.array([X4 - X3, Y4 - Y3, Z4 - Z3]).T
        vector_42 = jnp.array([X2 - X4, Y2 - Y4, Z2 - Z4]).T

        # Define the plate's local x, y, and z axes
        x_axis = vector_34
        z_axis_tri1 = jnp.cross(vector_31,vector_32) #normal based on node 1,2,3
        z_axis_tri2 = jnp.cross(x_axis,vector_31) #normal based on node 1,3,4
        z_axis = jnp.cross(x_axis, vector_32)
        y_axis = jnp.cross(z_axis, x_axis)

        # Convert the x and y axes into unit vectors
        x_axis = x_axis/_safe_norm(x_axis)
        y_axis = y_axis/_safe_norm(y_axis)
        z_axis = z_axis/_safe_norm(z_axis)
        z_axis_tri1 = z_axis_tri1/_safe_norm(z_axis_tri1) #normal based on node 1,2,3
        z_axis_tri2 = z_axis_tri2/_safe_norm(z_axis_tri2) #normal based on node 1,3,4

        # Calculate the local (x, y) coordinates for each node
        # Node 3 of this element is the origin
        x1_loc = jnp.dot(vector_31, x_axis)
        x2_loc = jnp.dot(vector_32, x_axis)
        x3_loc = 0.
        x4_loc = jnp.dot(vector_34, x_axis)
        y1_loc = jnp.dot(vector_31, y_axis)
        y2_loc = jnp.dot(vector_32, y_axis)
        y3_loc = 0.
        y4_loc = jnp.dot(vector_34, y_axis)
        new_xys = jnp.array([x1_loc,y1_loc,x2_loc,y2_loc,x3_loc,y3_loc,x4_loc,y4_loc]) #New local x and y
        normal = z_axis
        normal_tri1 = z_axis_tri1
        normal_tri2 = z_axis_tri2
        return new_xys,normal,normal_tri1,normal_tri2
    
    @staticmethod
    def T_old(crds):
        """
        [Legacy / Unused] Conventional edge-aligned (`3 -> 4`) 24x24 transformation matrix.

        Superseded by `Quad.T` (diagonal `3 -> 1` local `x`-axis) to avoid AD singularities.
        """

        # The vector from node 3 to other nodes
        X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3,X4,Y4,Z4 = crds

        # Vectors
        vector_32 = jnp.array([X2 - X3, Y2 - Y3, Z2 - Z3]).T
        vector_31 = jnp.array([X1 - X3, Y1 - Y3, Z1 - Z3]).T
        vector_34 = jnp.array([X4 - X3, Y4 - Y3, Z4 - Z3]).T
        vector_42 = jnp.array([X2 - X4, Y2 - Y4, Z2 - Z4]).T

        # Define the plate's local x, y, and z axes
        x_axis = vector_34
        z_axis = jnp.cross(x_axis, vector_32)
        y_axis = jnp.cross(z_axis, x_axis)

        # Convert the x and y axes into unit vectors
        x_axis = x_axis/_safe_norm(x_axis)
        y_axis = y_axis/_safe_norm(y_axis)
        z_axis = z_axis/_safe_norm(z_axis)

        # Create the direction cosines matrix.
        dirCos = jnp.array([x_axis,
                        y_axis,
                        z_axis])
        
        # Build the transformation matrix.
        T = jnp.zeros((24, 24))

        # Create arrays for the indices
        T_rows = np.array([ 0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,
        5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9, 10, 10, 10, 11,
       11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 16,
       17, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 21, 21, 21, 22, 22,
       22, 23, 23, 23],dtype='int32') #Row indices
        
        T_cols = np.array([ 0,  1,  2,  0,  1,  2,  0,  1,  2,  3,  4,  5,  3,  4,  5,  3,  4,
        5,  6,  7,  8,  6,  7,  8,  6,  7,  8,  9, 10, 11,  9, 10, 11,  9,
       10, 11, 12, 13, 14, 12, 13, 14, 12, 13, 14, 15, 16, 17, 15, 16, 17,
       15, 16, 17, 18, 19, 20, 18, 19, 20, 18, 19, 20, 21, 22, 23, 21, 22,
       23, 21, 22, 23],dtype='int32') #Column indices

        # flatten and then extend dirCos
        ex_dirCos = jnp.tile(dirCos.reshape(-1),8)

        # assign values to T compactly 
        T = T.at[T_rows,T_cols].set(ex_dirCos)
        
        # Return the transformation matrix.
        return T
      
    @staticmethod
    def T(crds):
        """
        [Active] Return the 24x24 local-to-global coordinate transformation matrix (using diagonal `3 -> 1` as local `x`).
        """

        # The vector from node 3 to other nodes
        X1,Y1,Z1,X2,Y2,Z2,X3,Y3,Z3,X4,Y4,Z4 = crds

        # Vectors
        vector_32 = jnp.array([X2 - X3, Y2 - Y3, Z2 - Z3]).T
        vector_31 = jnp.array([X1 - X3, Y1 - Y3, Z1 - Z3]).T
        vector_34 = jnp.array([X4 - X3, Y4 - Y3, Z4 - Z3]).T
        vector_42 = jnp.array([X2 - X4, Y2 - Y4, Z2 - Z4]).T

        # Define the plate's local x, y, and z axes
        x_axis = vector_31
        z_axis = jnp.cross(x_axis, vector_42)
        y_axis = jnp.cross(z_axis, x_axis)

        # Convert the x and y axes into unit vectors
        x_axis = x_axis/_safe_norm(x_axis)
        y_axis = y_axis/_safe_norm(y_axis)
        z_axis = z_axis/_safe_norm(z_axis)

        # Create the direction cosines matrix.
        dirCos = jnp.array([x_axis,
                        y_axis,
                        z_axis])
        
        # Build the transformation matrix.
        T = jnp.zeros((24, 24))

        # Create arrays for the indices
        T_rows = np.array([ 0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,  5,
        5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9, 10, 10, 10, 11,
       11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 16,
       17, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 21, 21, 21, 22, 22,
       22, 23, 23, 23],dtype='int32') #Row indices
        
        T_cols = np.array([ 0,  1,  2,  0,  1,  2,  0,  1,  2,  3,  4,  5,  3,  4,  5,  3,  4,
        5,  6,  7,  8,  6,  7,  8,  6,  7,  8,  9, 10, 11,  9, 10, 11,  9,
       10, 11, 12, 13, 14, 12, 13, 14, 12, 13, 14, 15, 16, 17, 15, 16, 17,
       15, 16, 17, 18, 19, 20, 18, 19, 20, 18, 19, 20, 21, 22, 23, 21, 22,
       23, 21, 22, 23],dtype='int32') #Column indices

        # flatten and then extend dirCos
        ex_dirCos = jnp.tile(dirCos.reshape(-1),8)

        # assign values to T compactly 
        T = T.at[T_rows,T_cols].set(ex_dirCos)
        
        # Return the transformation matrix.
        return T
    
    @staticmethod
    def J(new_xys, r, s):
        '''
        Returns the Jacobian matrix for the element
        '''
        # Get the local coordiantes, for jit-debugging purpose only 
        # Get the local coordinates for the element
        x1, y1, x2, y2, x3, y3, x4, y4 = new_xys

        # Return the Jacobian matrix
        return 1/4*jnp.array([[x1*(s + 1) - x2*(s + 1) + x3*(s - 1) - x4*(s - 1), y1*(s + 1) - y2*(s + 1) + y3*(s - 1) - y4*(s - 1)],
                          [x1*(r + 1) - x2*(r - 1) + x3*(r - 1) - x4*(r + 1), y1*(r + 1) - y2*(r - 1) + y3*(r - 1) - y4*(r + 1)]])

    @staticmethod
    def B_kappa(new_xys, r, s, J):
        """Return the `(3, 12)` Mindlin-Reissner plate bending curvature-displacement matrix `[B_kappa]`."""
        # Get the local coordiantes, for jit-debugging purpose only 

        # For bending
        # Differentiate the interpolation functions
        # Row 1 = interpolation functions differentiated with respect to x
        # Row 2 = interpolation functions differentiated with respect to y
        # Note that the inverse of the Jacobian converts from derivatives with
        # respect to r and s to derivatives with respect to x and y
        dH = jnp.linalg.solve(J(new_xys,r,s), 1/4*jnp.array([[1 + s, -1 - s, -1 + s,  1 - s],                 
                                                  [1 + r,  1 - r, -1 + r, -1 - r]]))
        
        # Row 1 = d(beta_x)/dx divided by the local displacement vector 'u'
        # Row 2 = d(beta_y)/dy divided by the local displacement vector 'u'
        # Row 3 = d(beta_x)/dy + d(beta_y)/dx divided by the local displacement vector 'u'
        # Note that beta_x is a function of -theta_y and beta_y is a function of +theta_x (Equations 5.99, p. 423)
        B_kappa = jnp.array([[0,    0,     -dH[0, 0], 0,    0,     -dH[0, 1], 0,    0,     -dH[0, 2], 0,    0,     -dH[0, 3]],
                         [0, dH[1, 0],     0,     0, dH[1, 1],     0,     0, dH[1, 2],     0,     0, dH[1, 3],     0    ],
                         [0, dH[0, 0], -dH[1, 0], 0, dH[0, 1], -dH[1, 1], 0, dH[0, 2], -dH[1, 2], 0, dH[0, 3], -dH[1, 3]]])
        

        return B_kappa

    @staticmethod
    def B_gamma_MITC4(new_xys, r, s, J):
        '''
        Returns the [B] matrix for shear.
        MITC stands for mixed interpolation tensoral components. MITC elements
        are used in many programs and are known to perform well for thick and
        thin plates, and for distorted plate geometries.
        '''

        # Get the local coordinates for the element
        x1, y1, x2, y2, x3, y3, x4, y4 = new_xys
        x_axis = jnp.array([1, 0, 0]).T

        # Reference 2, Equations 5.105
        Ax = x1 - x2 - x3 + x4
        Bx = x1 - x2 + x3 - x4
        Cx = x1 + x2 - x3 - x4
        Ay = y1 - y2 - y3 + y4
        By = y1 - y2 + y3 - y4
        Cy = y1 + y2 - y3 - y4

        # Find the angles between the axes of the natural coordinate system and
        # the local x-axis.
        r_axis = jnp.array([(x1 + x4)/2 - (x2 + x3)/2, (y1 + y4)/2 - (y2 + y3)/2, 0.]).T
        s_axis = jnp.array([(x1 + x2)/2 - (x3 + x4)/2, (y1 + y2)/2 - (y3 + y4)/2, 0.]).T

        r_axis = r_axis/_safe_norm(r_axis)
        s_axis = s_axis/_safe_norm(s_axis)

        #alpha = arccos(dot(r_axis, x_axis))
        #beta = arccos(dot(s_axis, x_axis))
        
        # Reference 2, Equations 5.103 and 5.104 (p. 426)
        det_J = jnp.linalg.det(J(new_xys,r,s))

        gr = _safe_norm(jnp.array([Cx + r*Bx, Cy + r*By]))/(8*det_J)
        gs = _safe_norm(jnp.array([Ax + s*Bx, Ay + s*By]))/(8*det_J)

        # d      =           [    w1           theta_x1             theta_y1             w2            theta_x2              theta_y2            w3             theta_x3             theta_y3         w4             theta_x4             theta_y4      ]
        gamma_rz = gr*jnp.array([[(1 + s)/2, -(y1 - y2)*(1 + s)/4, (x1 - x2)*(1 + s)/4, -(1 + s)/2,  -(y1 - y2)*(1 + s)/4, (x1 - x2)*(1 + s)/4, -(1 - s)/2, -(y4 - y3)*(1 - s)/4, (x4 - x3)*(1 - s)/4, (1 - s)/2,  -(y4 - y3)*(1 - s)/4, (x4 - x3)*(1 - s)/4]])
        gamma_sz = gs*jnp.array([[(1 + r)/2, -(y1 - y4)*(1 + r)/4, (x1 - x4)*(1 + r)/4,  (1 - r)/2,  -(y2 - y3)*(1 - r)/4, (x2 - x3)*(1 - r)/4, -(1 - r)/2, -(y2 - y3)*(1 - r)/4, (x2 - x3)*(1 - r)/4, -(1 + r)/2, -(y1 - y4)*(1 + r)/4, (x1 - x4)*(1 + r)/4]])
        
        # Reference 2, Equations 5.102
        '''
        B_gamma_MITC4 = zeros((2, 12))
        B_gamma_MITC4[0, :] = gamma_rz*sin(beta) - gamma_sz*sin(alpha)
        B_gamma_MITC4[1, :] = -gamma_rz*cos(beta) + gamma_sz*cos(alpha)
        '''
        cos_alpha = jnp.dot(r_axis, x_axis) 
        cos_beta = jnp.dot(s_axis, x_axis)  
            
        # Non-differentiable when alpha/beta == 0  
        # which means we have to avoid the scenario when r-axis/s-axis is parallel to local x-axis
        # in conventional local coordinate, it is very common.
        # In our cooridinate system, the local 3-1 vector is the local x-axis. which can avoid the
        # aforementioned issue.
        # However, here the r-axis is clockwise with respect to the x-axis.
        # so change the sign of sin_alpha.

        sin_alpha = -_safe_norm(jnp.cross(r_axis, x_axis)) 
        sin_beta = _safe_norm(jnp.cross(s_axis, x_axis)) 

        B_gamma_MITC4 = jnp.vstack((gamma_rz*sin_beta - gamma_sz*sin_alpha,-gamma_rz*cos_beta + gamma_sz*cos_alpha))
        
        # Return the [B] matrix for shear
        return B_gamma_MITC4
    
    @staticmethod
    def B_m(new_xys, r, s, J):
        """Return the `(3, 8)` in-plane membrane strain-displacement matrix `[B_m]`."""
        # For membrane forces
        # Differentiate the interpolation functions
        # Row 1 = interpolation functions differentiated with respect to x
        # Row 2 = interpolation functions differentiated with respect to y
        # Note that the inverse of the Jacobian converts from derivatives with
        # respect to r and s to derivatives with respect to x and y
        dH = jnp.linalg.solve(J(new_xys,r,s), 1/4*jnp.array([[s + 1, -s - 1, s - 1, -s + 1],                 
                                                  [r + 1, -r + 1, r - 1, -r - 1]]))

        # Reference 2, Example 5.5 (page 353)
        B_m = jnp.array([[dH[0, 0],    0,     dH[0, 1],    0,     dH[0, 2],    0,     dH[0, 3],    0    ],
                     [   0,     dH[1, 0],    0,     dH[1, 1],    0,     dH[1, 2],    0,     dH[1, 3]],
                     [dH[1, 0], dH[0, 0], dH[1, 1], dH[0, 1], dH[1, 2], dH[0, 2], dH[1, 3], dH[0, 3]]])
        return B_m

    @staticmethod
    def Cb(nu,E,h):
        '''
        Returns the stress-strain matrix for plate bending.
        nu: poisson's ratio
        E: Young's modulus
        h: thickness of the shell
        '''

        Cb = (E*h**3/(12*(1 - nu**2)))*jnp.array([[1,  nu,      0    ],
                                            [nu, 1,       0    ],
                                            [0,  0,  (1 - nu)/2]])
        
        return Cb

    @staticmethod
    def Cs(nu,E,h):
        '''
        Returns the stress-strain matrix for shear.
        nu: poisson's ratio
        E: Young's modulus
        h: thickness of the shell
        '''
        # Reference 1, Equations (5.97), page 422
        k = 5/6

        Cs = (E*h*k/(2*(1 + nu)))*jnp.array([[1, 0],
                                       [0, 1]])

        return Cs

    @staticmethod
    def Cm(nu,E,kx_mod,ky_mod):
        """
        Returns the stress-strain matrix for an isotropic or orthotropic plane stress element
        """
        
        # Apply the stiffness modification factors for each direction to obtain orthotropic
        # behavior. Stiffness modification factors of 1.0 in each direction (the default) will
        # model isotropic behavior. Orthotropic behavior is limited to the element's local
        # coordinate system.
        Ex = E*kx_mod
        Ey = E*ky_mod
        nu_xy = nu
        nu_yx = nu

        # The shear modulus will be unafected by orthotropic behavior
        # Logan, Appendix C.3, page 750
        G = E/(2*(1 + nu))

        # Gallagher, Equation 9.3, page 251
        Cm = 1/(1 - nu_xy*nu_yx)*jnp.array([[   Ex,    nu_yx*Ex,           0         ],
                                        [nu_xy*Ey,    Ey,              0         ],
                                        [    0,        0,     (1 - nu_xy*nu_yx)*G]])
        
        return Cm

    @staticmethod
    def index_k_b():
        '''
        In JAX, for-loops are very slow.
        It is better to create an array for the indices without tracing in JAX and then assign the values to the array compactly 
        with array programming. 
        We go through this for loop using standard numpy -> static operations, non-traced

        ------
        This is for the local stiffness matrix for bending stresses (k_b)
        '''
        # Step through each term in the unexpanded stiffness matrix
        # i = Unexpanded matrix row
        
        i_vec = np.arange(12,dtype=np.int32)
        j_vec = np.arange(12,dtype=np.int32)
        i_arr,j_arr = np.meshgrid(i_vec,j_vec,indexing='ij')

        m_arr = np.array([[ 2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2],
       [ 3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3,  3],
       [ 4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4],
       [ 8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8],
       [ 9,  9,  9,  9,  9,  9,  9,  9,  9,  9,  9,  9],
       [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
       [14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14],
       [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15],
       [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
       [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20],
       [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
       [22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22, 22]])
        
        n_arr = np.array([[ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22],
       [ 2,  3,  4,  8,  9, 10, 14, 15, 16, 20, 21, 22]])
        
        return m_arr,n_arr,i_arr,j_arr

    @staticmethod
    def k_b(crds, t, E, nu, Cb, Cs, J, B_kappa, loc_crds, B_gamma_MITC4, index_k_b, kx_mod=1.0, ky_mod=1.0):
        '''
        Returns the local stiffness matrix for bending stresses
        '''
        # Get the local coordiantes 
        new_xys,normal,normal_tri1,normal_tri2 = loc_crds(crds) 

        Cb_val = Cb(nu,E,t)
        Cs_val = Cs(nu,E,t)

        # Define the gauss point for numerical integration
        gp = 1/3**0.5

        # Get the determinant of the Jacobian matrix for each gauss pointing 
        # Doing this now will save us from doing it twice below
        J1 = jnp.linalg.det(J(new_xys,gp,gp))
        J2 = jnp.linalg.det(J(new_xys,-gp,gp))
        J3 = jnp.linalg.det(J(new_xys,-gp,-gp))
        J4 = jnp.linalg.det(J(new_xys,gp,-gp))


        # Get the bending B matrices for each gauss point   
        B1_kappa = B_kappa(new_xys,gp,gp,J)
        B2_kappa = B_kappa(new_xys,-gp,gp,J)
        B3_kappa = B_kappa(new_xys,-gp,-gp,J)
        B4_kappa = B_kappa(new_xys,gp,-gp,J)
        
        # Create the stiffness matrix with bending stiffness terms  
        # See Reference 1, Equation 5.94    
        k1 = (jnp.matmul(B1_kappa.T, jnp.matmul(Cb_val, B1_kappa))*J1 + 
             jnp.matmul(B2_kappa.T, jnp.matmul(Cb_val, B2_kappa))*J2 +  
             jnp.matmul(B3_kappa.T, jnp.matmul(Cb_val, B3_kappa))*J3 +  
             jnp.matmul(B4_kappa.T, jnp.matmul(Cb_val, B4_kappa))*J4)   
        
        # Get the MITC4 shear B matrices for each gauss point   
        B1_gamma = B_gamma_MITC4(new_xys,gp,gp,J)
        B2_gamma = B_gamma_MITC4(new_xys,-gp,gp,J)
        B3_gamma = B_gamma_MITC4(new_xys,-gp,-gp,J)
        B4_gamma = B_gamma_MITC4(new_xys,gp,-gp,J)
        
        # Alternatively the shear B matrix below could be used. However, this matrix is prone to    
        # shear locking and will overestimate the stiffness.    
        # B1 = self.B_gamma(gp, gp) 
        # B2 = self.B_gamma(-gp, gp)    
        # B3 = self.B_gamma(-gp, -gp)   
        # B4 = self.B_gamma(gp, -gp)    
        # Add shear stiffness terms to the stiffness matrix 
        k2 = (jnp.matmul(B1_gamma.T, jnp.matmul(Cs_val, B1_gamma))*J1 + 
              jnp.matmul(B2_gamma.T, jnp.matmul(Cs_val, B2_gamma))*J2 + 
              jnp.matmul(B3_gamma.T, jnp.matmul(Cs_val, B3_gamma))*J3 + 
              jnp.matmul(B4_gamma.T, jnp.matmul(Cs_val, B4_gamma))*J4)  
        
        k = k1 + k2 

        k_rz = jnp.min(jnp.abs(jnp.array([k[1,1],k[2,2],k[4,4],k[5,5],k[7,7],k[8,8],k[10,10],k[11,11]])))/1000
        
        # Initialize the expanded stiffness matrix to all zeros
        k_exp = jnp.zeros((24, 24))

        #Get the indices
        m_arr,n_arr,i_arr,j_arr = index_k_b() # get the arrays for indices

        #Update k_exp from k
        k_exp = k_exp.at[m_arr,n_arr].set(k[i_arr,j_arr])  

        # Add the drilling degree of freedom's weak spring
        k_rz_i = np.array([5,11,17,23],dtype='int32')
        k_rz_j = np.array([5,11,17,23],dtype='int32')
        k_rz_vec = k_rz*np.ones(4)
        k_exp = k_exp.at[k_rz_i, k_rz_j].set(k_rz_vec)

        return k_exp

    @staticmethod
    def index_k_m():
        '''
        In JAX, for-loops are very slow.
        It is better to create an array for the indices without tracing in JAX and then assign the values to the array compactly 
        with array programming. 
        We go through this for loop using standard numpy -> static operations, non-traced
        
        ------
        This is for the local stiffness matrix for membrane (in-plane) stresses (k_m)
        '''
        # Step through each term in the unexpanded stiffness matrix
        # i = Unexpanded matrix row
        i_vec = np.arange(8,dtype=np.int32)
        j_vec = np.arange(8,dtype=np.int32)
        i_arr,j_arr = np.meshgrid(i_vec,j_vec,indexing='ij')

        m_arr = np.array([[ 0,  0,  0,  0,  0,  0,  0,  0],
       [ 1,  1,  1,  1,  1,  1,  1,  1],
       [ 6,  6,  6,  6,  6,  6,  6,  6],
       [ 7,  7,  7,  7,  7,  7,  7,  7],
       [12, 12, 12, 12, 12, 12, 12, 12],
       [13, 13, 13, 13, 13, 13, 13, 13],
       [18, 18, 18, 18, 18, 18, 18, 18],
       [19, 19, 19, 19, 19, 19, 19, 19]])
        
        n_arr = np.array([[ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19],
       [ 0,  1,  6,  7, 12, 13, 18, 19]])

        return m_arr,n_arr,i_arr,j_arr
    

    @staticmethod
    def k_m(crds, t, E, nu, loc_crds, Cm, B_m, J, index_k_m, kx_mod=1.0, ky_mod=1.0):
        '''
        Returns the local stiffness matrix for membrane (in-plane) stresses.
        Plane stress is assumed
        '''
        # Get the local coordiantes 
        new_xys,normal,normal_tri1,normal_tri2 = loc_crds(crds) 

        Cm_val = Cm(nu,E,kx_mod,ky_mod)

        # Define the gauss point for numerical integration
        gp = 1/3**0.5

        # Get the membrane B matrices for each gauss point
        # Doing this now will save us from doing it twice below
        B1 = B_m(new_xys, gp, gp, J)
        B2 = B_m(new_xys, -gp, gp, J)
        B3 = B_m(new_xys, -gp, -gp, J)
        B4 = B_m(new_xys, gp, -gp, J)

        # See reference 1 at the bottom of page 353, and reference 2 page 466
        J1 = jnp.linalg.det(J(new_xys,gp,gp))
        J2 = jnp.linalg.det(J(new_xys,-gp,gp))
        J3 = jnp.linalg.det(J(new_xys,-gp,-gp))
        J4 = jnp.linalg.det(J(new_xys,gp,-gp))
        k = t*(jnp.matmul(B1.T, jnp.matmul(Cm_val, B1))*J1 +
               jnp.matmul(B2.T, jnp.matmul(Cm_val, B2))*J2 +
               jnp.matmul(B3.T, jnp.matmul(Cm_val, B3))*J3 +
               jnp.matmul(B4.T, jnp.matmul(Cm_val, B4))*J4)
        
        k_exp = jnp.zeros((24, 24))

        m_arr,n_arr,i_arr,j_arr = index_k_m()  # get the indices for assignment
        k_exp = k_exp.at[m_arr,n_arr].set(k[i_arr,j_arr]) 
        
        return k_exp
    
    @staticmethod
    def element_K_quad(crds, t, E, nu, kx_mod, ky_mod):
        '''
        Given the attributes of a quad. Return element's stiffness matrix in global coordinate system.
        '''
        ele_Km = Quad.k_m(crds, t, E, nu, Quad.loc_crds, Quad.Cm, Quad.B_m, Quad.J, Quad.index_k_m, kx_mod, ky_mod) # Element's stiffness matrix (membrane), before coordinate transformation.
        ele_Kb = Quad.k_b(crds, t, E, nu, Quad.Cb, Quad.Cs, Quad.J, Quad.B_kappa, Quad.loc_crds, Quad.B_gamma_MITC4, Quad.index_k_b, kx_mod=1.0, ky_mod=1.0) # Element's stiffness matrix (bending), before coordinate transformation.
        ele_K = ele_Km + ele_Kb #Sum bending & membrane contribution
        ele_T = Quad.T(crds) # Orthogonal coordinate transformation matrix (T^-1 = T.T)
        ele_K_global = ele_T.T @ ele_K @ ele_T
        return ele_K_global

    @staticmethod
    def element_K_quad_local(crds, t, E, nu, kx_mod, ky_mod):
        '''
        Given the attributes of a quad. Return element's stiffness matrix in local coordinate system.
        '''
        ele_Km = Quad.k_m(crds, t, E, nu, Quad.loc_crds, Quad.Cm, Quad.B_m, Quad.J, Quad.index_k_m, kx_mod, ky_mod) # Element's stiffness matrix (membrane), before coordinate transformation.
        ele_Kb = Quad.k_b(crds, t, E, nu, Quad.Cb, Quad.Cs, Quad.J, Quad.B_kappa, Quad.loc_crds, Quad.B_gamma_MITC4, Quad.index_k_b, kx_mod=1.0, ky_mod=1.0) # Element's stiffness matrix (bending), before coordinate transformation.
        ele_K = ele_Km + ele_Kb #Sum bending & membrane contribution
        return ele_K

    @staticmethod
    def element_K_quad_indices(i_nodeTag,j_nodeTag,m_nodeTag,n_nodeTag):
        '''
        Given the node tags of a quad shell, return the corresponding indices (rows, columns) of this quad in the global stiffness matrix.
        '''
        offsets = jnp.arange(6, dtype=jnp.int32)
        i_tag = jnp.asarray(i_nodeTag, dtype=jnp.int32)
        j_tag = jnp.asarray(j_nodeTag, dtype=jnp.int32)
        m_tag = jnp.asarray(m_nodeTag, dtype=jnp.int32)
        n_tag = jnp.asarray(n_nodeTag, dtype=jnp.int32)
        indices_dof = jnp.hstack((i_tag * 6 + offsets, j_tag * 6 + offsets, m_tag * 6 + offsets, n_tag * 6 + offsets)) #indices representing the dofs of this quad
        rows,cols = jnp.meshgrid(indices_dof,indices_dof,indexing='ij')#rows and columns
        indices = jnp.vstack((rows.ravel(),cols.ravel())).T #indices in global stiffness matrix
        return indices

    #--------------------------------------------
    # The following methods are 'vmapped' (vectorized)
    # that are used to output attributes for ALL quad-shells in the system
    #--------------------------------------------

    @staticmethod
    @jit
    def K_local_quad(node_crds,prop,cnct):
        '''
        Return ndarray that stores the local stiffness matrix of all quads.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        prop:
            ndarray storing all sectional properties, shape 0 is n_quad:t, E, nu, kx_mod, ky_mod

        cnct:
            ndarray storing the connectivity matrix, shape of (n_quad,4)

        
        Returns:
        ------
        k_local: ndarray of shape (n_quad,24,24)
        '''
        # 1D array of sectional properties
        ts = prop[:,0] 
        Es = prop[:,1] 
        nus = prop[:,2] 
        kx_mods = prop[:,3] 
        ky_mods = prop[:,4] 

        # Connectivity matrix
        i_nodeTags = cnct[:,0] # i-node tags
        j_nodeTags = cnct[:,1] # j-node tags
        m_nodeTags = cnct[:,2] # m-node tags
        n_nodeTags = cnct[:,3] # n-node tags

        # Convert nodal coordinates to quad coordinates
        i_crds = node_crds[i_nodeTags,:] #shape of (n_quad,3)
        j_crds = node_crds[j_nodeTags,:] #shape of (n_quad,3)
        m_crds = node_crds[m_nodeTags,:] #shape of (n_quad,3)
        n_crds = node_crds[n_nodeTags,:] #shape of (n_quad,3)
        e_crds = jnp.hstack((i_crds,j_crds,m_crds,n_crds)) #shape of (n_quad,12)

        return vmap(Quad.element_K_quad_local)(e_crds,ts,Es,nus,kx_mods,ky_mods)

    @staticmethod
    @jit
    def T_quad(node_crds,cnct):
        '''
        Return ndarray that stores all the coordinate transformation matrix of all quads.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        cnct:
            ndarray storing the connectivity matrix, shape of (n_quad,4)

        
        Returns:
        ------
        T: ndarray of shape (n_quad,24,24)
        '''
        # Connectivity matrix
        i_nodeTags = cnct[:,0] # i-node tags
        j_nodeTags = cnct[:,1] # j-node tags
        m_nodeTags = cnct[:,2] # m-node tags
        n_nodeTags = cnct[:,3] # n-node tags

        # Convert nodal coordinates to quad coordinates
        i_crds = node_crds[i_nodeTags,:] #shape of (n_quad,3)
        j_crds = node_crds[j_nodeTags,:] #shape of (n_quad,3)
        m_crds = node_crds[m_nodeTags,:] #shape of (n_quad,3)
        n_crds = node_crds[n_nodeTags,:] #shape of (n_quad,3)
        e_crds = jnp.hstack((i_crds,j_crds,m_crds,n_crds)) #shape of (n_quad,12)

        return vmap(Quad.T,in_axes=(0))(e_crds)

    @staticmethod
    @partial(jit,static_argnums=(3))
    def K_quad(node_crds,prop,cnct,ndof):
        '''
        Return the global stiffness contribution of quads in JAX's sparse BCOO format.

        Parameters:
        ----------
        node_crds:
            ndarray storing nodal coordinates, shape of (n_node,3)

        prop:
            ndarray storing all sectional properties, shape 0 is n_quad

        cnct:
            ndarray storing the connectivity matrix, shape of (n_quad,4)
        
        ndof:
            number of dof in the system, int
        
        Returns:
        ------
        K:
            jax.experimental.sparse.BCOO matrix
        '''
        # 1D array of sectional properties: t, E, nu, kx_mod, ky_mod
        ts = prop[:,0] # Thickness
        Es = prop[:,1] # Young's modulus
        nus = prop[:,2] # Poison's ratio
        kx_mods = prop[:,3] # Stiffness modification coefficient, along x
        ky_mods = prop[:,4] # Stiffness modification coefficient, along y


        # Connectivity matrix
        i_nodeTags = cnct[:,0] # i-node tags
        j_nodeTags = cnct[:,1] # j-node tags
        m_nodeTags = cnct[:,2] # m-node tags
        n_nodeTags = cnct[:,3] # n-node tags

        # Convert nodal coordinates to quad coordinates
        i_crds = node_crds[i_nodeTags,:] #shape of (n_quad,3)
        j_crds = node_crds[j_nodeTags,:] #shape of (n_quad,3)
        m_crds = node_crds[m_nodeTags,:] #shape of (n_quad,3)
        n_crds = node_crds[n_nodeTags,:] #shape of (n_quad,3)
        
        e_crds = jnp.hstack((i_crds,j_crds,m_crds,n_crds)) #shape of (n_quad,12)

        data = jnp.ravel(vmap(Quad.element_K_quad)(e_crds,ts,Es,nus,kx_mods,ky_mods))  #Get the stiffness values, raveled
        data = data.reshape(-1) # re-dimension the data to 1darray (576*n_quad,)
        indices = vmap(Quad.element_K_quad_indices)(i_nodeTags,j_nodeTags,m_nodeTags,n_nodeTags) # Get the indices
        indices = indices.reshape(-1,2) #re-dimension to 2darray of shape (576*n_quad,2)
        K= sparse.BCOO((data,indices),shape=(ndof,ndof))
        return K

    @staticmethod
    def element_body_pressure_quad(crds, t, rho, pressure, gravity_vec):
        """
        Consistent 2x2 Gauss-quadrature translational nodal forces (shape (4, 3))
        for a MITC4 Quad element under body gravity_vec and normal surface pressure.
        Positive `pressure` acts along the element's local +z unit normal (right-hand rule).
        """
        new_xys, normal, _, _ = Quad.loc_crds(crds)
        gp = 1.0 / jnp.sqrt(3.0)
        gps = jnp.array([[gp, gp], [-gp, gp], [-gp, -gp], [gp, -gp]])

        def gp_nodal_areas(rs):
            r, s = rs[0], rs[1]
            det_j = jnp.linalg.det(Quad.J(new_xys, r, s))
            dA = jnp.where(det_j >= 0.0, det_j, -det_j)
            N = 0.25 * jnp.array([
                (1.0 + r) * (1.0 + s),
                (1.0 - r) * (1.0 + s),
                (1.0 - r) * (1.0 - s),
                (1.0 + r) * (1.0 - s),
            ])
            return N * dA

        nodal_areas = jnp.sum(vmap(gp_nodal_areas)(gps), axis=0)  # shape (4,)
        traction = rho * t * gravity_vec + pressure * normal  # force per unit area, shape (3,)
        return nodal_areas[:, None] * traction[None, :]  # shape (4, 3)

    @staticmethod
    @partial(jit, static_argnums=(5,))
    def f_body_pressure_quad(node_crds, prop, rhos, pressures, cnct, ndof, gravity_vec):
        """Assemble global self-weight + normal pressure load vector of shape (ndof,) for all Quad elements."""
        ts = prop[:, 0]
        i_tags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_tags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        m_tags = jnp.asarray(cnct[:, 2], dtype=jnp.int32)
        n_tags = jnp.asarray(cnct[:, 3], dtype=jnp.int32)
        e_crds = jnp.hstack((
            node_crds[i_tags, :],
            node_crds[j_tags, :],
            node_crds[m_tags, :],
            node_crds[n_tags, :],
        ))
        f_ele = vmap(Quad.element_body_pressure_quad, in_axes=(0, 0, 0, 0, None))(
            e_crds, ts, rhos, pressures, gravity_vec
        )  # shape (n_quad, 4, 3)
        offsets = jnp.arange(3, dtype=jnp.int32)
        node_tags = jnp.stack((i_tags, j_tags, m_tags, n_tags), axis=1)  # (n_quad, 4)
        dof_idx = node_tags[:, :, None] * 6 + offsets[None, None, :]  # (n_quad, 4, 3)
        return jnp.zeros((ndof,), dtype=node_crds.dtype).at[dof_idx.ravel()].add(f_ele.ravel())

    @staticmethod
    def element_M_quad_local(crds, t, rho, mass_type="consistent"):
        """
        Return 24x24 local Mindlin-Reissner shell mass matrix via 2x2 Gauss quadrature.
        Supports `mass_type='consistent'` and `mass_type='lumped'` (row-sum lumping).
        """
        if mass_type not in ("consistent", "lumped"):
            raise ValueError(f"Unknown mass_type '{mass_type}'. Expected 'consistent' or 'lumped'.")
        new_xys, _, _, _ = Quad.loc_crds(crds)
        gp = 1.0 / jnp.sqrt(3.0)
        gps = jnp.array([[gp, gp], [-gp, gp], [-gp, -gp], [gp, -gp]])

        def gp_mass_kernel(rs):
            r, s = rs[0], rs[1]
            det_j = jnp.linalg.det(Quad.J(new_xys, r, s))
            dA = jnp.abs(det_j)
            N = 0.25 * jnp.array([
                (1.0 + r) * (1.0 + s),
                (1.0 - r) * (1.0 + s),
                (1.0 - r) * (1.0 - s),
                (1.0 + r) * (1.0 - s),
            ])
            return jnp.outer(N, N) * dA

        G = jnp.sum(vmap(gp_mass_kernel)(gps), axis=0)  # (4, 4)
        if mass_type == "lumped":
            G = jnp.diag(jnp.sum(G, axis=1))

        m_trans = rho * t
        m_rot = rho * (t ** 3) / 12.0
        m_drill = 1e-6 * m_rot
        d6 = jnp.array([m_trans, m_trans, m_trans, m_rot, m_rot, m_drill], dtype=crds.dtype)
        return jnp.kron(G, jnp.diag(d6))

    @staticmethod
    def element_M_quad(crds, t, rho, mass_type="consistent"):
        """Return 24x24 global mass matrix of a MITC4 Quad shell element."""
        ele_M_local = Quad.element_M_quad_local(crds, t, rho, mass_type=mass_type)
        ele_T = Quad.T(crds)
        return ele_T.T @ ele_M_local @ ele_T

    @staticmethod
    @partial(jit, static_argnums=(4, 5))
    def M_quad(node_crds, prop, rhos, cnct, ndof, mass_type="consistent"):
        """Return global mass matrix contribution of all Quad elements in sparse BCOO format."""
        ts = prop[:, 0]
        i_tags = jnp.asarray(cnct[:, 0], dtype=jnp.int32)
        j_tags = jnp.asarray(cnct[:, 1], dtype=jnp.int32)
        m_tags = jnp.asarray(cnct[:, 2], dtype=jnp.int32)
        n_tags = jnp.asarray(cnct[:, 3], dtype=jnp.int32)
        e_crds = jnp.hstack((
            node_crds[i_tags, :],
            node_crds[j_tags, :],
            node_crds[m_tags, :],
            node_crds[n_tags, :],
        ))
        elem_fn = partial(Quad.element_M_quad, mass_type=mass_type)
        data = vmap(elem_fn)(e_crds, ts, rhos).reshape(-1)
        indices = vmap(Quad.element_K_quad_indices)(i_tags, j_tags, m_tags, n_tags).reshape(-1, 2)
        return sparse.BCOO((data, indices), shape=(ndof, ndof))