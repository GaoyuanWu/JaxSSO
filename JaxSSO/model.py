"""
Imperative object-oriented finite element modeling interface (`Model`, `Node`) for JaxSSO.

Provides methods for building meshes (`add_node`, `add_beamcol`, `add_truss`, `add_quad`),
applying supports, loads, and masses (`add_support`, `add_nodal_load`, `set_gravity`,
`add_quad_pressure`, `add_nodal_mass`), and running static (`solve`), modal (`modal_analysis`),
or transient (`transient_solve`) analysis.

For stateless, `jit`/`vmap`-composable functional workflows, convert a `Model` via
`JaxSSO.functional.from_model(model)` or construct `(FEMesh, FEParams)` directly with `from_arrays(...)`.
"""
#%%
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from .element import BeamCol,Truss,Quad
from . import solver,assemblemodel
from jax.tree_util import register_pytree_node_class


class Node():
    """
    3D finite element node container (6 DOFs per node: `[ux, uy, uz, rx, ry, rz]`).

    Attributes
    -----
    nodeTag: int 
        Tag/index of this node.
    X, Y, Z: float
        Global Cartesian coordinates of this node.
    """
    
    def __init__(self, nodeTag, X, Y, Z):
        self.nodeTag = nodeTag      # Index of this node
        self.X = X            # Global X coordinate
        self.Y = Y            # Global Y coordinate
        self.Z = Z            # Global Z coordinate

class Model():
    """
    Imperative finite element model for 3D frame, truss, and shell structures.
    """

    def __init__(self):
        """
        Initialize an empty `Model` instance.
        """

        self.nodes = {} #dictionary for the nodes: key is nodeTag, value is a list of [nodes_x,nodes_y,nodes_z]
        self.beamcols = {}    # dictionary for the beamcols: key is eleTag, value is a BeamCol object
        self.trusses = {}     # dictionary for the 3D trusses: key is eleTag, value is a Truss object
        self.quads = {} # dictionary for the MITC-4 quad shell elements: key is eleTag, value is a Quad object
        self.known_indices = [] #Storing the indices of the known dofs
        self.prescribed_dofs = {} # optional non-zero prescribed displacements {global_dof: value}
        self.f = {} #nodal loads
        self.nodal_mass_dict = {} # optional concentrated nodal masses {nodeTag: [mx, my, mz, Irx, Iry, Irz]}
        self.gravity = None # optional global gravity acceleration vector [gx, gy, gz]
        self.quad_surface_pressures = {} # optional normal surface pressures {quad_eleTag: pressure}
        self.u = None # FE results
        self.modal_result = None
        self.transient_result = None
        self._is_ready = False

    def add_node(self, nodeTag:int, X:float, Y:float, Z:float):
        """
        Add or update a node in the model.

        Parameters:
        -----
        nodeTag: int 
            Zero-based contiguous tag/index of this node.
        X, Y, Z: float
            Global Cartesian coordinates of this node.
        """
        key = int(nodeTag) #key
        attr = [X,Y,Z] #attributes
        self.nodes[key] = attr # Add the new node/updating an existing node to model
        self._is_ready = False

    def update_node(self, nodeTag:int, XYZ:int, value:float):
        '''
        Update the nodal coordinates.

        Parameters:
        -----
        nodeTag: int 
            the tag/index of the node you want to modify

        XYZ: int
            take a value from (0,1,2), indicating which coordinate (x or y or z) to modify
        
        value: float
            new value

        '''
        # Updating an existing node to model
        try:
            self.nodes[nodeTag][XYZ] = value
            self._is_ready = False
        except KeyError:
            print("Node {} does not exist in the model".format(nodeTag))

    def add_beamcol(self, eleTag:int, i_nodeTag:int, j_nodeTag:int, E:float, G:float,
                     Iy:float, Iz:float, J:float, A:float, rho:float=0.0):
        '''
        Adding/updating a beam-column element to the model
        '''
        new_beamcol = BeamCol(eleTag, i_nodeTag, j_nodeTag, E, G, Iy, Iz, J, A, rho=rho)
        self.beamcols[int(eleTag)] = new_beamcol
        self._is_ready = False

    def add_truss(self, eleTag:int, i_nodeTag:int, j_nodeTag:int, E:float, A:float, rho:float=0.0):
        '''
        Adding/updating a 3D truss element to the model
        
        Inputs
        ----------
        eleTag : int
            Index of this element
        i_nodeTag, j_nodeTag : int
            Start and end node tags
        E : float
            Young's modulus
        A : float
            Cross-sectional area
        rho : float, optional
            Material mass density (default 0.0)
        '''
        new_truss = Truss(eleTag, i_nodeTag, j_nodeTag, E, A, rho=rho)
        self.trusses[int(eleTag)] = new_truss
        self._is_ready = False
    
    def add_quad(self, eleTag:int, i_nodeTag:int, j_nodeTag:int, m_nodeTag:int, n_nodeTag:int, 
                t:float, E:float, nu:float, kx_mod=1.0, ky_mod=1.0, rho:float=0.0):
        '''
        Adding/updating a quad shell element to the model
        '''
        new_quad = Quad(eleTag, i_nodeTag, j_nodeTag, m_nodeTag, n_nodeTag, 
                t, E, nu, kx_mod, ky_mod, rho=rho)
        self.quads[int(eleTag)] = new_quad
        self._is_ready = False

    def set_gravity(self, gravity_vec=(0.0, 0.0, -9.81)):
        """Set the global gravity acceleration vector `[gx, gy, gz]` for element self-weight."""
        self.gravity = None if gravity_vec is None else [float(gravity_vec[0]), float(gravity_vec[1]), float(gravity_vec[2])]
        self._is_ready = False

    def add_quad_pressure(self, eleTag:int, pressure:float):
        """Apply a normal surface pressure to a Quad element (positive along local +z normal)."""
        self.quad_surface_pressures[int(eleTag)] = float(pressure)
        self._is_ready = False
    
    def add_support(self, nodeTag, active_supports=[1,1,1,1,1,1], values=None):
        '''
        Adding nodal support in the model (with optional prescribed displacements `values`).
        
        Parameters
        -----
        nodeTag: int
            The index of the node.
        
        active_supports: list, 1darray
            Whether the support for [X,Y,Z,RX,RY,RZ] is active (1 active, 0 free).

        values: optional sequence of 6 floats
            Prescribed displacements `[ux, uy, uz, rx, ry, rz]` at active support DOFs.
            Defaults to homogeneous zero supports when `None`.
        '''
        dofs = int(nodeTag) * 6 + np.arange(6, dtype=np.int32)
        active_arr = np.asarray(active_supports, dtype=np.int32)
        where_active = np.argwhere(active_arr == 1).ravel()
        self.known_indices.extend(dofs[where_active].tolist())
        if values is not None:
            vals_arr = np.asarray(values, dtype=float)
            for k in where_active:
                self.prescribed_dofs[int(dofs[k])] = float(vals_arr[k])
        self._is_ready = False

    def add_nodal_load(self,nodeTag,nodal_load=[0.0,0.0,0.0,0.0,0.0,0.0]):
        '''
        Adding a nodal load to a node.
        '''
        self.f[int(nodeTag)] = nodal_load
        self._is_ready = False

    def add_nodal_mass(self, nodeTag: int, nodal_mass):
        """
        Add concentrated mass / rotary inertia at `nodeTag`.
        Accepts a scalar translational mass `m` (`[m, m, m, 0, 0, 0]`), a 3-sequence `[mx, my, mz]`,
        or a 6-sequence `[mx, my, mz, Irx, Iry, Irz]`.
        """
        arr = np.asarray(nodal_mass, dtype=float).ravel()
        if arr.size == 1:
            m6 = [float(arr[0]), float(arr[0]), float(arr[0]), 0.0, 0.0, 0.0]
        elif arr.size == 3:
            m6 = [float(arr[0]), float(arr[1]), float(arr[2]), 0.0, 0.0, 0.0]
        elif arr.size == 6:
            m6 = [float(x) for x in arr]
        else:
            raise ValueError(f"nodal_mass must have length 1, 3, or 6, got {arr.size}.")
        self.nodal_mass_dict[int(nodeTag)] = m6
        self._is_ready = False
    
    #-------------------------------------------------------------------------------
    # Warm up the model using 'model_ready' to 'freeze' the model ready for analysis
    # Will be fed to/modified by 'SSO_model' if doing optimization
    #-------------------------------------------------------------------------------
    
    def model_ready(self):
        '''
        Update attributes of the model, such as node_crds, loads, etc. Essential before conducting FEA or optimization.
        '''
        #Dof
        self.ndof = self.get_dofs()

        #Nodal coordinates
        self.crds = self.get_node_crds() 
        
        #Nodal loads
        self.nodal_loads = jnp.array(self.get_loads())

        #Boundary condition ids (auto-locks [rx, ry, rz] on pure-truss nodes)
        self.known_id, self.unknown_id = self.get_boundary_ids()
        self.dof_to_free = np.full(self.ndof, -1, dtype=np.int32)
        self.dof_to_free[self.unknown_id] = np.arange(len(self.unknown_id), dtype=np.int32)

        if self.prescribed_dofs and any(v != 0.0 for v in self.prescribed_dofs.values()):
            self.u_known = jnp.array(
                [self.prescribed_dofs.get(int(d), 0.0) for d in self.known_id],
                dtype=float,
            )
        else:
            self.u_known = None
                
        #Beamcols
        self.n_beamcol = len(self.beamcols)
        self.cnct_beamcols = self.get_cnct_beamcols()
        self.prop_beamcols = jnp.array(self.get_beamcols_cross_prop())
        self.rho_beamcols = self.get_beamcols_rho()

        #Trusses
        self.n_truss = len(self.trusses)
        self.cnct_trusses = self.get_cnct_trusses()
        self.prop_trusses = jnp.array(self.get_trusses_cross_prop())
        self.rho_trusses = self.get_trusses_rho()

        #Quads
        self.n_quad = len(self.quads)
        self.cnct_quads = self.get_cnct_quads()
        self.prop_quads = jnp.array(self.get_quads_cross_prop())
        self.rho_quads = self.get_quads_rho()
        self.quad_pressures = self.get_quads_pressure()

        #Concentrated nodal masses & Gravity
        self.nodal_masses = self.get_nodal_masses()
        self.gravity_vec = None if self.gravity is None else jnp.asarray(self.gravity, dtype=float)
        self._is_ready = True

    def get_node_crds(self):
        '''
        Get the coordinates of all nodes.
        Return a 2D array of shape (n_node,3)
        '''
        if not self.nodes:
            return jnp.zeros((0, 3), dtype=float)
        sorted_tags = sorted(self.nodes.keys())
        return jnp.asarray([self.nodes[k] for k in sorted_tags], dtype=float)
    
    def get_loads(self):
        '''
        Get the point nodal load vector in 1D of shape (n_node*6).
        '''
        dof = self.get_dofs()
        load = np.zeros(dof, dtype=float)
        for node, nodal_f in self.f.items():
            load[node*6:node*6+6] = nodal_f

        return load

    def get_boundary_ids(self):
        '''
        Return `(known_id, unknown_id)` DOF indices.
        Automatically restrains zero-stiffness rotational DOFs `[rx, ry, rz]` ONLY on nodes
        connected exclusively to `Truss` elements (leaving shared `BeamCol`/`Quad` nodes free to rotate).
        '''
        auto_locked_rot = []
        if self.trusses:
            bending_nodes = set()
            for bc in self.beamcols.values():
                bending_nodes.add(int(bc.i_nodeTag))
                bending_nodes.add(int(bc.j_nodeTag))
            for qd in self.quads.values():
                bending_nodes.update(
                    (int(qd.i_nodeTag), int(qd.j_nodeTag), int(qd.m_nodeTag), int(qd.n_nodeTag))
                )
            truss_nodes = set()
            for tr in self.trusses.values():
                truss_nodes.add(int(tr.i_nodeTag))
                truss_nodes.add(int(tr.j_nodeTag))
            for pure_truss_nid in sorted(truss_nodes - bending_nodes):
                base = pure_truss_nid * 6
                auto_locked_rot.extend((base + 3, base + 4, base + 5))

        combined_known = list(self.known_indices) + auto_locked_rot
        known_id = np.unique(np.asarray(combined_known, dtype=np.int32).ravel())
        all_indices = np.arange(6 * len(self.nodes), dtype=np.int32)
        unknown_id = np.setdiff1d(all_indices, known_id, assume_unique=True)
        return known_id, unknown_id

    def get_dofs(self):
        '''
        Get the dofs of the system.
        '''
        return len(self.nodes) * 6
    
    def get_cnct_beamcols(self):
        '''
        Get the connectivity matrix of beam-columns of shape (n_beamcol,2).
        '''
        if not self.beamcols:
            return np.zeros((0, 2), dtype=np.int32)
        ordered = [self.beamcols[k] for k in sorted(self.beamcols.keys())]
        return np.array([[bc.i_nodeTag, bc.j_nodeTag] for bc in ordered], dtype=np.int32)

    def get_cnct_trusses(self):
        """Get the connectivity matrix of trusses of shape `(n_truss, 2)`."""
        if not self.trusses:
            return np.zeros((0, 2), dtype=np.int32)
        ordered = [self.trusses[k] for k in sorted(self.trusses.keys())]
        return np.array([[tr.i_nodeTag, tr.j_nodeTag] for tr in ordered], dtype=np.int32)
    
    def get_cnct_quads(self):
        '''
        Get the connectivity matrix of quad elements of shape (n_quad,4).
        '''
        if not self.quads:
            return np.zeros((0, 4), dtype=np.int32)
        ordered = [self.quads[k] for k in sorted(self.quads.keys())]
        return np.array([[qd.i_nodeTag, qd.j_nodeTag, qd.m_nodeTag, qd.n_nodeTag] for qd in ordered], dtype=np.int32)
    
    def get_beamcols_cross_prop(self):
        '''
        Get cross-sectional properties: E, G, Iy, Iz, J, A of shape (n_beamcol,6).
        '''
        if not self.beamcols:
            return np.zeros((0, 6), dtype=float)
        ordered = [self.beamcols[k] for k in sorted(self.beamcols.keys())]
        return np.array([[bc.E, bc.G, bc.Iy, bc.Iz, bc.J, bc.A] for bc in ordered], dtype=float)

    def get_trusses_cross_prop(self):
        """Get cross-sectional properties `E, A` of trusses of shape `(n_truss, 2)`."""
        if not self.trusses:
            return np.zeros((0, 2), dtype=float)
        ordered = [self.trusses[k] for k in sorted(self.trusses.keys())]
        return np.array([[tr.E, tr.A] for tr in ordered], dtype=float)
    
    def get_quads_cross_prop(self):
        '''
        Get cross-sectional properties of quads: t, E, nu, kx_mod, ky_mod of shape (n_quad,5).
        '''
        if not self.quads:
            return np.zeros((0, 5), dtype=float)
        ordered = [self.quads[k] for k in sorted(self.quads.keys())]
        return np.array([[qd.t, qd.E, qd.nu, qd.kx_mod, qd.ky_mod] for qd in ordered], dtype=float)

    def get_beamcols_rho(self):
        if not self.beamcols:
            return None
        rhos = np.array([self.beamcols[k].rho for k in sorted(self.beamcols.keys())], dtype=float)
        return jnp.asarray(rhos) if np.any(rhos != 0.0) else None

    def get_trusses_rho(self):
        if not self.trusses:
            return None
        rhos = np.array([self.trusses[k].rho for k in sorted(self.trusses.keys())], dtype=float)
        return jnp.asarray(rhos) if np.any(rhos != 0.0) else None

    def get_quads_rho(self):
        if not self.quads:
            return None
        rhos = np.array([self.quads[k].rho for k in sorted(self.quads.keys())], dtype=float)
        return jnp.asarray(rhos) if np.any(rhos != 0.0) else None

    def get_quads_pressure(self):
        if not self.quads or not self.quad_surface_pressures:
            return None
        sorted_keys = sorted(self.quads.keys())
        press = np.array([self.quad_surface_pressures.get(k, 0.0) for k in sorted_keys], dtype=float)
        return jnp.asarray(press) if np.any(press != 0.0) else None

    def get_nodal_masses(self):
        if not self.nodes or not self.nodal_mass_dict:
            return None
        dof = self.get_dofs()
        masses = np.zeros(dof, dtype=float)
        for node, m6 in self.nodal_mass_dict.items():
            masses[int(node) * 6 : int(node) * 6 + 6] = m6
        return jnp.asarray(masses) if np.any(masses != 0.0) else None
    
    def select_solver(self, which_solver, enforce_scipy_sparse=True, bc_method='partitioned'):
        """
        Return the linear solver callable matching `(which_solver, bc_method)`.

        Active default: `bc_method='partitioned'` (`'sparse'`, `'cg'`, or `'dense'` SPD free-DOF solvers).
        Legacy compatibility: `bc_method='augmented'` (Lagrange-multiplier saddle-point solvers; uses
        `enforce_scipy_sparse` when `which_solver='sparse'`).
        """
        if bc_method == 'partitioned':
            if which_solver == 'dense':
                return solver.dense_partitioned_solve
            elif which_solver == 'sparse':
                return solver.sci_partitioned_solve
            elif which_solver == 'cg':
                return solver.cg_partitioned_solve
            else:
                raise ValueError(f"Unknown solver '{which_solver}'. Expected 'dense', 'sparse', or 'cg'.")
        elif bc_method == 'augmented':
            if which_solver == 'dense':
                return solver.jax_dense_solve
            elif which_solver == 'sparse':
                if enforce_scipy_sparse or jax.default_backend() != 'gpu':
                    return solver.sci_sparse_solve
                return solver.jax_sparse_solve
            else:
                raise ValueError(f"Solver '{which_solver}' is not supported with bc_method='augmented'; use 'partitioned'.")
        else:
            raise ValueError(f"Unknown bc_method '{bc_method}'. Expected 'partitioned' or 'augmented'.")

    def solve(self, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        """
        Solve the linear FEA system to obtain the global displacement vector `self.u`.

        Parameters:
            which_solver: str
                `'sparse'` (cached SuperLU, default), `'cg'` (native JAX Conjugate Gradient), or `'dense'`.
            enforce_scipy_sparse: bool
                [Legacy] Only used when `bc_method='augmented'` and `which_solver='sparse'`.
            bc_method: str
                `'partitioned'` (active SPD free-DOF solve, default) or `'augmented'` (legacy Lagrange multipliers).
        """
        if not self._is_ready:
            self.model_ready()

        solver_fea = self.select_solver(which_solver, enforce_scipy_sparse, bc_method=bc_method)

        if bc_method == 'partitioned':
            K_bcoo = assemblemodel.model_K(self)
            loads = assemblemodel.model_total_loads(self)
            K_uu, b_free = assemblemodel.partition_system(
                K_bcoo, loads, self.unknown_id, self.known_id, self.dof_to_free, u_known=self.u_known
            )
            u_free = solver_fea(K_uu, b_free)
            self.u = assemblemodel.reconstruct_u(
                u_free, self.ndof, self.unknown_id, self.known_id, u_known=self.u_known
            )
        else:
            K_bcoo = assemblemodel.model_K(self)
            K_aug = assemblemodel.model_K_aug(self)
            f_aug = assemblemodel.model_f_aug(self, K_bcoo=K_bcoo)
            self.u = solver_fea(K_aug, f_aug)[:self.ndof]
    

    def strain_energy(self):
        """Compute total elastic strain energy `0.5 * u^T K u` after `solve()` has been called."""
        if self.u is not None:
            K_bcoo = assemblemodel.model_K(self)
            return 0.5 * jnp.dot(self.u, assemblemodel.sparse_matvec(K_bcoo, self.u))
        else:
            print("Model has not been analyzed yet.")

    def modal_analysis(self, n_modes: int = 6, mass_type: str = "consistent", which_solver: str = "sparse"):
        """Compute the lowest `n_modes` natural frequencies and mode shapes, storing `self.modal_result`."""
        from . import dynamics, functional

        mesh, params = functional.from_model(self)
        self.modal_result = dynamics.modal_solve(
            mesh, params, n_modes=n_modes, mass_type=mass_type, which_solver=which_solver
        )
        return self.modal_result

    def transient_solve(
        self,
        dt: float,
        f_t=None,
        ground_accel=None,
        alpha_m: float = 0.0,
        beta_k: float = 0.0,
        u0=None,
        v0=None,
        mass_type: str = "consistent",
        beta: float = 0.25,
        gamma: float = 0.5,
        which_solver: str = "sparse",
    ):
        """Run Newmark-beta transient dynamic integration, storing and returning `self.transient_result`."""
        from . import dynamics, functional

        mesh, params = functional.from_model(self)
        self.transient_result = dynamics.newmark_solve(
            mesh,
            params,
            dt=dt,
            f_t=f_t,
            ground_accel=ground_accel,
            alpha_m=alpha_m,
            beta_k=beta_k,
            u0=u0,
            v0=v0,
            mass_type=mass_type,
            beta=beta,
            gamma=gamma,
            which_solver=which_solver,
        )
        return self.transient_result