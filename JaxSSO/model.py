'''
A module that helps to build the model for FEA.
Functions for: adding nodes, adding supports, adding loads, etc.
'''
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
    Create a node.

    Attributes
    -----
    nodeTag: int 
        the tag/index of this node
    X, Y, Z: float
        the coordinates of thie node

    """
    
    def __init__(self, nodeTag, X, Y, Z):
        self.nodeTag = nodeTag      # Index of this node
        self.X = X            # Global X coordinate
        self.Y = Y            # Global Y coordinate
        self.Z = Z            # Global Z coordinate

class Model():
    '''
    The FE model yet to be analyzed.
    '''

    def __init__(self):
        """
        Initialize a 'Model' object.

        """

        self.nodes = {} #dictionary for the nodes: key is nodeTag, value is a list of [nodes_x,nodes_y,nodes_z]
        self.beamcols = {}    # dictionary for the beamcols: key is eleTag, value is a BeamCol object
        #self.trusses = {}    # Trusses in the system, TODO: NOT YET IMPLEMENTED
        self.quads = {} # dictionary for the MITC-4 quad shell elements: key is eleTag, value is a Quad object
        #self.elements = {} #including all the elements, TODO
        self.known_indices = [] #Storing the indices of the known dofs
        self.f = {} #nodal loads
        self.u = None # FE results
        self._is_ready = False

    def add_node(self, nodeTag:int, X:float, Y:float, Z:float):
        '''
        Add a node to the model.

        Parameters:
        -----
        nodeTag: int 
            the tag/index of this node

        X, Y, Z: float
            the coordinates of thie node

        '''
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
                     Iy:float, Iz:float, J:float, A:float):
        '''
        Adding/updating a beam-column element to the model
        
        Inputs
        ----------
        eleTag : int
            Index of this element

        i_nodeTag : int
            The tag of the i-node (start node).

        j_nodeTags : int
            The tag of the j-node (end node).

        E: float
            Young's modulus

        G: float
            Shear modulus

        Iy,Iz: float
            Moment of inertia about local y and local z axis

        J: float
            Torsional moment of inertia of cross section

        A: float
            Area of cross section
        '''
        #Create/update a beam-column and save it to the dictionary
        new_beamcol = BeamCol(eleTag, i_nodeTag, j_nodeTag, E, G, Iy, Iz, J, A)
        self.beamcols[int(eleTag)] = new_beamcol
        self._is_ready = False

    def add_truss(self, eleTag:int, i_nodeTag:int, j_nodeTag:int, E:float, A:float):
        '''
        Adding/updating a truss element to the model
        
        Inputs
        ----------
        eleTag : int
            Index of this element

        i_nodeTag : int
            The tag of the i-node (start node).

        j_nodeTags : int
            The tag of the j-node (end node).

        E: float
            Young's modulus

        A: float
            Area of cross section
        '''
        pass
    
    def add_quad(self, eleTag:int, i_nodeTag:int, j_nodeTag:int, m_nodeTag:int, n_nodeTag:int, 
                t:float, E:float, nu:float, kx_mod=1.0, ky_mod=1.0):
        '''
        Adding/updating a quad shell element to the model
        
        Inputs
        ----------
        eleTag : int
            Index of this element

        i_nodeTag,j_nodeTag,m_nodeTag,n_nodeTag : int
            The tag of the node of the quad

        t: float
            Thickness of the quad

        E: float
            Young's modulus
        
        nu: float
            Poisson's ratio
        
        kx_mod, ky_mod: float
            Stiffness modification factor
        '''
        #Create/update a quad shell element and save it to the dictionary
        new_quad = Quad(eleTag, i_nodeTag, j_nodeTag, m_nodeTag, n_nodeTag, 
                t, E, nu, kx_mod, ky_mod)
        self.quads[int(eleTag)] = new_quad
        self._is_ready = False
    
    def add_support(self,nodeTag,active_supports=[1,1,1,1,1,1]):
        '''
        Adding nodal support in the model.
        
        Parameters
        -----
        nodeTag: int
            The index of the node.
        
        active_supports: list, 1darray
            Whether the support for [X,Y,Z,RX,RY,RZ] is active.
            1 is active, 0 is deactivated.
            Default is fixed.
        '''
        dofs = int(nodeTag) * 6 + np.arange(6, dtype=np.int32)
        active_supports = np.asarray(active_supports, dtype=np.int32) #convert to standard np.array
        where_active = np.argwhere(active_supports==1).ravel() #which dofs are active
        self.known_indices.extend(dofs[where_active].tolist()) #append to the global list
        self._is_ready = False

    def add_nodal_load(self,nodeTag,nodal_load=[0.0,0.0,0.0,0.0,0.0,0.0]):
        '''
        Adding a nodal load to a node.

        Parameters
        -----
        nodeTag: int
            The index of the node.
        
        nodal_load: list
            The applied nodal load in the order of [fx,fy,fz,mx,my,mz]
        '''
        self.f[int(nodeTag)] = nodal_load
        self._is_ready = False
    
    #-------------------------------------------------------------------------------
    # Warm up the model using 'model_ready' to 'freeze' the model ready for analysis
    # Will be fed to/modified by 'SSO_model' if doing optimization
    #-------------------------------------------------------------------------------
    
    def model_ready(self):
        '''
        Update attributes of the model, such as node_crds, loads, etc. Essential before conducting FEA or optimization.
        '''
                
        #Nodal coordinates
        self.crds = self.get_node_crds() 
        
        #Nodal loads
        self.nodal_loads = jnp.array(self.get_loads()) #jnp.conversion needed

        #Boundary condition ids
        self.known_id,self.unknown_id = self.get_boundary_ids()

        #Dof
        self.ndof = self.get_dofs()
                
        #Beamcols
        self.n_beamcol = len(self.beamcols)
        self.cnct_beamcols = self.get_cnct_beamcols()
        self.prop_beamcols = jnp.array(self.get_beamcols_cross_prop())

        #Quads
        self.n_quad = len(self.quads)
        self.cnct_quads = self.get_cnct_quads()
        self.prop_quads = jnp.array(self.get_quads_cross_prop())        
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
        Get the load vector in 1D.
        Return a 1D array of shape (n_node*6)
        '''
        dof = self.get_dofs()
        load = np.zeros(dof, dtype=float)
        for node, nodal_f in self.f.items():
            load[node*6:node*6+6] = nodal_f

        return load

    def get_boundary_ids(self):
        '''
        Return the indices of unknown and known dof-displacement based on the boundary conditions.
        
        Returns
        ------
        known_indices: ndarray 
            indices of displacement that are known. 
        
        unknown_indices: ndarray
            indices of unknown displacement
        '''
        known_id = np.unique(np.asarray(self.known_indices, dtype=np.int32).ravel())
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
        Get the connectivity matrix of beam-columns.
        Return a 2D array of shape (n_beamcol,2)
        '''
        if not self.beamcols:
            return np.zeros((0, 2), dtype=np.int32)
        ordered = [self.beamcols[k] for k in sorted(self.beamcols.keys())]
        return np.array([[bc.i_nodeTag, bc.j_nodeTag] for bc in ordered], dtype=np.int32)
    
    def get_cnct_quads(self):
        '''
        Get the connectivity matrix of quad elements.
        Return a 2D array of shape (n_quad,4)
        '''
        if not self.quads:
            return np.zeros((0, 4), dtype=np.int32)
        ordered = [self.quads[k] for k in sorted(self.quads.keys())]
        return np.array([[qd.i_nodeTag, qd.j_nodeTag, qd.m_nodeTag, qd.n_nodeTag] for qd in ordered], dtype=np.int32)
    
    def get_beamcols_cross_prop(self):
        '''
        Get cross-sectional properties: E, G, Iy, Iz, J, A
        Return a 2D array of shape (n_beamcol,6)
        '''
        if not self.beamcols:
            return np.zeros((0, 6), dtype=float)
        ordered = [self.beamcols[k] for k in sorted(self.beamcols.keys())]
        return np.array([[bc.E, bc.G, bc.Iy, bc.Iz, bc.J, bc.A] for bc in ordered], dtype=float)
    
    def get_quads_cross_prop(self):
        '''
        Get cross-sectional properties of quads: t, E, nu, kx_mod, ky_mod
        Return a 2D array of shape (n_quad,5)
        '''
        if not self.quads:
            return np.zeros((0, 5), dtype=float)
        ordered = [self.quads[k] for k in sorted(self.quads.keys())]
        return np.array([[qd.t, qd.E, qd.nu, qd.kx_mod, qd.ky_mod] for qd in ordered], dtype=float)
    
    def select_solver(self,which_solver,enforce_scipy_sparse):
        '''
        Determine which solver to use
        '''
        if which_solver == 'dense':
            return solver.jax_dense_solve
        elif which_solver == 'sparse':
            if enforce_scipy_sparse:
                return solver.sci_sparse_solve
            else:
                if jax.default_backend() == 'gpu':
                    return solver.jax_sparse_solve
                else:
                    print("Cannot use JAX's sparse solver on non-GPU backend; falling back to SciPy sparse solver")
                    return solver.sci_sparse_solve
        else:
            raise ValueError(f"Unknown solver '{which_solver}'. Expected 'dense' or 'sparse'.")

    def solve(self,which_solver='sparse',enforce_scipy_sparse = True):
        '''
        Solve the linear system to obtain the displacement vector.
        The solver depends on the devices being used:
            Dense:
                cpu & gpu: jax.numpy's dense solve
            Sparse:
                cpu: original scipy's spsolve
                gpu: jax.experimental.sparse.linalg.spsolve
        
        Parameters:
            which_solver: str, either 'sparse' or 'dense'.
            enforce_scipy_sparse: bool, True if using scipy's sparse solver no matter what device is being used
        '''
        if not self._is_ready:
            self.model_ready()
        K_aug = assemblemodel.model_K_aug(self) #LHS
        f_aug = assemblemodel.model_f_aug(self) #RHS
        ndof = self.get_dofs() #number of dofs in the system
        solver_fea = self.select_solver(which_solver,enforce_scipy_sparse)
        self.u = solver_fea(K_aug,f_aug)[:ndof]
    

    def strain_energy(self):
        if self.u is not None:
            return 0.5 * self.nodal_loads @ self.u
        else:
            print("Model has not been analyzed yet.")