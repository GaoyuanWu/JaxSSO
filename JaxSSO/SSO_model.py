'''
The optimization module of JAX-FEA: "SSO" for structural shape optimization.

Setting the parameters.
Update the finite element model using the parameters.
Set the loss function.
Calculate the sensitivity.
Conduct the optimization
'''
#%%
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import jax.numpy as jnp
from jax import vmap,jit,jacfwd,jacrev,grad,value_and_grad
from jax.experimental import sparse
from functools import partial
import jax.tree_util

from . import assemblemodel,solver

#------------------------------------------
# Parameter types
# Node coordinate, X
# Node coordinate, Y
# Node coordinate, Z
# ... more to come
#------------------------------------------

#%%
class NodeParameter():
    '''
    A class for the pararmeters of the optimization for nodes.

    Parameters
    --------
    nodetag: int
        The node tag.
    
    X_Y_Z: int
        Which node-coordinate is the parameter.
        0:X, 1:Y, 2:Z
    
    upper_bound: float
        Upper bound of this parameter
    
    lower_bound: float
        Lower 
    '''
    def __init__(self,nodetag,X_Y_Z=2,upper_bound=None,lower_bound=None):

        self.tag = nodetag
        self.XYZ = X_Y_Z
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound

class ElementParameter():
    '''
    A class for the pararmeters of the optimization for elements.

    Parameters
    --------
    ele_tag: int
        The element tag.
    
    ele_type: int
        'BeamCol': 0
        'Quad': 1
        'Truss': 2
    
    prop_type: int
        Which element property is the parameter.
        For BeamCol: int from 0 to 5 (E, G, Iy, Iz, J, A)
        For Quad: int from 0 to 4 (t, E, nu, kx_mod, ky_mod)
        For Truss: int from 0 to 1 (E, A)

    upper_bound: float
        Upper bound of this parameter
    
    lower_bound: float
        Lower 
    '''
    def __init__(self,eletag,ele_type = 0,prop_type = 0,upper_bound=None,lower_bound=None):

        self.tag = eletag
        self.type = ele_type
        self.prop = prop_type
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound

class SSO_model():
    """
    Using optimization parameters to update the FE model.

    Parameters:
        1. Nodal coordinates
        2. Connectivity for elements
        3. Elemental properties
    SSO_model inherits these properties and update them based on the design parameters

    Conduct FEA and adjoint sensitivty analysis.
    """
    def __init__(self,model):
        '''
        Initialize a 'SSO_model.SSO_model' object, based on the initial 'model.Model' object.
        '''

        self.model  = model #Model

        #Attributes related to optimization parameters
        self.nodeparameters_tags = [] #list containing the nodal tags of node parameters
        self.nodeparameters_xyzs = [] #list corresponding to the nodal tags, takes (0,1,2), indicating which (X,Y,Z) coordinate is the parameter
        self.eleparameters_tags = [] #list containing the element tags of element parameters
        self.ele_types = [] #list containing the types of element
        self.eleparameters_props = [] #list: identifiers for which property of the element is the parameter

        self.objective = None #objective function
        self.objective_args = None # auxiliary arguments for the objective function (user defined) 
        self._objective_kind = None
    #----------------------------------
    # Node parameters
    #----------------------------------
    def add_nodeparameter(self,nodeparameter):
        '''
        Add a nodeparameter to SSO_Model.
        '''
        self.nodeparameters_tags.append(nodeparameter.tag)
        self.nodeparameters_xyzs.append(nodeparameter.XYZ)
    
    def add_eleparameter(self,eleparameter):
        '''
        Add a eleparameter to SSO_Model.
        '''
        self.eleparameters_tags.append(eleparameter.tag)
        self.ele_types.append(eleparameter.type)
        self.eleparameters_props.append(eleparameter.prop)

    def initialize_nodeparameters_values(self):
        '''
        Initialize the SSO_model that is ready for sensitivity analysis
        '''
        self.model.model_ready()#make model ready
        if len(self.nodeparameters_tags) > 0:
            self.nodeparameters_values = jnp.array(self.model.crds[self.nodeparameters_tags,self.nodeparameters_xyzs],dtype=float)
        else:
            self.nodeparameters_values = jnp.zeros((0,), dtype=float)


    def initialize_eleparameters_values(self):
        '''
        Initialize the SSO_model that is ready for sensitivity analysis
        '''
        self.model.model_ready()#make model ready

        props  = (self.model.prop_beamcols, self.model.prop_quads, self.model.prop_trusses) #Element properties
        eleparameters_list = [props[i][j,k] for (i,j,k) in zip(self.ele_types,self.eleparameters_tags,self.eleparameters_props)]
        self.eleparameters_values = jnp.array(eleparameters_list,dtype=float)
        ele_types_arr = jnp.array(self.ele_types, dtype=jnp.int32)
        self.parameters_bc = jnp.where(ele_types_arr == 0)[0] #Indices for beamcols
        self.parameters_quads = jnp.where(ele_types_arr == 1)[0] #Indices for quads
        self.parameters_trusses = jnp.where(ele_types_arr == 2)[0] #Indices for trusses

    def initialize_parameters_values(self):
        '''
        Initialize the SSO_model that is ready for sensitivity analysis.
        Concatenate all parameters together into a single array.
        '''
        self.initialize_nodeparameters_values()
        self.initialize_eleparameters_values()
        self.n_node_params = len(self.nodeparameters_tags) #number of node parameters
        self.n_ele_params = len(self.eleparameters_tags) #number of element parameters
        self.n_bc_params = self.parameters_bc.shape[0] #number of element parameters (beamcols)
        self.n_quad_params = self.parameters_quads.shape[0] #number of element parameters (quads)
        self.n_truss_params = self.parameters_trusses.shape[0] #number of element parameters (trusses)
        self.parameter_values = jnp.concatenate((self.nodeparameters_values,self.eleparameters_values))


    def update_nodeparameter(self,params_values):
        '''
        Update nodeparameter values for sso_model
        '''
        #Update in sso_model
        self.nodeparameters_values = jnp.array(params_values)
        self.parameter_values = self.parameter_values.at[:self.n_node_params].set(params_values)
    
    def update_eleparameter(self,params_values):
        '''
        Update eleparameter values for sso_model
        '''
        #Update in sso_model
        self.eleparameters_values = jnp.array(params_values)
        self.parameter_values = self.parameter_values.at[self.n_node_params:].set(params_values)
    
    def update_parameter(self,params_values):
        '''
        Update parameter values for sso_model
        '''
        self.parameter_values = jnp.array(params_values)
        self.nodeparameters_values = self.parameter_values[:self.n_node_params]
        self.eleparameters_values = self.parameter_values[self.n_node_params:]

    def update_model_parameter(self):
        """Synchronize current untraced parameter values back into the underlying Model."""
        node_vals = np.asarray(self.parameter_values[:self.n_node_params], dtype=float)
        for tag, xyz, val in zip(self.nodeparameters_tags, self.nodeparameters_xyzs, node_vals):
            self.model.update_node(tag, xyz, float(val))

        bc_prop_names = ("E", "G", "Iy", "Iz", "J", "A")
        quad_prop_names = ("t", "E", "nu", "kx_mod", "ky_mod")
        truss_prop_names = ("E", "A")
        ele_vals = np.asarray(self.parameter_values[self.n_node_params:], dtype=float)
        for etype, etag, eprop, val in zip(self.ele_types, self.eleparameters_tags, self.eleparameters_props, ele_vals):
            if etype == 0:
                setattr(self.model.beamcols[etag], bc_prop_names[eprop], float(val))
            elif etype == 1:
                setattr(self.model.quads[etag], quad_prop_names[eprop], float(val))
            elif etype == 2:
                setattr(self.model.trusses[etag], truss_prop_names[eprop], float(val))

        self.model.model_ready()
        
    #-------------------------------------------------------------------------
    #Some methods: from parameters to results
    #-------------------------------------------------------------------------
    def node_params_crds(self,nodeparameter_values):
        '''
        Helper function that takes node parameters and outputs the new coordinates of the vertices.
        '''
        if self.n_node_params == 0:
            return self.model.crds
        node_crds = self.model.crds.at[self.nodeparameters_tags,self.nodeparameters_xyzs].set(nodeparameter_values) #update nodal coordinates      
        return node_crds

    def ele_params_props(self,eleparameter_values):
        '''
        Helper function that takes element parameters and outputs updated (prop_beamcols, prop_quads, prop_trusses).
        '''
        prop_beamcols = self.model.prop_beamcols
        if self.n_bc_params > 0:
            ele_bc = self.parameters_bc
            bc_tags = jnp.asarray(self.eleparameters_tags, dtype=jnp.int32)[ele_bc]
            bc_props = jnp.asarray(self.eleparameters_props, dtype=jnp.int32)[ele_bc]
            prop_beamcols = prop_beamcols.at[bc_tags, bc_props].set(eleparameter_values[ele_bc])

        prop_quads = self.model.prop_quads
        if self.n_quad_params > 0:
            ele_quads = self.parameters_quads
            qd_tags = jnp.asarray(self.eleparameters_tags, dtype=jnp.int32)[ele_quads]
            qd_props = jnp.asarray(self.eleparameters_props, dtype=jnp.int32)[ele_quads]
            prop_quads = prop_quads.at[qd_tags, qd_props].set(eleparameter_values[ele_quads])

        prop_trusses = self.model.prop_trusses
        if self.n_truss_params > 0:
            ele_trusses = self.parameters_trusses
            tr_tags = jnp.asarray(self.eleparameters_tags, dtype=jnp.int32)[ele_trusses]
            tr_props = jnp.asarray(self.eleparameters_props, dtype=jnp.int32)[ele_trusses]
            prop_trusses = prop_trusses.at[tr_tags, tr_props].set(eleparameter_values[ele_trusses])

        return prop_beamcols, prop_quads, prop_trusses

    def _unpack_design_state(self, parameter_values):
        if self.n_node_params > 0:
            node_crds = self.node_params_crds(parameter_values[:self.n_node_params])
        else:
            node_crds = self.model.crds

        if self.n_ele_params > 0:
            prop_beamcols, prop_quads, prop_trusses = self.ele_params_props(parameter_values[self.n_node_params:])
        else:
            prop_beamcols, prop_quads, prop_trusses = (
                self.model.prop_beamcols,
                self.model.prop_quads,
                self.model.prop_trusses,
            )
        return node_crds, prop_beamcols, prop_quads, prop_trusses

    def _assemble_k_and_loads(self, node_crds, prop_beamcols, prop_quads, prop_trusses):
        K_bcoo = assemblemodel.K_func(
            node_crds,
            self.model.ndof,
            self.model.n_beamcol,
            self.model.cnct_beamcols,
            prop_beamcols,
            self.model.n_quad,
            self.model.cnct_quads,
            prop_quads,
            n_truss=self.model.n_truss,
            cnct_trusses=self.model.cnct_trusses,
            prop_trusses=prop_trusses,
        )
        loads = assemblemodel.total_loads_func(
            node_crds,
            self.model.ndof,
            self.model.nodal_loads,
            n_beamcol=self.model.n_beamcol,
            cnct_beamcols=self.model.cnct_beamcols,
            prop_beamcols=prop_beamcols,
            rho_beamcols=self.model.rho_beamcols,
            n_quad=self.model.n_quad,
            cnct_quads=self.model.cnct_quads,
            prop_quads=prop_quads,
            rho_quads=self.model.rho_quads,
            quad_pressures=self.model.quad_pressures,
            n_truss=self.model.n_truss,
            cnct_trusses=self.model.cnct_trusses,
            prop_trusses=prop_trusses,
            rho_trusses=self.model.rho_trusses,
            gravity_vec=self.model.gravity_vec,
        )
        return K_bcoo, loads

    @partial(jit, static_argnums=(0, 2, 3, 4))
    def params_u(self, parameter_values, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Helper function that takes parameter values and outputs displacement vector.
        '''
        node_crds, prop_beamcols, prop_quads, prop_trusses = self._unpack_design_state(parameter_values)
        K_bcoo, loads = self._assemble_k_and_loads(node_crds, prop_beamcols, prop_quads, prop_trusses)
        solver_fea = self.model.select_solver(which_solver, enforce_scipy_sparse, bc_method=bc_method)

        if bc_method == 'partitioned':
            K_uu, b_free = assemblemodel.partition_system(
                K_bcoo,
                loads,
                self.model.unknown_id,
                self.model.known_id,
                self.model.dof_to_free,
                u_known=self.model.u_known,
            )
            u_free = solver_fea(K_uu, b_free)
            return assemblemodel.reconstruct_u(
                u_free,
                self.model.ndof,
                self.model.unknown_id,
                self.model.known_id,
                u_known=self.model.u_known,
            )
        else:
            K_aug = assemblemodel.K_aug_func(
                node_crds,
                self.model.ndof,
                self.model.known_id,
                self.model.n_beamcol,
                self.model.cnct_beamcols,
                prop_beamcols,
                self.model.n_quad,
                self.model.cnct_quads,
                prop_quads,
                n_truss=self.model.n_truss,
                cnct_trusses=self.model.cnct_trusses,
                prop_trusses=prop_trusses,
            )
            f_aug = assemblemodel.f_aug_func(loads, self.model.known_id, u_known=self.model.u_known, K_bcoo=K_bcoo)
            return solver_fea(K_aug, f_aug)[:self.model.ndof]

    @partial(jit, static_argnums=(0, 2, 3, 4))
    def node_params_u(self, nodeparameter_values, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Helper function that takes node parameter values and outputs displacement vector.
        '''
        parameter_values = jnp.concatenate((nodeparameter_values, self.eleparameters_values))
        return self.params_u(parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)

    @partial(jit, static_argnums=(0, 2, 3, 4))
    def params_c(self, parameter_values, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Helper function that takes parameter values and outputs elastic strain energy `0.5 * u^T K(theta) u`
        (which equals `0.5 * f(theta)^T u(theta)` when support settlements `u_known` are zero).
        '''
        node_crds, prop_beamcols, prop_quads, prop_trusses = self._unpack_design_state(parameter_values)
        K_bcoo, _ = self._assemble_k_and_loads(node_crds, prop_beamcols, prop_quads, prop_trusses)
        u = self.params_u(parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)
        return 0.5 * jnp.dot(u, assemblemodel.sparse_matvec(K_bcoo, u))

    @partial(jit, static_argnums=(0, 2, 3, 4))
    def node_params_c(self, nodeparameter_values, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Helper function that takes node parameters and outputs the strain energy.
        '''
        parameter_values = jnp.concatenate((nodeparameter_values, self.eleparameters_values))
        return self.params_c(parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)
    
    #-------------------------------------------------------------------------
    #Some methods: define objective function
    #-------------------------------------------------------------------------

    def set_objective(self,objective='strain energy',func=None,func_args=None):
        '''
        Set objective function for sso_model.
        A callable f(sso_model,u,*args).
        '''
        if objective == 'strain energy':
            def SE(sso_model, u):
                loads = assemblemodel.model_total_loads(sso_model.model)
                return 0.5 * loads @ u
            self.objective = SE
            self.objective_args = None
            self._objective_kind = 'strain energy'

        elif objective == 'user':
            self.objective = func
            self.objective_args = func_args
            self._objective_kind = 'user'
        else:
            raise ValueError(f"Unknown objective '{objective}'. Expected 'strain energy' or 'user'.")
    

    #-------------------------------------------------------------------------
    #Some methods: from parameters to the objective
    #-------------------------------------------------------------------------

    def helper_params_to_objective(self, parameter_values, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        From parameters to the objective.
        '''
        if self._objective_kind == 'strain energy':
            return self.params_c(parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)

        u = self.params_u(parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)
        if self.objective_args is None:
            return self.objective(self, u)
        else:
            return self.objective(self, u, *self.objective_args)

    def params_to_objective(self, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Calculate the objective based on parameters
        '''
        return self.helper_params_to_objective(self.parameter_values, which_solver, enforce_scipy_sparse, bc_method=bc_method)

    def grad_params(self, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Calculate the gradient of the objective wrt to parameters
        '''       
        return grad(self.helper_params_to_objective, argnums=(0))(self.parameter_values, which_solver, enforce_scipy_sparse, bc_method)

    def value_grad_params(self, which_solver='sparse', enforce_scipy_sparse=True, bc_method='partitioned'):
        '''
        Calculate the value and the gradient of the objective wrt to parameters
        '''        
        return value_and_grad(self.helper_params_to_objective, argnums=(0))(self.parameter_values, which_solver, enforce_scipy_sparse, bc_method)