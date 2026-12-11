"""
Gradient-based optimization drivers for JaxSSO.

Supported optimizers:
    1. `'GD'`: Vanilla (or max-norm normalized) gradient descent for unconstrained problems.
    2. `'SLSQP'`: Sequential Least-Squares Quadratic Programming via NLopt (`nlopt.LD_SLSQP`).
    3. `'MMA'`: Method of Moving Asymptotes via NLopt (`nlopt.LD_MMA`).

NLopt reference (`pip install nlopt`): https://nlopt.readthedocs.io/en/latest/NLopt_Python_Reference
"""


import numpy as np
#import nlopt

class Optimization():
    """
    Gradient-based structural optimization wrapper supporting unconstrained (`'GD'`)
    and constrained (`'SLSQP'`, `'MMA'`) problems.
    """

    def __init__(self,n_x,method='GD'):
        """
        Initialize an `Optimization` driver.
        
        Parameters:
            n_x: int
                Number of design variables to optimize.
            method: str
                `'GD'`: Vanilla gradient descent (default, unconstrained only).
                `'SLSQP'`: Sequential Least-Squares Quadratic Programming via NLopt
                    (Dieter Kraft, Technical Report DFVLR-FB 88-28, 1988).
                `'MMA'`: Method of Moving Asymptotes via NLopt (Svanberg, 2002).
        """
        
        self.method = method      # Optimizer
        self.n_x = n_x   # Number of parameters

        self.if_eq_c = False # if there is equality constraint
        self.if_ineq_c = False #if there is inequality constraint
        self.if_bounds = False #if there are bounds for parameters
        self.if_maxiter = False # if there is stop criteria: Number of maximum function evaluation
        self.if_ftol_rel = False # if there is stop criteria: Relative tolerance
        self.if_ftol_abs = False # if there is stop criteria: Absolute tolerance
        self.GD_norm = False #if the gradients are normalized

    def set_objective(self,fun):
        """
        Set the objective function (returning both value and gradient) to minimize.

        Parameters:
        -----
        fun: callable 
            `fun(x) -> (fun_value, grad_fun)` where:
                fun_value: float, objective value.
                grad_fun: ndarray of shape `(n_x,)`, gradient of the objective.
        """   
        self.fun = fun #the objective function

    def set_maxiter(self,maxiter):
        """
        Set the maximum number of iterations / function evaluations.

        Parameters:
        -----
        maxiter: int 
        """
        self.if_maxiter = True
        self.maxiter = maxiter #set maxiter

    def set_step_size(self,ln_rate):
        """
        Set the step size (learning rate) for gradient descent (`method='GD'`).

        Parameters:
        -----
        ln_rate: float
        """
        
        if self.method == 'GD':
            self.ln_rate = ln_rate

    def set_GD_normalized(self,normalized=False):
        """
        If `True`, normalize each `'GD'` step gradient by `max(abs(grad))`.

        Parameters:
        -----
        normalized: bool
        """
        
        if normalized:
            self.GD_norm = True
        else:
            self.GD_norm = False
    
    def set_ftol_rel(self,ftol_rel):
        """
        Stopping criterion: relative objective value change tolerance.

        Parameters:
        -----
        ftol_rel: float
        """
        self.if_ftol_rel = True
        self.ftol_rel = ftol_rel

    def set_ftol_abs(self,ftol_abs):
        """
        Stopping criterion: absolute objective value change tolerance.

        Parameters:
        -----
        ftol_abs: float
        """
        self.if_ftol_abs = True
        self.ftol_abs = ftol_abs

    def set_bounds(self,x_lb,x_ub):
        """
        Setting bounds for parameters

        Parameters:
        -----
        x_lb: ndarray
            lower bounds
        
        x_ub: ndarray
            upper bounds
        """
        if self.method == 'GD':
            raise TypeError(" Gradient descent cannot deal with bounds, change \'method\'")
        else:
            self.if_bounds = True
            self.lb = x_lb
            self.ub = x_ub


    def set_inequality_constraints(self,fc,grad_fc,d_fc,tol=0):
        """
        Setting inequality constraints

        Parameters:
        -----
        fc: callable 
            fc(x, *args) -> float/ndarray of shape (d_fc,); function for constraints; fc(x) <= 0

        grad_fc: callable 
            grad_fc(x, *args) -> ndarray of shape (d_fc,n_x); gradients of constraints
        
        d_fc: int
            shape of the return of fc(x, *args); dimension of the constraints

        tol:float/ndarray of shape (d_fc,)
            tolerence for constraints; default is zero

        """
        if self.method == 'GD':
            raise TypeError(" Gradient descent cannot deal with constraints, change \'method\'")
        
        else:
            self.if_ineq_c = True
            self.ineq_fc = fc
            self.ineq_grad_fc = grad_fc
            self.d_ineq_c = d_fc
            if self.d_ineq_c > 1:
                if np.size(tol) == 1:
                    self.ineq_tol = tol * np.ones(self.d_ineq_c) 
                else:
                    self.ineq_tol = tol
            elif self.d_ineq_c == 1:
                self.ineq_tol = tol

    def set_equality_constraints(self,fc,grad_fc,d_fc,tol=0):
        """
        Setting equality constraints

        Parameters:
        -----
        fc: callable 
            fc(x, *args) -> float/ndarray of shape (d_fc,); function for constraints; fc(x) = 0

        grad_fc: callable 
            grad_fc(x, *args) -> ndarray of shape (d_fc,n_x); gradients of constraints
        
        d_fc: int
            shape of the return of fc(x, *args); dimension of the constraints

        tol:float/ndarray of shape (d_fc,)
            tolerence for constraints; default is zero

        """
        if self.method == 'GD':
            raise TypeError(" Gradient descent cannot deal with constraints, change \'method\'")
        else:
            self.if_eq_c = True 
            self.eq_fc = fc
            self.eq_grad_fc = grad_fc
            self.d_eq_c = d_fc
            if self.d_eq_c > 1:
                if np.size(tol) == 1:
                    self.eq_tol = tol * np.ones(self.d_eq_c) 
                else:
                    self.eq_tol = tol
            elif self.d_eq_c == 1:
                self.eq_tol = tol

    def Nlopt_objective(self):
        '''
        The objective function for Nlopt package.
        
        --------------------
        Form required by Nlopt
        --------------------
        def f(x, grad):
            if grad.size > 0:
               ...set grad to gradient, in-place...
               return ...value of f(x)...
        --------------------
        '''

        def f(x,grad):
            res_1,res_2 = self.fun(x)
            if grad.size>0:
                grad[:] = np.asarray(res_2, dtype=float)

            return float(res_1)


        return f

    def Nlopt_eq_constraints(self):
        '''
        The equality constraints for Nlopt package. Single-valued.
        '''

        #function for Nlopt
        def f(x,grad):
            if grad.size>0:
                grad[:] = np.asarray(self.eq_grad_fc(x), dtype=float)
            return float(np.squeeze(self.eq_fc(x)))

        return f

    def Nlopt_eq_mconstraints(self):
        '''
        The equality constraints for Nlopt package. Vector-valued.
        '''

        #function for Nlopt
        def c(result,x,grad):
            if grad.size>0:
                grad[:] = np.asarray(self.eq_grad_fc(x), dtype=float)
            result[:] = np.asarray(self.eq_fc(x), dtype=float)

        return c

    def Nlopt_in_constraints(self):
        '''
        The inequality constraints for Nlopt package. Single-valued.
        '''

        #function for Nlopt
        def f(x,grad):
            if grad.size>0:
                grad[:] = np.asarray(self.ineq_grad_fc(x), dtype=float)
            return float(np.squeeze(self.ineq_fc(x)))

        return f

    def Nlopt_in_mconstraints(self):
        '''
        The inequality constraints for Nlopt package. Vector-valued.
        '''

        #function for Nlopt
        def c(result,x,grad):
            if grad.size>0:
                grad[:] = np.asarray(self.ineq_grad_fc(x), dtype=float)
            result[:] = np.asarray(self.ineq_fc(x), dtype=float)

        return c

    #Conduct optimization
    def optimize(self,x_ini,log=True):
        '''
        Conduct optimization, given initial guess.
        
        Parameters:
        -----
        x_ini: ndarray
            initial guess of optimization parameters, shape of (n_x,)

        log: bool
            print log at each functional call

        Return:
        -----
        x_fin: ndarray
            optimized parameters
        --------------------
        '''

        #Vanilla gradient descent with/without normalized gradients
        if self.method == 'GD':
            i = 0 #initial iteration number
            current_x = np.asarray(x_ini, dtype=float).copy() #initial parameters
            f_store = [] # store the functional value
            while i < self.maxiter:
                obj,grad_obj = self.fun(current_x) #functional value and its gradient
                f_store.append(float(obj)) #store the functional value
                normalized_grad = np.asarray(grad_obj, dtype=float) #original gradient
                if self.GD_norm == True:
                    max_grad = np.max(np.abs(normalized_grad))
                    if max_grad > 0.0:
                        normalized_grad = normalized_grad / max_grad #normalize the gradients
                if i>=1:
                    if self.if_ftol_rel==True:
                        if abs((f_store[i-1] - f_store[i])/f_store[i-1]) <= self.ftol_rel:
                            print('Stopping criteria \'ftol_rel\' met, end of optimization')
                            break
                    if self.if_ftol_abs==True:
                        if abs(f_store[i-1] - f_store[i]) <= self.ftol_abs:
                            print('Stopping criteria \'ftol_abs\' met, end of optimization')
                            break

                
                current_x = current_x - self.ln_rate * normalized_grad #update parameters
                if log ==True:
                    print('Step {}, objective = {}'.format(i,f_store[i]))
                i += 1 #update iteration number

            x_fin = current_x #store the final value
            
            if i==self.maxiter:
                print('Stopping criteria \'maxiter\' met, end of optimization')

        # NLopt gradient-based optimizers (SLSQP / MMA)
        elif self.method in ('SLSQP', 'MMA'):
            try:
                import nlopt
            except ImportError as exc:
                raise ImportError("Install `nlopt` (`pip install nlopt`) to use method='{}'.".format(self.method)) from exc

            alg = nlopt.LD_SLSQP if self.method == 'SLSQP' else nlopt.LD_MMA
            opt = nlopt.opt(alg, self.n_x)

            #The objective function
            opt.set_min_objective(self.Nlopt_objective())
            
            #bounds
            if self.if_bounds == True:
                opt.set_lower_bounds(np.asarray(self.lb, dtype=float))
                opt.set_upper_bounds(np.asarray(self.ub, dtype=float))

            #equality constraints
            if self.if_eq_c == True:
                if self.d_eq_c == 1:
                    opt.add_equality_constraint(self.Nlopt_eq_constraints(), float(self.eq_tol))
                else:
                    opt.add_equality_mconstraint(self.Nlopt_eq_mconstraints(), np.asarray(self.eq_tol, dtype=float))

            #inequality constraints
            if self.if_ineq_c == True:
                if self.d_ineq_c == 1:
                    opt.add_inequality_constraint(self.Nlopt_in_constraints(), float(self.ineq_tol))
                else:
                    opt.add_inequality_mconstraint(self.Nlopt_in_mconstraints(), np.asarray(self.ineq_tol, dtype=float))

            #stopping criteria
            if self.if_maxiter:
                opt.set_maxeval(int(self.maxiter))
            if self.if_ftol_abs:
                opt.set_ftol_abs(float(self.ftol_abs)) 
            if self.if_ftol_rel:
                opt.set_ftol_rel(float(self.ftol_rel))

            #perform optimization
            x_fin = opt.optimize(np.asarray(x_ini, dtype=float))
        else:
            raise ValueError(f"Unknown optimization method '{self.method}'. Expected 'GD', 'SLSQP', or 'MMA'.")

        return x_fin

                




