"""
JaxSSO: Differentiable Finite Element Analysis and Structural Optimization in JAX.

Provides two complementary interfaces backed by partitioned SPD solvers:
- Stateless PyTree functional core (`FEMesh`, `FEParams`, `fe_solve`, `strain_energy`, `dynamics`, `filters`)
  for Tracer-free composition with `jax.jit`, `jax.grad`, `jax.vmap`, and ML pipelines.
- Object-oriented modeling and optimization (`Model`, `SSO_model`, `Optimization`) for interactive
  structural analysis and shape/size optimization workflows.
"""

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "1.1.0"

from . import dynamics, filters
from .dynamics import (
    ModalResult,
    TransientResult,
    ks_min_eigenvalue,
    modal_participation,
    modal_solve,
    modal_solve_free,
    modal_transient_solve,
    newmark_solve,
    newmark_solve_free,
    rayleigh_coefficients,
    rayleigh_damping,
    seismic_loads,
)
from .element import BeamCol, Quad, Truss
from .filters import (
    apply_filter,
    build_kernel_filter,
    heaviside_projection,
    ramp,
    simp,
)
from .functional import (
    FEMesh,
    FEParams,
    assemble_k,
    assemble_loads,
    assemble_m,
    assemble_system,
    fe_solve,
    from_arrays,
    from_model,
    strain_energy,
)
from .model import Model, Node
from .optimization import Optimization
from .SSO_model import ElementParameter, NodeParameter, SSO_model

__all__ = [
    "__version__",
    "BeamCol",
    "Truss",
    "Quad",
    "Node",
    "Model",
    "NodeParameter",
    "ElementParameter",
    "SSO_model",
    "Optimization",
    "FEMesh",
    "FEParams",
    "from_model",
    "from_arrays",
    "assemble_k",
    "assemble_m",
    "assemble_loads",
    "assemble_system",
    "fe_solve",
    "strain_energy",
    "filters",
    "build_kernel_filter",
    "apply_filter",
    "simp",
    "ramp",
    "heaviside_projection",
    "dynamics",
    "ModalResult",
    "TransientResult",
    "modal_solve",
    "modal_solve_free",
    "modal_participation",
    "newmark_solve",
    "newmark_solve_free",
    "modal_transient_solve",
    "rayleigh_coefficients",
    "rayleigh_damping",
    "seismic_loads",
    "ks_min_eigenvalue",
]

