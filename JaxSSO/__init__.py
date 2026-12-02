"""JaxSSO: Differentiable Finite Element Analysis and Structural Optimization in JAX."""

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "1.0.1"

from . import filters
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
]
