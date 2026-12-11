# CHANGELOG

## 0.0.1
First release.

## 0.0.2
Similar to 0.0.1

## 0.0.3
Add method `'Sens_C_Coord'` in `Model_Sens`, which is more efficient than `'Sens_k_Coord'`.
This method calculates the gradient of strain energy directly, given the displacement vector.


## 0.0.6
Separate FEA analysis module and Sensitivity analysis model.

## 1.0.1
Major update.
Support beams and quadrilateral shell elements based on MITC-4 shell.
Support shape, size, topology optimization.
Include five examples:
* Shape optimization of gridshell
* Shape optimization of continuous shell
* Size optimization of continuous shell
* Two examples of simultaneous shape and topology optimization
* Integration with Neural Networks for structural optimization

Tested with:
* python 3.12.12
* jax 0.7.2
* trimesh 3.14.1
* nlopt 2.7.1
* numpy 2.0.2
* cuda/cudatoolkit 11.8.0
* optax 0.2.6
* flax 0.10.7

## 1.1.0
Major solver, mechanics, structural dynamics, functional API, and packaging update:
* **Packaging (`pyproject.toml`)**: Migrated from legacy `setup.py` to PEP 621 `pyproject.toml` with optional dependency extras (`opt`, `ml`, `examples`, `all`, `dev`), GitHub Actions CI, and PyPI Trusted Publishing workflow.
* **Stateless PyTree Functional Core (`JaxSSO.functional`)**: Added `FEMesh`, `FEParams`, `from_model`, `from_arrays`, `assemble_k`, `assemble_m`, `assemble_loads`, `fe_solve`, and `strain_energy` for tracer-leak-free composition with `jax.jit`, `jax.grad`, `jax.vmap`, Optax, and Flax.
* **Partitioned SPD Solvers (`JaxSSO.solver`)**: Added free/prescribed DOF partitioning supporting non-zero prescribed displacements, cached SuperLU factorization reuse across forward and adjoint passes (`SymmetricMode`), and native-XLA Jacobi-preconditioned Conjugate Gradient (`cg`).
* **3D Truss & Differentiable Body/Surface Loads**: Added 3D pin-jointed `Truss` elements, differentiable gravity body loads, and normal shell surface pressure loads, along with `Examples/Truss_3D_Shape.ipynb`, `Examples/Shell_Pressure_Form_Finding.ipynb`, and `benchmarks/benchmark_solvers.py`.
* **Spatial Filters & Topology Optimization (`JaxSSO.filters`)**: Added sparse `BCOO` spatial cone kernel filtering (`build_kernel_filter`, `apply_filter`) and material interpolations (`simp`, `ramp`, `heaviside_projection`).
* **Structural Dynamics (`JaxSSO.dynamics`)**: Added consistent and lumped mass assembly, Rayleigh damping, custom-VJP generalized SPD modal eigensolver (`modal_solve`), modal superposition (`modal_transient_solve`), single-factorization implicit Newmark-beta time integration (`newmark_solve`), 3D seismic base-excitation loads (`seismic_loads`), and `Examples/Bridge_Seismic_Dynamics.ipynb`.
* **Bug & AD-Safety Fixes**: Fixed right-handed orthonormal triad and AD-safe norms for `Y`-aligned `BeamCol` members, `Quad` staticmethod transforms, `Model` BC deduplication, and `SSO_model` / `Optimization` indexing, backed by an expanded forward and backward AD `pytest` suite.

## 1.1.1
Documentation & API docstring cleanup across the package:
* **Active vs. Legacy Solver & Assembly Documentation (`JaxSSO.solver`, `JaxSSO.assemblemodel`)**: Clarified module and function docstrings to distinguish active default partitioned SPD solvers (`sci_partitioned_solve`, `cg_partitioned_solve`, `dense_partitioned_solve`, `partition_system`) from legacy backward-compatibility augmented saddle-point paths (`bc_method='augmented'`) and unused experimental forward-mode JVP prototypes.
* **Element, Modeling & Optimization Docstrings (`JaxSSO.element`, `JaxSSO.model`, `JaxSSO.SSO_model`, `JaxSSO.functional`, `JaxSSO.optimization`, `JaxSSO.dynamics`)**: Documented `MMA` alongside `GD` and `SLSQP` in `Optimization`, added missing density/corner-node/strain-energy docstrings on `BeamCol`, `Quad`, and `Model`, annotated legacy/auxiliary helpers (`Quad.loc_crds_old`, `Quad.T_old`, `Truss.T`), and fixed parameter signature and tolerance typos.
