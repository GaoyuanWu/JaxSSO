# JaxSSO

<p align="center">
  <img src="data/animations/jaxsso_i_nn_topo_shape.webp" alt="JaxSSO: training a neural network with differentiable physics to generate shell shape and topology" width="100%">
</p>

A differentiable finite element analysis (FEA) solver for structural optimization, enabled by [JAX](https://github.com/google/jax).

Developed by [Gaoyuan Wu](https://gaoyuanwu.github.io/) @ Princeton.

## Features

* Automatic differentiation (AD): an easy and accurate way for gradient evaluation. The implementation of AD avoids deriving derivatives manually or trauncation errors from numerical differentiation. AD is handy for sensitivity analysis of gradient-based optimization and training of neural networks (NN) with differentiable physics.
* Acclerated linear algebra (XLA) and just-in-time compilation: these features in JAX boost the gradient evaluation
* Hardware acceleration: run on GPUs and TPUs for **faster** experience
* Support 3D beam-column elements, 3D truss elements, and MITC-4 quadrilateral shell elements (with nodal, gravity body, shell pressure, and 3D seismic base-excitation loads)
* Differentiable structural dynamics: consistent & lumped mass assembly, generalized SPD modal analysis (`modal_solve`), modal superposition (`modal_transient_solve`), and single-factorization implicit Newmark-$\beta$ transient integration (`newmark_solve`) for dynamic optimization and FE model updating
* Shape optimization, size optimization and topology optimization with differentiable spatial filters and material interpolation (`SIMP`, `RAMP`, Heaviside projection)
* Seamless integration with machine learning (ML) libraries via a stateless JAX PyTree functional API (`jax.jit`, `jax.grad`, `jax.vmap`, Optax, Flax)

## Overview
An overview of the package structure of JaxSSO is shown in the following figure.

* **`element.py`**: Underlying mechanics, stiffness, mass (`consistent` & `lumped`), and load formulations for structural elements — MITC-4 quadrilateral shells (`Quad`), 3D frame elements (`BeamCol`), and 3D pin-jointed bars (`Truss`), including differentiable gravity body loads and normal shell pressure loads.
* **`model.py`**: Interactive FE model builder (`Node`, `Model`) for defining geometry, elements, supports (including prescribed displacements), concentrated nodal masses, and external loads.
* **`assemblemodel.py`**: Assembles the global sparse `BCOO` stiffness matrix $\boldsymbol{K}$, mass matrix $\boldsymbol{M}$, and total load vector $\boldsymbol{f}$, and partitions systems into the symmetric positive-definite (SPD) free-DOF equations (with legacy augmented Lagrange-multiplier assembly also available).
* **`solver.py`**: Differentiable forward linear solvers with custom adjoint VJPs for CPU and GPU — partitioned SPD **Cached SuperLU** (`SymmetricMode`, reusing the forward LU factorization in the adjoint pass), native-XLA **Jacobi-preconditioned Conjugate Gradient** (`cg`), and **Dense** (`jnp.linalg.solve`), plus legacy augmented `spsolve` / `cuSPARSE` / dense solvers.
* **`dynamics.py`**: Differentiable structural dynamics with custom VJPs — generalized modal eigensolver (`modal_solve`, supporting both frequency and mode-shape sensitivities), 3D seismic mass participation (`modal_participation`), Rayleigh damping (`rayleigh_coefficients`, `rayleigh_damping`), single-factorization implicit Newmark-$\beta$ time integration (`newmark_solve`), and modal superposition (`modal_transient_solve`).
* **`functional.py`**: Stateless, JAX-PyTree functional core (`FEMesh`, `FEParams`, `from_model`, `from_arrays`, `assemble_k`, `assemble_m`, `fe_solve`, `strain_energy`) that separates static mesh topology from differentiable parameters for tracer-leak-free composition with `jax.jit`, `jax.grad`, `jax.value_and_grad`, `jax.vmap`, Optax, and Flax.
* **`filters.py`**: Differentiable $O(N \cdot k)$ spatial cone kernel filters (`build_kernel_filter`, `apply_filter` via `cKDTree` + sparse `BCOO`) and topology optimization material interpolations (`simp`, `ramp`, `heaviside_projection`).
* **`SSO_model.py` & `optimization.py`**: High-level object-oriented wrapper (`SSO_model`, `NodeParameter`, `ElementParameter`) for sensitivity analysis (`value_grad_params`) and optimization drivers (`Optimization` supporting gradient descent and NLopt SLSQP / MMA).

<p align="center">
  <img src="data/images/Structure_JAX_SSO.png" alt="JaxSSO Package Architecture" width="100%">
</p>

## Solver Scaling Performance

JaxSSO provides partitioned SPD linear solvers (Cached SuperLU, Dense, and native-XLA Jacobi-preconditioned Conjugate Gradient) with custom adjoint VJPs for fast forward + backward automatic differentiation (`jax.value_and_grad`) on both CPU and GPU.

<p align="center">
  <img src="data/images/solver_scaling_showcase.png" alt="JaxSSO CPU and GPU solver scaling performance across 150 to 30,246 DOFs" width="100%">
</p>

Benchmarked on a curved MITC-4 shell vault (`float64`, JIT-compiled `value_and_grad` of strain energy, relative error $\le 10^{-12}$ across all solvers; **CPU**: Intel Core Ultra 9 275HX, **GPU**: NVIDIA GeForce RTX 5090 Laptop GPU):

* **Partitioned Sparse (Cached SuperLU)**: Best general-purpose solver at scale — solves **30,246 DOFs** forward + backward AD in **428 ms (GPU)** / **652 ms (CPU)**, achieving up to **6.9×–7.1× speedup** over the legacy augmented `spsolve` baseline by reusing the forward LU factorization (`trans='T'`) in the adjoint pass.
* **Partitioned Dense (`jnp.linalg.solve`)**: Fastest for small systems ($\le 1{,}000$ DOFs on GPU, $\le 300$ DOFs on CPU) before $O(N^3)$ scaling takes over.
* **Partitioned JAX CG (Jacobi, native XLA)**: 100% native XLA with zero host transfers, running ~4× faster on GPU than CPU and outperforming legacy cuSPARSE at 5k–9k DOFs.

Reproduce the benchmark or regenerate the showcase plot from the saved measurements:
```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmarks/benchmark_solvers.py --out-dir ./benchmark_out
```

## Usage

### Installation
Install from PyPI:
```bash
pip install JaxSSO
```

Install with optional dependency extras:
```bash
pip install "JaxSSO[opt]"       # Constrained optimization via NLopt (SLSQP / MMA)
pip install "JaxSSO[ml]"        # Neural network integration via Flax and Optax
pip install "JaxSSO[examples]"  # Mesh loading and notebooks (trimesh, jupyter)
pip install "JaxSSO[all]"       # All optional scientific and ML dependencies
```

Or install from source in editable mode for development and running tests:
```bash
git clone https://github.com/GaoyuanWu/JaxSSO.git
cd JaxSSO
pip install -e ".[dev]"
```

### Dependencies
JaxSSO is written in Python (>= 3.9) and requires:
* [numpy](https://numpy.org/doc/stable/index.html) >= 1.22.0.
* [JAX](https://jax.readthedocs.io/en/latest/index.html) >= 0.4.24: "JAX is [Autograd](https://github.com/hips/autograd) and [XLA](https://www.tensorflow.org/xla), brought together for high-performance machine learning research." Please refer to [this link](https://github.com/google/jax#installation) for GPU/TPU installation of JAX.
* [scipy](https://scipy.org/) >= 1.9.0.
* [matplotlib](https://matplotlib.org/) >= 3.5.0.

Optional:
* [NLopt](https://nlopt.readthedocs.io/en/latest/) (`pip install "JaxSSO[opt]"` or `pip install nlopt`): nonlinear optimization library providing `SLSQP` and `MMA`.
* [Flax](https://flax.readthedocs.io/en/latest/) & [Optax](https://optax.readthedocs.io/en/latest/) (`pip install "JaxSSO[ml]"`): JAX neural network and gradient processing libraries (see `Examples/Neural_Network_Topo_Shape.ipynb`).




### Quickstart
The project provides you with interactive examples with Google Colab for quick start. No installation locally is required. The animations below show the recorded optimization history of each example.
* [Integration of neural networks with differentiable physics](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/Neural_Network_Topo_Shape.ipynb)

![Neural network + differentiable physics: shape and density evolving during training](data/animations/jaxsso_i_nn_topo_shape.webp)

* [Shape optimization of continuous shell](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/Shells_Mannheim_Multihalle_Shape.ipynb)

![Shape optimization of the Mannheim Multihalle shell](data/animations/jaxsso_ii_multihalle_shape.webp)

* [Size (thickness) optimization of continuous shell](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/Shells_Mannheim_Multihalle_Size.ipynb)

![Thickness optimization of the Mannheim Multihalle shell](data/animations/jaxsso_iii_multihalle_size.webp)

* [Simultaneous shape & topology optimization](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/shells_topo_shape.ipynb)

![Simultaneous shape and topology optimization of a shell](data/animations/jaxsso_v_shells_topo_shape.webp)

* [Simultaneous shape & topology optimization-2](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/shells_topo_shape_2.ipynb)

![Simultaneous shape and topology optimization of a shell, example 2](data/animations/jaxsso_vi_shells_topo_shape_2.webp)

* [Shape optimization of grid shell](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/Gridshell_Station_Shape.ipynb): geometry from [Favilli et al. 2024](https://github.com/cnr-isti-vclab/GeomDL4GridShell#geometric-deep-learning-for-statics-aware-grid-shells)

![Shape optimization of a grid shell](data/animations/jaxsso_iv_gridshell_station_shape.webp)

* [3D arch bridge earthquake shaking, FE model updating & seismic optimization (`JaxSSO.dynamics`)](https://colab.research.google.com/github/GaoyuanWu/JaxSSO/blob/main/Examples/Bridge_Seismic_Dynamics.ipynb): modal decomposition vs. Newmark-$\beta$ under 3D seismic base excitation, inverse stiffness/damping identification from sparse noisy sensors, and 3D basket-handle arch seismic optimization.

![3D arch bridge earthquake shaking and differentiable seismic optimization](data/animations/jaxsso_vii_bridge_seismic_dynamics.webp)


## Cite us
Please star, share our project with others and/or cite us if you find our work interesting and helpful.

We have a new [manuscript](https://arxiv.org/abs/2407.20026).

Our previous work can be seen in this [paper](https://link.springer.com/article/10.1007/s00158-023-03601-0).
Cite our previous work using:
```bibtex
@article{wu2023framework,
  title={A framework for structural shape optimization based on automatic differentiation, the adjoint method and accelerated linear algebra},
  author={Wu, Gaoyuan},
  journal={Structural and Multidisciplinary Optimization},
  volume={66},
  url = {https://doi.org/10.1007/s00158-023-03601-0},
  doi = {10.1007/s00158-023-03601-0},
  pages={151},
  year={2023},
  publisher={Springer}
}
```
