"""
Benchmark JaxSSO FEA solvers across increasing DOF counts on CPU and GPU.

Compares Plan-2 Partitioned SPD solvers (Cached SuperLU, Native JAX CG, Dense)
against Legacy Augmented Lagrange-Multiplier solvers (SciPy spsolve, cuSPARSE, Dense)
for both forward solves and forward + backward AD (`jax.value_and_grad`).

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false python benchmarks/benchmark_solvers.py \
        --out-dir ./benchmark_out
"""

import argparse
import gc
import json
import os
import platform
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from JaxSSO import Model, fe_solve, from_model, strain_energy


def get_cpu_name() -> str:
    """Return a clean human-readable CPU model string."""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    return name.replace("(R)", "").replace("(TM)", "").replace("  ", " ").strip()
    except OSError:
        pass
    return platform.processor() or "CPU"


def get_device_label(device) -> str:
    """Return a clean hardware name for a JAX device."""
    if device.platform.lower() == "cpu":
        return get_cpu_name()
    return str(getattr(device, "device_kind", device.platform.upper()))


def build_curved_quad_dome(n_div: int):
    """Build an n_div x n_div curved MITC4 Quad shell vault (6 * (n_div + 1)^2 DOFs)."""
    span = 12.0
    xs = np.linspace(-0.5 * span, 0.5 * span, n_div + 1)
    ys = np.linspace(-0.5 * span, 0.5 * span, n_div + 1)
    nid = lambda ix, iy: iy * (n_div + 1) + ix

    m = Model()
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            z = 2.2 * (1.0 - (x / (0.5 * span)) ** 2 * 0.5 - (y / (0.5 * span)) ** 2 * 0.5)
            tag = nid(ix, iy)
            m.add_node(tag, float(x), float(y), float(z))
            if (ix in (0, n_div)) and (iy in (0, n_div)):
                m.add_support(tag, [1, 1, 1, 0, 0, 0])

    ele = 0
    for iy in range(n_div):
        for ix in range(n_div):
            m.add_quad(
                ele,
                nid(ix, iy),
                nid(ix + 1, iy),
                nid(ix + 1, iy + 1),
                nid(ix, iy + 1),
                t=0.10,
                E=3.0e10,
                nu=0.25,
            )
            m.add_quad_pressure(ele, -4000.0)
            ele += 1

    return from_model(m)


def time_callable(fn, arg, n_repeats: int = 5):
    """Return (compile_plus_first_s, warm_median_ms, first_output)."""
    t0 = time.perf_counter()
    out0 = fn(arg)
    jax.block_until_ready(out0)
    first_s = time.perf_counter() - t0

    # Extra warmup call to eliminate first-execution allocator/cache jitter
    out_w = fn(arg)
    jax.block_until_ready(out_w)

    times_ms = []
    for _ in range(n_repeats):
        ts = time.perf_counter()
        out = fn(arg)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - ts) * 1e3)
    return first_s, float(np.median(times_ms)), out0


def run_suite_on_device(
    device,
    grid_sizes,
    n_repeats: int = 5,
    dense_max_ndof_cpu: int = 3500,
    dense_max_ndof_gpu: int = 5500,
    cg_max_ndof_cpu: int = 3500,
    cg_max_ndof_gpu: int = 10000,
    cusparse_max_ndof_gpu: int = 10000,
    include_augmented_dense: bool = False,
):
    platform_label = device.platform.upper()
    device_name = get_device_label(device)
    print(f"\n=== Benchmarking on {platform_label} ({device_name}) ===")

    methods = [
        ("New: Partitioned + Sparse (Cached SuperLU)", "partitioned", "sparse", True),
        ("Old: Augmented + Sparse (SciPy spsolve)", "augmented", "sparse", True),
        ("New: Partitioned + Dense", "partitioned", "dense", False),
        ("New: Partitioned + JAX CG (Jacobi)", "partitioned", "cg", False),
    ]
    if platform_label == "GPU":
        methods.append(("Old: Augmented + Sparse (cuSPARSE)", "augmented", "sparse", False))
    if include_augmented_dense:
        methods.append(("Old: Augmented + Dense", "augmented", "dense", False))

    dense_cap = dense_max_ndof_gpu if platform_label == "GPU" else dense_max_ndof_cpu
    cg_cap = cg_max_ndof_gpu if platform_label == "GPU" else cg_max_ndof_cpu

    records = []
    with jax.default_device(device):
        for n_div in grid_sizes:
            mesh, params = build_curved_quad_dome(n_div)
            params = jax.device_put(params, device)
            ndof = mesh.ndof
            n_free = len(mesh.unknown_id)
            print(f"\nGrid {n_div}x{n_div} -> Total DOFs: {ndof:,}, Free DOFs: {n_free:,}")

            ref_se = None
            for label, bc_method, which_solver, enforce_scipy in methods:
                if which_solver == "dense" and ndof > dense_cap:
                    continue
                if which_solver == "cg" and ndof > cg_cap:
                    continue
                if bc_method == "augmented" and which_solver == "sparse" and not enforce_scipy and ndof > cusparse_max_ndof_gpu:
                    continue

                fwd_fn = jax.jit(
                    lambda p, _m=mesh, _w=which_solver, _b=bc_method, _e=enforce_scipy: fe_solve(
                        _m, p, which_solver=_w, enforce_scipy_sparse=_e, bc_method=_b
                    )
                )
                vg_fn = jax.jit(
                    jax.value_and_grad(
                        lambda p, _m=mesh, _w=which_solver, _b=bc_method, _e=enforce_scipy: strain_energy(
                            _m, p, which_solver=_w, enforce_scipy_sparse=_e, bc_method=_b
                        )
                    )
                )

                fwd_compile_s, fwd_ms, _ = time_callable(fwd_fn, params, n_repeats=n_repeats)
                vg_compile_s, vg_ms, (se_val, _) = time_callable(vg_fn, params, n_repeats=n_repeats)
                se_float = float(se_val)
                if ref_se is None:
                    ref_se = se_float
                rel_err = abs(se_float - ref_se) / max(abs(ref_se), 1e-30)

                rec = {
                    "platform": platform_label,
                    "device_name": str(device_name),
                    "n_div": int(n_div),
                    "ndof": int(ndof),
                    "n_free": int(n_free),
                    "method": label,
                    "bc_method": bc_method,
                    "which_solver": which_solver,
                    "enforce_scipy_sparse": bool(enforce_scipy),
                    "fwd_compile_s": fwd_compile_s,
                    "fwd_warm_ms": fwd_ms,
                    "vg_compile_s": vg_compile_s,
                    "vg_warm_ms": vg_ms,
                    "strain_energy": se_float,
                    "rel_err": rel_err,
                }
                records.append(rec)
                print(
                    f"  {label:<44s} | Fwd: {fwd_ms:8.2f} ms | Fwd+Bwd: {vg_ms:8.2f} ms "
                    f"| JIT(vg): {vg_compile_s:5.2f} s | rel_err: {rel_err:.2e}"
                )
                del fwd_fn, vg_fn
                jax.clear_caches()
                gc.collect()
    return records


def _format_dof_ticks(x, _pos):
    if x >= 1000:
        val = x / 1000.0
        return f"{int(val)}k" if abs(val - round(val)) < 1e-6 else f"{val:.1f}k"
    return f"{int(x)}"


def _format_ms_ticks(y, _pos):
    if y >= 1000:
        val = y / 1000.0
        return f"{int(val)}s" if abs(val - round(val)) < 1e-6 else f"{val:.1f}s"
    if y >= 1:
        return f"{int(y)} ms" if abs(y - round(y)) < 1e-6 else f"{y:.1f} ms"
    return f"{y:.1f} ms"


def _render_mesh_panel(ax, n_div: int, cmap, norm):
    """Render the curved MITC-4 shell vault at resolution n_div x n_div colored by FEA |u|."""
    mesh, params = build_curved_quad_dome(n_div)
    with jax.default_device(jax.devices("cpu")[0]):
        u = np.asarray(fe_solve(mesh, params, which_solver="sparse", bc_method="partitioned"))

    crds = np.asarray(params.crds)
    u_xyz = u.reshape(-1, 6)[:, :3]
    u_mag = np.linalg.norm(u_xyz, axis=1) * 1e3  # mm

    # Deformed surface (amplified visually for clarity while keeping vault silhouette clean)
    deform_scale = 80.0
    crds_def = crds + deform_scale * u_xyz

    cnct = np.asarray(mesh.cnct_quads)
    verts = crds_def[cnct]  # (n_ele, 4, 3)
    elem_vals = u_mag[cnct].mean(axis=1)
    face_colors = cmap(norm(elem_vals))

    # Scale edge linewidth with resolution so fine meshes stay crisp instead of turning dark
    edge_lw = max(0.14, min(1.05, 4.2 / n_div))
    edge_alpha = 0.78 if n_div <= 16 else (0.55 if n_div <= 38 else 0.35)
    poly = Poly3DCollection(
        verts,
        facecolors=face_colors,
        edgecolors=(0.08, 0.12, 0.18, edge_alpha),
        linewidths=edge_lw,
        antialiased=True,
    )
    ax.add_collection3d(poly)

    # Mark the 4 pinned corner supports
    corner_ids = [0, n_div, n_div * (n_div + 1), (n_div + 1) ** 2 - 1]
    c_pts = crds[corner_ids]
    ax.scatter(
        c_pts[:, 0],
        c_pts[:, 1],
        c_pts[:, 2],
        color="#dc2626",
        edgecolor="white",
        linewidth=0.6,
        s=28,
        marker="^",
        depthshade=False,
        zorder=10,
    )

    ax.set_xlim(-6.4, 6.4)
    ax.set_ylim(-6.4, 6.4)
    ax.set_zlim(-0.3, 2.7)
    ax.set_box_aspect((1.0, 1.0, 0.38))
    ax.view_init(elev=27, azim=-48)
    ax.set_axis_off()
    ax.set_facecolor("white")

    ndof = mesh.ndof
    n_ele = n_div * n_div
    ax.text2D(
        0.5,
        0.02,
        f"{n_div}×{n_div} mesh ({n_ele:,} quads) — {ndof:,} DOFs",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
        color="#0f172a",
    )


def plot_showcase(records, out_path: str):
    """Generate a publication-quality showcase figure: low-to-high-res 3D mesh strip + 3-panel CPU/GPU scaling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
        }
    )

    style_map = {
        "New: Partitioned + Sparse (Cached SuperLU)": {
            "short": "Partitioned Sparse (Cached SuperLU)",
            "color": "#059669",
            "ls": "-",
            "marker": "o",
            "lw": 2.6,
            "ms": 6.5,
            "zorder": 5,
        },
        "Old: Augmented + Sparse (SciPy spsolve)": {
            "short": "Legacy Augmented Sparse (spsolve)",
            "color": "#dc2626",
            "ls": "--",
            "marker": "X",
            "lw": 2.1,
            "ms": 6.2,
            "zorder": 4,
        },
        "New: Partitioned + Dense": {
            "short": "Partitioned Dense (jnp.linalg.solve)",
            "color": "#7c3aed",
            "ls": "-.",
            "marker": "D",
            "lw": 2.1,
            "ms": 5.5,
            "zorder": 3,
        },
        "New: Partitioned + JAX CG (Jacobi)": {
            "short": "Partitioned JAX CG (Jacobi, native XLA)",
            "color": "#2563eb",
            "ls": "-",
            "marker": "s",
            "lw": 2.1,
            "ms": 5.5,
            "zorder": 3,
        },
        "Old: Augmented + Sparse (cuSPARSE)": {
            "short": "Legacy Augmented Sparse (cuSPARSE)",
            "color": "#d97706",
            "ls": ":",
            "marker": "^",
            "lw": 2.1,
            "ms": 6.0,
            "zorder": 3,
        },
    }

    cpu_rows = [r for r in records if r["platform"] == "CPU"]
    gpu_rows = [r for r in records if r["platform"] == "GPU"]
    cpu_name = cpu_rows[0]["device_name"] if cpu_rows else "CPU"
    gpu_name = gpu_rows[0]["device_name"] if gpu_rows else "GPU"

    fig = plt.figure(figsize=(17.0, 9.2), facecolor="white")

    # Top strip: 4 low-to-high resolution 3D mesh renders + slim colorbar
    gs_top = fig.add_gridspec(
        1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.045], wspace=0.04, top=0.91, bottom=0.63, left=0.03, right=0.95
    )
    mesh_divs = [4, 16, 38, 70]
    cmap = plt.get_cmap("viridis")
    # Compute consistent displacement color scale from the highest resolution mesh
    _m_hi, _p_hi = build_curved_quad_dome(mesh_divs[-1])
    with jax.default_device(jax.devices("cpu")[0]):
        _u_hi = np.asarray(fe_solve(_m_hi, _p_hi, which_solver="sparse", bc_method="partitioned"))
    u_max_mm = float(np.linalg.norm(_u_hi.reshape(-1, 6)[:, :3], axis=1).max() * 1e3)
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=u_max_mm)

    mesh_axes = []
    for i, nd in enumerate(mesh_divs):
        ax3d = fig.add_subplot(gs_top[0, i], projection="3d")
        _render_mesh_panel(ax3d, nd, cmap, norm)
        mesh_axes.append(ax3d)

    # Subtle progression arrows between the 4 mesh panels
    for i in range(len(mesh_axes) - 1):
        p0 = mesh_axes[i].get_position()
        p1 = mesh_axes[i + 1].get_position()
        x_mid = 0.5 * (p0.x1 + p1.x0)
        y_mid = 0.5 * (p0.y0 + p0.y1)
        fig.text(x_mid, y_mid, "→", ha="center", va="center", fontsize=18, fontweight="bold", color="#64748b")

    # Slim vertical colorbar for displacement magnitude
    cax = fig.add_subplot(gs_top[0, 4])
    cpos = cax.get_position()
    cax.set_position([cpos.x0 + 0.005, cpos.y0 + 0.03, cpos.width, cpos.height - 0.06])
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("|u| (mm)", fontsize=8.8, fontweight="bold", color="#334155")
    cbar.ax.tick_params(labelsize=8.0)

    # Section subtitle centered cleanly below suptitle
    fig.text(
        0.50,
        0.928,
        "Benchmark Problem: h-Refinement of Curved MITC-4 Shell Vault (12 m × 12 m, 4 Corner Pins ▲, Uniform Pressure −4 kPa, 80× Deformed)",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    # Bottom row: 3-panel CPU / GPU scaling + speedup
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 1.0], wspace=0.22, top=0.56, bottom=0.14, left=0.06, right=0.98)
    ax_cpu = fig.add_subplot(gs[0, 0])
    ax_gpu = fig.add_subplot(gs[0, 1], sharey=ax_cpu)
    ax_spd = fig.add_subplot(gs[0, 2])

    legend_handles = {}

    def _plot_scaling_panel(ax, sub_rows, panel_title, hw_subtitle):
        ax.set_facecolor("#f8fafc")
        for m, st in style_map.items():
            rows = sorted([r for r in sub_rows if r["method"] == m], key=lambda x: x["ndof"])
            if not rows:
                continue
            dofs = [r["ndof"] for r in rows]
            vg_ms = [r["vg_warm_ms"] for r in rows]
            (line,) = ax.plot(
                dofs,
                vg_ms,
                linestyle=st["ls"],
                marker=st["marker"],
                color=st["color"],
                linewidth=st["lw"],
                markersize=st["ms"],
                markeredgecolor="white",
                markeredgewidth=0.7,
                label=st["short"],
                zorder=st["zorder"],
            )
            if m not in legend_handles:
                legend_handles[m] = line

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_format_dof_ticks))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_format_ms_ticks))
        ax.set_xticks([200, 500, 1000, 2000, 5000, 10000, 30000])
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.grid(True, which="major", color="#cbd5e1", linestyle="-", linewidth=0.7, alpha=0.8)
        ax.grid(True, which="minor", color="#e2e8f0", linestyle=":", linewidth=0.5, alpha=0.7)
        ax.set_xlabel("Total System DOFs (6 DOFs / node)", fontsize=10.5, fontweight="bold", labelpad=6)
        ax.set_title(f"{panel_title}\n{hw_subtitle}", fontsize=11, fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate the fastest 30k-DOF point for Cached SuperLU
        sp_rows = sorted(
            [r for r in sub_rows if r["method"] == "New: Partitioned + Sparse (Cached SuperLU)"],
            key=lambda x: x["ndof"],
        )
        if sp_rows:
            last = sp_rows[-1]
            ax.annotate(
                f"{last['vg_warm_ms']:.0f} ms\n@ {last['ndof']//1000}k DOFs",
                xy=(last["ndof"], last["vg_warm_ms"]),
                xytext=(-6, -54),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#065f46",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#059669", lw=0.95),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=-0.18"),
                zorder=6,
            )

    _plot_scaling_panel(ax_cpu, cpu_rows, "(a) CPU Forward + Backward AD", cpu_name)
    _plot_scaling_panel(ax_gpu, gpu_rows, "(b) GPU Forward + Backward AD", gpu_name)
    ax_cpu.set_ylabel("Warm value_and_grad Time (log scale)", fontsize=10.5, fontweight="bold", labelpad=6)
    plt.setp(ax_gpu.get_yticklabels(), visible=False)

    # Panel (c): Speedup of Plan-2 Cached SuperLU over Legacy Augmented spsolve (Forward + Backward AD)
    ax_spd.set_facecolor("#f8fafc")
    cpu_old = {r["ndof"]: r for r in cpu_rows if r["method"] == "Old: Augmented + Sparse (SciPy spsolve)"}
    cpu_new = {r["ndof"]: r for r in cpu_rows if r["method"] == "New: Partitioned + Sparse (Cached SuperLU)"}
    gpu_old = {r["ndof"]: r for r in gpu_rows if r["method"] == "Old: Augmented + Sparse (SciPy spsolve)"}
    gpu_new = {r["ndof"]: r for r in gpu_rows if r["method"] == "New: Partitioned + Sparse (Cached SuperLU)"}

    common_dofs = sorted((set(cpu_old) & set(cpu_new)) | (set(gpu_old) & set(gpu_new)))
    # Pick up to 6 nicely spaced DOF bars if there are many points
    if len(common_dofs) > 6:
        idx = np.linspace(0, len(common_dofs) - 1, 6).round().astype(int)
        common_dofs = [common_dofs[i] for i in idx]

    x = np.arange(len(common_dofs))
    w = 0.36
    cpu_sp = [cpu_old[d]["vg_warm_ms"] / cpu_new[d]["vg_warm_ms"] if (d in cpu_old and d in cpu_new) else 0.0 for d in common_dofs]
    gpu_sp = [gpu_old[d]["vg_warm_ms"] / gpu_new[d]["vg_warm_ms"] if (d in gpu_old and d in gpu_new) else 0.0 for d in common_dofs]

    b_cpu = ax_spd.bar(
        x - w / 2, cpu_sp, width=w, color="#059669", edgecolor="#064e3b", linewidth=0.8, label="CPU (Cached SuperLU)", zorder=3
    )
    b_gpu = ax_spd.bar(
        x + w / 2, gpu_sp, width=w, color="#0284c7", edgecolor="#0c4a6e", linewidth=0.8, label="GPU (Cached SuperLU)", zorder=3
    )
    ax_spd.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Legacy Augmented Baseline (1.0×)", zorder=2)

    for bars, x_nudge in ((b_cpu, -2), (b_gpu, 2)):
        for rect in bars:
            h = rect.get_height()
            if h > 0:
                ax_spd.annotate(
                    f"{h:.1f}×",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(x_nudge, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1e293b",
                )

    ax_spd.set_xticks(x)
    ax_spd.set_xticklabels([_format_dof_ticks(d, None) for d in common_dofs], fontsize=9.5)
    ax_spd.set_xlabel("Total System DOFs", fontsize=10.5, fontweight="bold", labelpad=6)
    ax_spd.set_ylabel("Speedup vs. Legacy Augmented Sparse (×)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax_spd.set_title("(c) Forward + Backward AD Speedup\nPartitioned Cached SuperLU vs. Legacy", fontsize=11, fontweight="bold", pad=10)
    ax_spd.set_ylim(0, max(max(cpu_sp + gpu_sp, default=2.0) * 1.22, 2.5))
    ax_spd.grid(True, axis="y", color="#cbd5e1", linestyle="-", linewidth=0.7, alpha=0.8, zorder=0)
    ax_spd.spines["top"].set_visible(False)
    ax_spd.spines["right"].set_visible(False)
    ax_spd.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Shared figure title and bottom legend for panels (a) & (b)
    fig.suptitle(
        "JaxSSO Solver Scaling Performance — CPU & GPU (float64, JIT-compiled value_and_grad)",
        fontsize=14.0,
        fontweight="bold",
        y=0.975,
    )

    ordered_keys = [k for k in style_map if k in legend_handles]
    fig.legend(
        [legend_handles[k] for k in ordered_keys],
        [style_map[k]["short"] for k in ordered_keys],
        loc="lower center",
        bbox_to_anchor=(0.37, 0.015),
        ncol=3,
        fontsize=9.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_results(records, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    platforms = sorted({r["platform"] for r in records})

    style_map = {
        "Old: Augmented + Sparse (SciPy spsolve)": ("#dc2626", "o--", 2.2),
        "Old: Augmented + Sparse (cuSPARSE)": ("#d97706", "^:", 2.0),
        "Old: Augmented + Dense": ("#f97316", "v:", 1.8),
        "New: Partitioned + Sparse (Cached SuperLU)": ("#059669", "o-", 2.5),
        "New: Partitioned + JAX CG (Jacobi)": ("#2563eb", "s-", 2.2),
        "New: Partitioned + Dense": ("#7c3aed", "d-.", 1.9),
    }

    saved_paths = []
    for plat in platforms:
        sub = [r for r in records if r["platform"] == plat]
        dev_title = sub[0]["device_name"]

        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        methods_present = [m for m in style_map if any(r["method"] == m for r in sub)]

        for m in methods_present:
            rows = sorted([r for r in sub if r["method"] == m], key=lambda x: x["ndof"])
            dofs = [r["ndof"] for r in rows]
            fwd_ms = [r["fwd_warm_ms"] for r in rows]
            vg_ms = [r["vg_warm_ms"] for r in rows]
            jit_s = [r["vg_compile_s"] for r in rows]
            color, fmt, lw = style_map[m]

            axes[0].plot(dofs, fwd_ms, fmt, color=color, lw=lw, ms=6, label=m)
            axes[1].plot(dofs, vg_ms, fmt, color=color, lw=lw, ms=6, label=m)
            axes[2].plot(dofs, jit_s, fmt, color=color, lw=lw, ms=6, label=m)

        for ax, title, ylabel in [
            (axes[0], f"Warm Forward Solve ({plat}: {dev_title})", "Time per Solve (ms, log scale)"),
            (axes[1], f"Warm Forward + Backward AD ({plat}: {dev_title})", "value_and_grad Time (ms, log scale)"),
            (axes[2], f"First-Call JIT + Execution ({plat}: {dev_title})", "Compile + First Call (s, log scale)"),
        ]:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Total System DOFs (6 per node)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.grid(True, which="both", alpha=0.3)

        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.0, frameon=True)
        fig.tight_layout()
        p1 = os.path.join(out_dir, f"solver_runtime_scaling_{plat.lower()}.png")
        fig.savefig(p1, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p1)

    if {"CPU", "GPU"}.issubset(set(platforms)):
        showcase_path = os.path.join(out_dir, "solver_scaling_showcase.png")
        plot_showcase(records, showcase_path)
        saved_paths.append(showcase_path)

    return saved_paths


def main():
    parser = argparse.ArgumentParser(description="Benchmark JaxSSO FEA solvers across DOFs on CPU and GPU.")
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[4, 8, 12, 16, 22, 28, 38, 52, 70])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dense-max-ndof-cpu", type=int, default=3500)
    parser.add_argument("--dense-max-ndof-gpu", type=int, default=5500)
    parser.add_argument("--cg-max-ndof-cpu", type=int, default=3500)
    parser.add_argument("--cg-max-ndof-gpu", type=int, default=10000)
    parser.add_argument("--cusparse-max-ndof-gpu", type=int, default=10000)
    parser.add_argument("--out-dir", type=str, default="./benchmark_out")
    parser.add_argument("--replot-json", type=str, default=None, help="Re-generate plots from an existing JSON file without re-running benchmarks.")
    args = parser.parse_args()

    if args.replot_json:
        with open(args.replot_json, "r", encoding="utf-8") as fp:
            all_records = json.load(fp)
        figs = plot_results(all_records, args.out_dir)
        print(f"Re-plotted figures from {args.replot_json}: {figs}")
        return

    devices_to_test = []
    try:
        devices_to_test.append(jax.devices("cpu")[0])
    except RuntimeError:
        pass
    try:
        gpu_devs = jax.devices("gpu")
        if gpu_devs:
            devices_to_test.append(gpu_devs[0])
    except RuntimeError:
        pass

    all_records = []
    for dev in devices_to_test:
        all_records.extend(
            run_suite_on_device(
                dev,
                grid_sizes=args.grid_sizes,
                n_repeats=args.repeats,
                dense_max_ndof_cpu=args.dense_max_ndof_cpu,
                dense_max_ndof_gpu=args.dense_max_ndof_gpu,
                cg_max_ndof_cpu=args.cg_max_ndof_cpu,
                cg_max_ndof_gpu=args.cg_max_ndof_gpu,
                cusparse_max_ndof_gpu=args.cusparse_max_ndof_gpu,
            )
        )

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "solver_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(all_records, fp, indent=2)

    figs = plot_results(all_records, args.out_dir)
    print(f"\nSaved results JSON: {json_path}")
    print(f"Saved figures: {figs}")


if __name__ == "__main__":
    main()
