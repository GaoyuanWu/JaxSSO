"""
Benchmark Old (Augmented Lagrange-Multiplier) vs. New (Partitioned SPD + Cached SuperLU / Native JAX CG)
solvers across increasing DOF counts on CPU and GPU.

Usage:
    python benchmarks/benchmark_solvers.py --out-dir ./benchmark_out
"""

import argparse
import gc
import json
import os
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from JaxSSO import Model, fe_solve, from_model, strain_energy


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
    dense_max_ndof: int = 2000,
    cg_max_ndof_cpu: int = 3500,
):
    platform_label = device.platform.upper()
    device_name = getattr(device, "device_kind", platform_label)
    print(f"\n=== Benchmarking on {platform_label} ({device_name}) ===")

    methods = [
        ("Old: Augmented + Sparse (spsolve)", "augmented", "sparse", True),
        ("Old: Augmented + Dense", "augmented", "dense", False),
        ("New: Partitioned + Sparse (Cached SuperLU)", "partitioned", "sparse", True),
        ("New: Partitioned + JAX CG (Jacobi)", "partitioned", "cg", False),
        ("New: Partitioned + Dense", "partitioned", "dense", False),
    ]

    records = []
    with jax.default_device(device):
        for n_div in grid_sizes:
            mesh, params = build_curved_quad_dome(n_div)
            params = jax.device_put(params, device)
            ndof = mesh.ndof
            n_free = len(mesh.unknown_id)
            print(f"\nGrid {n_div}x{n_div} -> Total DOFs: {ndof}, Free DOFs: {n_free}")

            ref_se = None
            for label, bc_method, which_solver, host_cb in methods:
                if which_solver == "dense" and ndof > dense_max_ndof:
                    continue
                if which_solver == "cg" and platform_label == "CPU" and ndof > cg_max_ndof_cpu:
                    continue
                fwd_fn = jax.jit(
                    lambda p, _m=mesh, _w=which_solver, _b=bc_method: fe_solve(
                        _m, p, which_solver=_w, enforce_scipy_sparse=True, bc_method=_b
                    )
                )
                vg_fn = jax.jit(
                    jax.value_and_grad(
                        lambda p, _m=mesh, _w=which_solver, _b=bc_method: strain_energy(
                            _m, p, which_solver=_w, enforce_scipy_sparse=True, bc_method=_b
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


def plot_results(records, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    platforms = sorted({r["platform"] for r in records})

    style_map = {
        "Old: Augmented + Sparse (spsolve)": ("#dc2626", "o--", 2.2),
        "Old: Augmented + Dense": ("#f97316", "^:", 1.8),
        "New: Partitioned + Sparse (Cached SuperLU)": ("#16a34a", "o-", 2.5),
        "New: Partitioned + JAX CG (Jacobi)": ("#2563eb", "s-", 2.2),
        "New: Partitioned + Dense": ("#7c3aed", "d-.", 1.8),
    }

    saved_paths = []
    for plat in platforms:
        sub = [r for r in records if r["platform"] == plat]
        dev_title = sub[0]["device_name"]

        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
        methods_present = []
        for m in style_map:
            if any(r["method"] == m for r in sub):
                methods_present.append(m)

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
            ax.set_yscale("log")
            ax.set_xlabel("Total System DOFs (6 per node)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(True, which="both", alpha=0.3)

        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.5, frameon=True)
        fig.tight_layout()
        p1 = os.path.join(out_dir, f"solver_runtime_scaling_{plat.lower()}.png")
        fig.savefig(p1, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(p1)

        # Speedup bar chart relative to Old: Augmented + Sparse (spsolve)
        old_rows = {r["ndof"]: r for r in sub if r["method"] == "Old: Augmented + Sparse (spsolve)"}
        new_sparse_rows = {r["ndof"]: r for r in sub if r["method"] == "New: Partitioned + Sparse (Cached SuperLU)"}
        new_cg_rows = {r["ndof"]: r for r in sub if r["method"] == "New: Partitioned + JAX CG (Jacobi)"}
        common_dofs = sorted(set(old_rows) & set(new_sparse_rows))

        if common_dofs:
            fig2, ax2 = plt.subplots(figsize=(9.5, 4.8))
            x = np.arange(len(common_dofs))
            sp_fwd = [old_rows[d]["fwd_warm_ms"] / new_sparse_rows[d]["fwd_warm_ms"] for d in common_dofs]
            sp_vg = [old_rows[d]["vg_warm_ms"] / new_sparse_rows[d]["vg_warm_ms"] for d in common_dofs]
            cg_vg = [old_rows[d]["vg_warm_ms"] / new_cg_rows[d]["vg_warm_ms"] for d in common_dofs if d in new_cg_rows]

            if len(cg_vg) == len(common_dofs):
                w = 0.26
                b1 = ax2.bar(x - w, sp_fwd, width=w, color="#86efac", edgecolor="#166534", label="New Cached SuperLU (Forward)")
                b2 = ax2.bar(x, sp_vg, width=w, color="#16a34a", edgecolor="#14532d", label="New Cached SuperLU (Fwd + Bwd AD)")
                b3 = ax2.bar(x + w, cg_vg, width=w, color="#2563eb", edgecolor="#1e3a8a", label="New Native JAX CG (Fwd + Bwd AD)")
            else:
                w = 0.34
                b1 = ax2.bar(x - 0.5 * w, sp_fwd, width=w, color="#86efac", edgecolor="#166534", label="New Cached SuperLU (Forward)")
                b2 = ax2.bar(x + 0.5 * w, sp_vg, width=w, color="#16a34a", edgecolor="#14532d", label="New Cached SuperLU (Fwd + Bwd AD)")
                b3 = []

            ax2.axhline(1.0, color="#dc2626", ls="--", lw=1.4, label="Old Augmented Sparse Baseline (1.0x)")
            ax2.set_xticks(x)
            ax2.set_xticklabels([f"{d:,}" for d in common_dofs])
            ax2.set_xlabel("Total System DOFs")
            ax2.set_ylabel("Speedup over Old Augmented Sparse (x faster)")
            ax2.set_title(f"Speedup vs. Legacy Augmented Solver ({plat}: {dev_title})", fontsize=12, fontweight="bold")
            ax2.grid(True, axis="y", alpha=0.3)
            ax2.legend(loc="best", fontsize=9.5)

            for bars_grp in (b1, b2, b3):
                for rect in bars_grp:
                    h = rect.get_height()
                    ax2.annotate(
                        f"{h:.1f}x",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                    )

            fig2.tight_layout()
            p2 = os.path.join(out_dir, f"solver_speedup_{plat.lower()}.png")
            fig2.savefig(p2, dpi=160, bbox_inches="tight")
            plt.close(fig2)
            saved_paths.append(p2)

    return saved_paths


def main():
    parser = argparse.ArgumentParser(description="Benchmark Old vs. New JaxSSO FEA solvers across DOFs.")
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[4, 8, 12, 16, 22, 28])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dense-max-ndof", type=int, default=1800)
    parser.add_argument("--out-dir", type=str, default="./benchmark_out")
    args = parser.parse_args()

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
                dense_max_ndof=args.dense_max_ndof,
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
