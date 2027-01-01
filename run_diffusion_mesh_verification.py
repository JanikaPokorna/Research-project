import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import LinearTriInterpolator, Triangulation
import numpy as np
from scipy.sparse import diags

from skfem import Basis, asm
from skfem.element import ElementTriP1
from skfem.models.poisson import mass

from run_diffusion_transient import DEFAULT_T, initial_condition, run_simulation
from plot_style import A4_TEXT_WIDTH_IN, apply_print_fonts


PROJECT_DIR = Path(__file__).resolve().parent
REFINED_MESHES = (
    "square_nested_16.msh",
    "square_nested_32.msh",
    "square_nested_64.msh",
    "square_nested_128.msh",
)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "figures" / "diffusion_transient_verification"
DEFAULT_DT = 1e-4
BASE_INTERVALS = 16


def time_step_for_mesh(mesh_name: str, base_dt: float = DEFAULT_DT) -> float:
    intervals = int(Path(mesh_name).stem.rsplit("_", 1)[1])
    return base_dt * (BASE_INTERVALS / intervals) ** 2


def exact_solution(x, time: float):
    return 0.5 + 0.5 * np.exp(-(np.pi**2) * time) * np.cos(np.pi * x)


def maximum_edge_length(mesh) -> float:
    edges = ((0, 1), (1, 2), (2, 0))
    return max(
        float(
            np.linalg.norm(
                mesh.p[:, mesh.t[first]] - mesh.p[:, mesh.t[second]], axis=0
            ).max()
        )
        for first, second in edges
    )


def measure_solution(mesh, final_values: np.ndarray, time: float):
    basis = Basis(mesh, ElementTriP1(), intorder=5)
    numerical = basis.interpolate(final_values)
    coordinates = basis.global_coordinates()
    exact = exact_solution(coordinates[0], time)
    l2_error = float(np.sqrt(np.sum((numerical - exact) ** 2 * basis.dx)))

    lumped_mass = diags(np.asarray(asm(mass, basis).sum(axis=1)).ravel())
    initial_values = initial_condition(basis)
    initial_mass = float(np.sum(lumped_mass @ initial_values))
    final_mass = float(np.sum(lumped_mass @ final_values))
    relative_mass_drift = abs(final_mass - initial_mass) / initial_mass

    return l2_error, relative_mass_drift

def save_verification_table(results, output_dir, T, base_dt):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for result in results:
        order = result["observed_order"]
        rows.append([
            str(result["triangles"]),
            str(result["vertices"]),
            f'{result["h_max"]:.5f}',
            f'{result["dt"]:.2e}',
            f'{result["l2_error"]:.6e}',
            f"{order:.3f}" if np.isfinite(order) else "—",
        ])

    headers = [
        "Triangles",
        "Vertices",
        r"$h_{\max}$",
        "$\\Delta t$",
        r"$\|u_h(T)-u(T)\|_{L^2(\Omega)}$",
        "Observed order",
    ]

    fig, ax = plt.subplots(figsize=(A4_TEXT_WIDTH_IN, 1.8 + 0.4 * len(rows)))
    fig.patch.set_facecolor("white")
    ax.set_axis_off()

    ax.set_title(
        "Mesh refinement study: transient diffusion (implicit Euler)\n"
        rf"$T={T:g}$, $\Delta t \propto h^2$, $\Delta t_{{16}}={base_dt:g}$",
        fontsize=15,
        pad=20,
    )

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.14, 0.13, 0.12, 0.12, 0.29, 0.20],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 2.0)

    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#D5DCE4")
        cell.set_linewidth(0.6)

        if row == 0:
            cell.set_facecolor("#243B53")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#EEF3F8" if row % 2 else "white")

    fig.text(
        0.5, 0.04,
        "Error evaluated by element quadrature;\n"
        "order computed between successive mesh levels.",
        ha="center",
        fontsize=9,
        color="#52606D",
    )

    apply_print_fonts(fig)
    fig.tight_layout(rect=(0, 0.12, 1, 1))

    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"diffusion_verification_table.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(fig)

def run_verification(T: float, dt: float, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for mesh_name in REFINED_MESHES:
        mesh_path = PROJECT_DIR / "meshes_diffusion_refinement" / mesh_name
        mesh_dt = time_step_for_mesh(mesh_name, dt)
        mesh, snapshots = run_simulation(
            mesh_filename=str(mesh_path),
            T=T,
            dt=mesh_dt,
            n_snapshots=2,
        )
        final_time, final_values = snapshots[-1]
        l2_error, mass_drift = measure_solution(mesh, final_values, final_time)
        results.append(
            {
                "mesh": mesh_name,
                "vertices": int(mesh.p.shape[1]),
                "triangles": int(mesh.t.shape[1]),
                "h_max": maximum_edge_length(mesh),
                "time": final_time,
                "dt": mesh_dt,
                "l2_error": l2_error,
                "relative_mass_drift": mass_drift,
                "mesh_object": mesh,
                "solution": final_values,
            }
        )

    results.sort(key=lambda result: result["h_max"], reverse=True)
    for previous, current in zip(results, results[1:]):
        current["observed_order"] = np.log(previous["l2_error"] / current["l2_error"]) / np.log(
            previous["h_max"] / current["h_max"]
        )
    if results:
        results[0]["observed_order"] = float("nan")

    save_verification_table(results, output_dir, T, dt)

    csv_path = output_dir / "diffusion_mesh_verification.csv"
    csv_columns = (
        "mesh",
        "vertices",
        "triangles",
        "h_max",
        "dt",
        "time",
        "l2_error",
        "observed_order",
        "relative_mass_drift",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows({key: result[key] for key in csv_columns} for result in results)

    # Stacked, so each panel keeps the full text width when printed.
    fig, (profile_axis, error_axis) = plt.subplots(
        2, 1, figsize=(A4_TEXT_WIDTH_IN, 8.0), constrained_layout=True
    )
    x_line = np.linspace(0.0, 1.0, 301)
    exact_profile = exact_solution(x_line, T)
    profile_axis.plot(
        x_line,
        exact_profile,
        color="black",
        linewidth=2.5,
        label="Analytical solution",
    )
    profile_errors = []
    profile_colors = []
    for result in results:
        mesh = result["mesh_object"]
        triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
        profile = LinearTriInterpolator(triangulation, result["solution"])
        profile_values = profile(x_line, np.full_like(x_line, 0.5))
        profile_line, = profile_axis.plot(
            x_line,
            profile_values,
            linewidth=1.2,
            label=f"{result['vertices']} vertices",
        )
        profile_errors.append(np.asarray(profile_values) - exact_profile)
        profile_colors.append(profile_line.get_color())
    finest_error = profile_errors[-1]
    peak_index = int(np.argmax(np.abs(finest_error)))
    zoom_width = 0.2
    zoom_left = min(max(x_line[peak_index] - zoom_width / 2.0, 0.0), 1.0 - zoom_width)
    zoom_right = zoom_left + zoom_width
    zoom_mask = (x_line >= zoom_left) & (x_line <= zoom_right)
    zoom_errors = np.concatenate([error[zoom_mask] for error in profile_errors])
    error_min = min(float(zoom_errors.min()), 0.0)
    error_max = max(float(zoom_errors.max()), 0.0)
    error_padding = max((error_max - error_min) * 0.12, np.finfo(float).eps)

    # The shaded band marks the x-range shown in the separate zoom figure.
    profile_axis.axvspan(zoom_left, zoom_right, color="#8da8b8", alpha=0.12, zorder=0)
    profile_axis.set_title(f"Solution along y = 0.5 at t = {T:g}")
    profile_axis.set_xlabel("x")
    profile_axis.set_ylabel("u(x, 0.5, t)")
    profile_axis.grid(False)
    profile_axis.legend(loc="upper right")

    mesh_sizes = np.array([result["h_max"] for result in results])
    errors = np.array([result["l2_error"] for result in results])
    error_axis.loglog(mesh_sizes, errors, "o-", label="Measured $L^2$ error")
    reference = errors[0] * (mesh_sizes / mesh_sizes[0]) ** 2
    error_axis.loglog(mesh_sizes, reference, "--", label="$O(h^2)$ reference")
    for result in results[1:]:
        error_axis.annotate(
            f"p={result['observed_order']:.2f}",
            (result["h_max"], result["l2_error"]),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=8,
        )
    error_axis.set_title("Spatial mesh convergence")
    error_axis.set_xlabel("Maximum element edge length h")
    error_axis.set_ylabel("$L^2$ error at final time")
    error_axis.grid(True, which="both", alpha=0.25)
    error_axis.legend()

    fig.suptitle(
        f"Transient diffusion verification (implicit Euler)\n"
        f"dt scales with h², dt16={dt:g}, T={T:g}"
    )
    convergence_path = output_dir / "diffusion_convergence.png"
    apply_print_fonts(fig)
    fig.savefig(convergence_path, dpi=200)
    fig.savefig(convergence_path.with_suffix(".eps"), format="eps")
    plt.close(fig)

    # Zoom on the FEM - analytical error along y = 0.5, in its own figure
    # (it is the shaded band in the profile panel of diffusion_convergence).
    zoom_fig, zoom_axis = plt.subplots(
        figsize=(A4_TEXT_WIDTH_IN, 3.6), constrained_layout=True
    )
    for error, color, result in zip(profile_errors, profile_colors, results):
        zoom_axis.plot(
            x_line,
            error,
            color=color,
            linewidth=1.4,
            label=f"{result['vertices']} vertices",
        )
    zoom_axis.axhline(0.0, color="black", linewidth=0.7, linestyle="--")
    zoom_axis.set_xlim(zoom_left, zoom_right)
    zoom_axis.set_ylim(error_min - error_padding, error_max + error_padding)
    zoom_axis.set_title(f"FEM − analytical along y = 0.5 at t = {T:g} (zoom)")
    zoom_axis.set_xlabel("x")
    zoom_axis.set_ylabel("Solution error")
    zoom_axis.grid(False)
    zoom_axis.legend(loc="best")
    zoom_path = output_dir / "diffusion_profile_zoom.png"
    apply_print_fonts(zoom_fig)
    zoom_fig.savefig(zoom_path, dpi=200)
    zoom_fig.savefig(zoom_path.with_suffix(".eps"), format="eps")
    plt.close(zoom_fig)

    error_fields = [
        np.abs(
            result["solution"]
            - exact_solution(result["mesh_object"].p[0], result["time"])
        )
        for result in results
    ]
    color_max = max(float(error.max()) for error in error_fields)
    if color_max <= 0.0:
        color_max = 1.0
    color_levels = np.linspace(0.0, color_max, 25)

    # Compact font sizes for this 2x2 panel so the plots dominate the figure.
    title_pt, label_pt, tick_pt = 7.5, 7.0, 6.0
    fig, axes = plt.subplots(
        2, 2, figsize=(A4_TEXT_WIDTH_IN, 5.8), constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04, hspace=0.04)
    axes_grid = axes
    axes = axes.ravel()
    error_plot = None
    for index, (axis, result, error) in enumerate(zip(axes, results, error_fields)):
        mesh = result["mesh_object"]
        triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
        error_plot = axis.tricontourf(
            triangulation,
            error,
            levels=color_levels,
            vmin=0.0,
            vmax=color_max,
            cmap="magma",
            extend="max",
        )
        axis.set_aspect("equal")
        axis.set_title(
            f"{result['vertices']:,} vertices, max error = {float(error.max()):.2e}",
            fontsize=title_pt,
            pad=3,
        )
        axis.set_xticks(np.linspace(0.0, 1.0, 6))
        axis.set_yticks(np.linspace(0.0, 1.0, 6))
        axis.tick_params(labelsize=tick_pt, length=2, pad=1.5)
        axis.set_xlabel("x", fontsize=label_pt, labelpad=1)
        axis.set_ylabel("y", fontsize=label_pt, labelpad=1)

    if error_plot is None:
        raise RuntimeError("No mesh error plots were generated.")

    colorbar = fig.colorbar(
        error_plot,
        ax=axes_grid.ravel().tolist(),
        shrink=0.9,
        aspect=40,
        pad=0.02,
        ticks=np.linspace(0.0, color_max, 6),
        format="%.1e",
    )
    colorbar.set_label(r"$|u_h-u_{\mathrm{exact}}|$", fontsize=label_pt)
    colorbar.ax.tick_params(labelsize=tick_pt, length=2)
    fig.suptitle(
        f"Transient diffusion absolute error at t = {T:g} "
        f"(implicit Euler, mesh-dependent $\\Delta t$)",
        fontsize=title_pt + 0.5,
    )
    figure_path = output_dir / "diffusion_mesh_verification.png"
    fig.savefig(figure_path, dpi=300)
    eps_path = figure_path.with_suffix(".eps")
    fig.savefig(eps_path, format="eps")
    plt.close(fig)

    for result in results:
        print(
            f"{result['mesh']}: vertices={result['vertices']}, "
            f"h_max={result['h_max']:.4g}, dt={result['dt']:.3e}, "
            f"L2 error={result['l2_error']:.4e}, "
            f"order={result['observed_order']:.3f}, "
            f"relative mass drift={result['relative_mass_drift']:.3e}"
        )
    print(f"Saved convergence figure to {convergence_path} (+ .eps)")
    print(f"Saved verification figure to {figure_path}")
    print(f"Saved verification figure to {eps_path}")
    print(f"Saved verification data to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify transient diffusion on a sequence of refined square meshes."
    )
    parser.add_argument("--t-end", type=float, default=DEFAULT_T)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    run_verification(T=args.t_end, dt=args.dt, output_dir=args.output_dir)