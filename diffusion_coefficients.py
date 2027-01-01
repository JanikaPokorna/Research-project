import argparse
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np

from mesh_utils import load_gmsh_tri_with_boundary_groups
from plot_style import A4_TEXT_WIDTH_IN, apply_print_fonts

DEFAULT_MESH = "hexagon_irregular_complex_very_refined.msh"
DEFAULT_OUTPUT = "figures/nonuniform_diffusion_preview.png"
DEFAULT_PROFILE_OUTPUT = "figures/diffusion_profile_along_region_line.png"
DEFAULT_D_HIGH = 1.0e-3
# Barrier = flat core (D = D_epsilon for d <= core_width) + smooth ramp of width
# transition_width up to D_high. The physical parameter is the permeability
#   P = 1 / R,  R = int_{-L}^{L} dx / D(x)   (L = core_width + transition_width),
# and D_epsilon is derived from P so the barrier strength is a chosen number.
DEFAULT_PERMEABILITY = 4.6e-5  # value implied by the previous profile (eps=1e-7, w=0.12)
DEFAULT_CORE_WIDTH = 0.01
DEFAULT_TRANSITION_WIDTH = 0.01
INTERFACE_GROUP = "InternalInterface"
DIFFUSION_CMAP = LinearSegmentedColormap.from_list(
    "calm_blue_green",
    ("#19324f", "#315f82", "#438b91", "#75b89b", "#d9e8d5"),
)


def get_interface_segments(mesh, boundary_groups):
    facets = boundary_groups.get(INTERFACE_GROUP)
    if facets is None or len(facets) == 0:
        raise ValueError(
            f"Mesh is missing the {INTERFACE_GROUP!r} physical group; regenerate it "
            "with generate_refined_complex_mesh.py."
        )
    if mesh.facets is None:
        raise ValueError("Mesh facets are unavailable.")
    return mesh.p[:, mesh.facets[:, facets]].transpose(2, 1, 0)


def distance_to_interfaces(x, y, interface_segments):
    """Compute each point's shortest distance to the internal line segments."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    points = np.column_stack((x.ravel(), y.ravel()))
    segments = np.asarray(interface_segments, dtype=float)
    if segments.ndim != 3 or segments.shape[1:] != (2, 2) or len(segments) == 0:
        raise ValueError("interface_segments must have shape (n, 2, 2) and be nonempty.")

    starts = segments[:, 0, :]
    directions = segments[:, 1, :] - starts
    lengths_squared = np.einsum("si,si->s", directions, directions)
    if np.any(lengths_squared <= 0.0):
        raise ValueError("Interface segments must have nonzero length.")

    distances = np.empty(len(points), dtype=float)
    for offset in range(0, len(points), 2048):
        block = points[offset:offset + 2048]
        relative = block[:, None, :] - starts[None, :, :]
        parameter = np.einsum("pmi,mi->pm", relative, directions)
        parameter /= lengths_squared[None, :]
        parameter = np.clip(parameter, 0.0, 1.0)
        nearest = starts[None, :, :] + parameter[:, :, None] * directions[None, :, :]
        squared = np.sum((block[:, None, :] - nearest) ** 2, axis=2)
        distances[offset:offset + len(block)] = np.sqrt(squared.min(axis=1))

    return distances.reshape(x.shape)


def diffusion_profile(distance, D_high, D_epsilon, core_width, transition_width):
    """D as a function of distance d to the interface.

    D(d) = D_eps                                   for d <= core_width
         = D_eps * (D_high / D_eps) ** S(t)        t = (d - core_width) / transition_width in (0, 1)
         = D_high                                  beyond,
    with the C^1 smoothstep S(t) = 3t^2 - 2t^3.
    """
    t = np.clip((np.asarray(distance, dtype=float) - core_width) / transition_width, 0.0, 1.0)
    smooth_ramp = t**2 * (3.0 - 2.0 * t)
    # Ramp is smooth in log D: log D = log D_eps + (log D_high - log D_eps) * S(t)
    return D_epsilon * (D_high / D_epsilon) ** smooth_ramp


def barrier_resistance(D_high, D_epsilon, core_width, transition_width, n=200_001):
    """Continuum resistance R = int dx / D(x) across the whole barrier (both sides)."""
    s = np.linspace(0.0, transition_width, n)
    ramp = np.trapezoid(1.0 / diffusion_profile(s + core_width, D_high, D_epsilon,
                                                core_width, transition_width), s)
    return 2.0 * (core_width / D_epsilon + ramp)


def epsilon_for_permeability(
    permeability=DEFAULT_PERMEABILITY,
    D_high=DEFAULT_D_HIGH,
    core_width=DEFAULT_CORE_WIDTH,
    transition_width=DEFAULT_TRANSITION_WIDTH,
) -> float:
    """Solve R(D_eps) = 1/P for D_eps (R is strictly decreasing in D_eps)."""
    from scipy.optimize import brentq

    target = 1.0 / permeability
    if 2.0 * (core_width + transition_width) / D_high >= target:
        raise ValueError("Permeability too high: barrier cannot be weaker than no barrier.")
    root = brentq(
        lambda eps: barrier_resistance(D_high, eps, core_width, transition_width) - target,
        1e-14, D_high * (1 - 1e-12), xtol=1e-16, rtol=np.float64(1e-12),
    )
    return cast(float, root)

DEFAULT_D_EPSILON = epsilon_for_permeability()


def diffusion_coefficient(
    x,
    y,
    interface_segments,
    D_high=DEFAULT_D_HIGH,
    D_epsilon=DEFAULT_D_EPSILON,
    transition_width=DEFAULT_TRANSITION_WIDTH,
    core_width=DEFAULT_CORE_WIDTH,
):
    """Flat low-D core of half-width core_width around the interfaces, then a smooth ramp."""
    if not np.isfinite(D_epsilon) or not np.isfinite(D_high) or D_epsilon <= 0.0 or D_high <= D_epsilon:
        raise ValueError("Require finite values with 0 < D_epsilon < D_high.")
    if not np.isfinite(transition_width) or transition_width <= 0.0:
        raise ValueError("transition_width must be finite and positive.")
    if not np.isfinite(core_width) or core_width < 0.0:
        raise ValueError("core_width must be finite and nonnegative.")

    distance = distance_to_interfaces(x, y, interface_segments)
    return diffusion_profile(distance, D_high, D_epsilon, core_width, transition_width)


def plot_diffusion_field(
    mesh,
    boundary_groups,
    output_path: str | Path,
    D_high=DEFAULT_D_HIGH,
    D_epsilon=DEFAULT_D_EPSILON,
    transition_width=DEFAULT_TRANSITION_WIDTH,
    core_width=DEFAULT_CORE_WIDTH,
):
    interface_segments = get_interface_segments(mesh, boundary_groups)
    points = mesh.p.T
    values = diffusion_coefficient(
        points[:, 0],
        points[:, 1],
        interface_segments,
        D_high=D_high,
        D_epsilon=D_epsilon,
        transition_width=transition_width,
        core_width=core_width,
    )

    fig, ax = plt.subplots(figsize=(A4_TEXT_WIDTH_IN, 5.2), constrained_layout=True)
    triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
    sc = ax.tripcolor(
        triangulation,
        values,
        cmap=DIFFUSION_CMAP,
        norm=LogNorm(vmin=D_epsilon, vmax=D_high),
        shading="gouraud",
    )
    ax.add_collection(
        LineCollection(interface_segments, colors="#243f57", linewidths=0.4, zorder=3)
    )
    exterior_facets = boundary_groups.get("Exterior")
    if exterior_facets is not None and mesh.facets is not None:
        exterior_segments = mesh.p[:, mesh.facets[:, exterior_facets]].transpose(2, 1, 0)
        ax.add_collection(
            LineCollection(exterior_segments, colors="#172b3a", linewidths=0.8, zorder=4)
        )
    ax.set_aspect("equal")
    ax.set_title("Nonuniform diffusion coefficient", pad=12, weight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(False)
    colorbar = fig.colorbar(sc, ax=ax, label="Diffusion coefficient  D(x, y)", shrink=0.88, pad=0.04)
    colorbar.outline.set_edgecolor("#9aabb5")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    apply_print_fonts(fig)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    eps_output = output.with_suffix(".eps")
    fig.savefig(eps_output, format="eps", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved distance-based diffusion preview to {output} and {eps_output}")


def plot_interface_profile(
    interface_segments,
    output_path=DEFAULT_PROFILE_OUTPUT,
    D_high=DEFAULT_D_HIGH,
    D_epsilon=DEFAULT_D_EPSILON,
    transition_width=DEFAULT_TRANSITION_WIDTH,
    core_width=DEFAULT_CORE_WIDTH,
):
    lengths = np.linalg.norm(interface_segments[:, 1, :] - interface_segments[:, 0, :], axis=1)
    segment = interface_segments[int(np.argmax(lengths))]
    tangent = segment[1] - segment[0]
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    midpoint = segment.mean(axis=0)
    half_width = 1.5 * (core_width + transition_width)
    signed_distance = np.linspace(-half_width, half_width, 601)
    points = midpoint + signed_distance[:, None] * normal
    values = diffusion_coefficient(
        points[:, 0],
        points[:, 1],
        interface_segments,
        D_high=D_high,
        D_epsilon=D_epsilon,
        transition_width=transition_width,
        core_width=core_width,
    )

    fig, ax = plt.subplots(figsize=(A4_TEXT_WIDTH_IN, 3.4), constrained_layout=True)
    ax.plot(signed_distance, values, color="tab:blue", linewidth=2)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Signed distance from internal interface")
    ax.set_ylabel("D")
    ax.set_title("Diffusion coefficient across an internal interface")
    ax.set_ylim(D_epsilon * 0.8, D_high * 1.05)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    apply_print_fonts(fig)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Saved interface diffusion profile to {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot a distance-based coefficient field on the refined complex mesh."
    )
    parser.add_argument("mesh", nargs="?", default=DEFAULT_MESH, help="Path to a .msh file.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--profile-output", default=DEFAULT_PROFILE_OUTPUT)
    parser.add_argument("--d-high", type=float, default=DEFAULT_D_HIGH)
    parser.add_argument("--d-epsilon", type=float, default=DEFAULT_D_EPSILON)
    parser.add_argument("--transition-width", type=float, default=DEFAULT_TRANSITION_WIDTH)
    parser.add_argument("--core-width", type=float, default=DEFAULT_CORE_WIDTH)
    args = parser.parse_args()

    mesh, boundary_groups = load_gmsh_tri_with_boundary_groups(args.mesh)
    interface_segments = get_interface_segments(mesh, boundary_groups)
    plot_diffusion_field(
        mesh,
        boundary_groups,
        args.output,
        D_high=args.d_high,
        D_epsilon=args.d_epsilon,
        transition_width=args.transition_width,
        core_width=args.core_width,
    )
    plot_interface_profile(
        interface_segments,
        output_path=args.profile_output,
        D_high=args.d_high,
        D_epsilon=args.d_epsilon,
        transition_width=args.transition_width,
        core_width=args.core_width,
    )
    print(
        f"Parameters: D_high={args.d_high:.3e}, D_epsilon={args.d_epsilon:.3e}, "
        f"transition_width={args.transition_width:.3f}, core_width={args.core_width:.3f}"
    )
    P = 1.0 / barrier_resistance(args.d_high, args.d_epsilon, args.core_width, args.transition_width)
    print(f"Barrier permeability P = 1/int(dx/D) = {P:.4e}")


if __name__ == "__main__":
    main()