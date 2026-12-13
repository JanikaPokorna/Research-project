"""Plot the initial infected Gaussian bump for three widths sigma, side by side.

Uses the same make_initial_conditions as the SIR test cases, evaluated at the
mesh nodes (the P1 degrees of freedom), so the figure shows exactly what the
solver starts from (before the solver rescales total population to 1).
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from mesh_utils import load_gmsh_tri_with_boundary_groups
from run_reaction_diffusion_SIR_snapshots_adaptive import DEFAULT_MESH
from SIR_test_cases import make_initial_conditions

BUMP_SPECS = (
    [((0.5, 0.5), 0.10, 0.01)],
    [((0.5, 0.5), 0.10, 0.02)],
    [((0.5, 0.5), 0.10, 0.05)],
)
DEFAULT_OUTPUT = PROJECT_DIR / "figures" / "initial_condition_bumps.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=str(PROJECT_DIR / DEFAULT_MESH))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    mesh, _ = load_gmsh_tri_with_boundary_groups(args.mesh)
    nodes = SimpleNamespace(doflocs=mesh.p)          # P1 dofs = mesh nodes
    triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
    outline = mesh.p[:, mesh.facets[:, mesh.boundary_facets()]].transpose(2, 1, 0)

    infected = [
        make_initial_conditions(nodes, {"background": 0.0, "bumps": bumps})[1]
        for bumps in BUMP_SPECS
    ]
    color_max = max(float(values.max()) for values in infected)
    levels = np.linspace(0.0, color_max, 31)

    fig, axes = plt.subplots(1, len(BUMP_SPECS), figsize=(3.6 * len(BUMP_SPECS), 3.4),
                             constrained_layout=True)
    contour = None
    for ax, bumps, values in zip(axes, BUMP_SPECS, infected):
        contour = ax.tricontourf(triangulation, values, levels=levels, cmap="magma",
                                 vmin=0.0, vmax=color_max)
        ax.add_collection(LineCollection(outline, colors="black", linewidths=0.7))
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(rf"$\sigma$ = {bumps[0][2]:g}", fontsize=11)

    fig.colorbar(contour, ax=axes.tolist(), label=r"Initial infected density $I_0$",
                 shrink=0.85, ticks=np.linspace(0.0, color_max, 6))
    fig.suptitle("Initial Gaussian bump at (0.5, 0.5), amplitude 0.1", fontsize=11)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    fig.savefig(args.output.with_suffix(".eps"), format="eps")
    plt.close(fig)
    print(f"Saved {args.output} (+ .eps)")


if __name__ == "__main__":
    main()
