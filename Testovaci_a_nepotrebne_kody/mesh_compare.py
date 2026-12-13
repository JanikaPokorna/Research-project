import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from mesh_utils import load_gmsh_tri
from plot_mesh_boundaries import DEFAULT_MESH as DEFAULT_BOUNDARY_MESH
from plot_mesh_boundaries import draw_mesh_boundaries


DEFAULT_OUTPUT = PROJECT_DIR / "figures" / "mesh_comparison.png"

def plot_mesh_comparison(mesh_path: str | Path, output: str) -> None:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh_path = Path(mesh_path)
    mesh = load_gmsh_tri(str(mesh_path))
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)

    axes[0].triplot(mesh.p[0], mesh.p[1], mesh.t.T, color="#263238", linewidth=0.45)
    axes[0].set_title(
        f"Mesh on hexagon domain.\n"
        f"{mesh.p.shape[1]} points, {mesh.t.shape[1]} triangles"
    )
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].grid(False)

    draw_mesh_boundaries(axes[1], mesh_path)
    figure.suptitle("Mesh and boundary facets", fontsize=16)
    figure.savefig(output_path, dpi=200)
    eps_path = output_path.with_suffix(".eps")
    figure.savefig(eps_path, format="eps", bbox_inches="tight")
    print(f"Saved mesh comparison to {output_path}")
    print(f"Saved mesh comparison to {eps_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a comparison of project meshes.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output image path for the mesh comparison (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()

    mesh_path = PROJECT_DIR / DEFAULT_BOUNDARY_MESH
    plot_mesh_comparison(mesh_path, args.output)


if __name__ == "__main__":
    main()
