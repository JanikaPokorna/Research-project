"""Per-region infection metrics and the region "band" plot.

Regions are the connected pieces of the domain once it is cut along the
InternalInterface curves. For a P1 field u_h and a region Omega_k we use the
exact integral

    U_k = int_{Omega_k} u_h dx = sum_{T in Omega_k} |T| * (u_1 + u_2 + u_3) / 3,

which is a sparse matrix-vector product U = A @ u with
A[k, i] = sum of |T|/3 over triangles T in region k that contain node i.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

from plot_style import A4_TEXT_WIDTH_IN, apply_print_fonts

INTERFACE_GROUP = "InternalInterface"


def triangle_areas(mesh) -> np.ndarray:
    p, t = mesh.p, mesh.t
    u = p[:, t[1]] - p[:, t[0]]
    v = p[:, t[2]] - p[:, t[0]]
    return 0.5 * np.abs(u[0] * v[1] - u[1] * v[0])


def region_labels(mesh, boundary_groups, interface_group: str = INTERFACE_GROUP) -> np.ndarray:
    """Label each triangle with its region index 0..n-1.

    Two triangles are in the same region if they can be connected through
    shared edges that do NOT lie on the interface. Regions are numbered in
    reading order of their centroids: top to bottom, then left to right.
    """
    n_triangles = mesh.t.shape[1]
    f2t = mesh.f2t                                    # (2, n_facets); -1 = no neighbour
    cut = np.zeros(f2t.shape[1], dtype=bool)
    cut[np.asarray(boundary_groups[interface_group])] = True
    joined = (f2t[1] >= 0) & ~cut                     # interior edges not on the interface
    a, b = f2t[0, joined], f2t[1, joined]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_triangles, n_triangles))
    _, labels = connected_components(graph, directed=False)

    areas = triangle_areas(mesh)
    centroids = mesh.p[:, mesh.t].mean(axis=1)        # (2, n_triangles)
    n_regions = labels.max() + 1
    weight = np.bincount(labels, weights=areas, minlength=n_regions)
    cx = np.bincount(labels, weights=areas * centroids[0], minlength=n_regions) / weight
    cy = np.bincount(labels, weights=areas * centroids[1], minlength=n_regions) / weight
    order = np.lexsort((cx, -np.round(cy, 2)))        # primary key: y (descending), then x
    renumber = np.empty(n_regions, dtype=int)
    renumber[order] = np.arange(n_regions)
    return renumber[labels]


def region_integration_matrix(mesh, labels: np.ndarray) -> csr_matrix:
    """A with (A @ u)[k] = integral of the P1 function u over region k (exact)."""
    areas = triangle_areas(mesh)
    rows = np.repeat(labels, 3)
    cols = mesh.t.T.ravel()
    data = np.repeat(areas / 3.0, 3)
    n_regions = labels.max() + 1
    return csr_matrix(coo_matrix((data, (rows, cols)), shape=(n_regions, mesh.p.shape[1])))


class RegionHistory:
    """Records S, I, R integrated over every region at each accepted time step."""

    def __init__(self, mesh, boundary_groups):
        self.boundary_groups = boundary_groups
        self.labels = region_labels(mesh, boundary_groups)
        self.A = region_integration_matrix(mesh, self.labels)
        self.region_area = np.asarray(self.A.sum(axis=1)).ravel()   # |Omega_k|
        self.times: list[float] = []
        self._S: list[np.ndarray] = []
        self._I: list[np.ndarray] = []
        self._R: list[np.ndarray] = []

    def record(self, time: float, S, I, R) -> None:
        self.times.append(float(time))
        self._S.append(self.A @ S)
        self._I.append(self.A @ I)
        self._R.append(self.A @ R)

    @property
    def n_regions(self) -> int:
        return len(self.region_area)

    def totals(self):
        """Arrays of shape (n_times, n_regions): S_k(t), I_k(t), R_k(t)."""
        return np.array(self._S), np.array(self._I), np.array(self._R)

    def metric(self, name: str = "prevalence") -> np.ndarray:
        """Scalar 'sickness' per region and time, shape (n_times, n_regions).

        prevalence    I_k / N_k            share of the region's people infected now
        attack_rate   (I_k + R_k) / N_k    share ever infected so far (never decreases if mu = 0)
        density       I_k / |Omega_k|      infected per unit area (crowding)
        share         I_k / sum_j I_j      region's share of all current infections
        """
        S, I, R = self.totals()
        N = S + I + R
        tiny = 1e-300
        if name == "prevalence":
            return I / np.maximum(N, tiny)
        if name == "attack_rate":
            return (I + R) / np.maximum(N, tiny)
        if name == "density":
            return I / self.region_area[None, :]
        if name == "share":
            return I / np.maximum(I.sum(axis=1, keepdims=True), tiny)
        raise ValueError(f"Unknown metric {name!r}.")


def draw_region_key(ax, mesh, labels, capitals=None, outbreak_regions=()):
    """Neutral map of the numbered regions, optionally with capitals marked."""
    from matplotlib.collections import LineCollection
    from matplotlib.tri import Triangulation

    tri = Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    ax.tripcolor(tri, facecolors=np.zeros(mesh.t.shape[1]), cmap="Greys", vmin=0, vmax=10,
                 edgecolors="none")
    f2t = mesh.f2t
    left, right = f2t[0], f2t[1]
    outline = (right < 0) | (labels[left] != labels[np.maximum(right, 0)])
    segments = mesh.p[:, mesh.facets[:, outline]].transpose(2, 1, 0)
    ax.add_collection(LineCollection(segments, colors="#6b6b6b", linewidths=0.8))
    areas = triangle_areas(mesh)
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    for k in range(int(labels.max()) + 1):
        if capitals is not None and k + 1 in capitals:
            cx, cy = capitals[k + 1][:2]
            outbreak = k + 1 in outbreak_regions
            ax.plot(cx, cy, marker="*" if outbreak else "o",
                    markersize=13 if outbreak else 5,
                    color="#c0392b" if outbreak else "#1f1f1f",
                    markeredgecolor="white", markeredgewidth=0.6, zorder=4)
            x, y = cx, cy + 0.03          # number sits just above its capital
        else:
            mask = labels == k
            w = areas[mask]
            x = np.average(centroids[0, mask], weights=w)
            y = np.average(centroids[1, mask], weights=w)
        ax.text(x, y, str(k + 1), ha="center", va="center", fontsize=8, color="#1f1f1f",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Region key", fontsize=11)


def plot_region_key(mesh, boundary_groups, output_path, capitals=None, outbreak_regions=()):
    """Save the region key map on its own (PNG plus EPS alongside)."""
    from pathlib import Path

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
    draw_region_key(ax, mesh, region_labels(mesh, boundary_groups), capitals, outbreak_regions)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_print_fonts(fig)
    fig.savefig(output_path, dpi=200)
    fig.savefig(output_path.with_suffix(".eps"), format="eps")
    plt.close(fig)
    print(f"Saved region key to {output_path} (+ .eps)")


def plot_region_bands(
    mesh,
    history: RegionHistory,
    output_path,
    metric: str = "prevalence",
    capitals=None,
    outbreak_regions=(),
):
    """Left: map of the numbered regions. Right: one band per region, colour = metric over time.

    ``capitals`` optionally maps region number -> (x, y); capitals are drawn on the map,
    with those in ``outbreak_regions`` highlighted as outbreak sources.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation

    values = history.metric(metric)                                  # (n_times, n_regions)
    times = np.asarray(history.times)
    percent = metric in ("prevalence", "attack_rate", "share")
    if percent:
        values = 100.0 * values
    labels_text = {
        "prevalence": "Share of the region's people infected (%)",
        "attack_rate": "Share of the region's people ever infected (%)",
        "density": "Infected per unit area",
        "share": "Region's share of all infections (%)",
    }[metric]

    # One-hue sequential ramp: light = little infection, dark = a lot.
    cmap = LinearSegmentedColormap.from_list(
        "infection", ("#fdf1e8", "#f9b98f", "#f47230", "#b8461a", "#6b2408")
    )
    vmax = float(values.max()) if values.max() > 0 else 1.0

    # Map above the bands, at the A4 text width.
    fig, (ax_map, ax_band) = plt.subplots(
        2, 1, figsize=(A4_TEXT_WIDTH_IN, 9.0), gridspec_kw={"height_ratios": [1.1, 1]},
        constrained_layout=True,
    )

    draw_region_key(ax_map, mesh, history.labels, capitals, outbreak_regions)

    # Bands: x = time, one row per region, row 1 at the top.
    mesh_plot = ax_band.pcolormesh(
        times, np.arange(1, history.n_regions + 1), values.T,
        cmap=cmap, vmin=0, vmax=vmax, shading="nearest",
    )
    ax_band.set_ylim(history.n_regions + 0.5, 0.5)
    ax_band.set_yticks(np.arange(1, history.n_regions + 1))
    ax_band.tick_params(axis="y", length=0, labelsize=8)
    ax_band.set_xlabel("Time")
    ax_band.set_ylabel("Region")
    ax_band.set_title("Infection in each region over time", fontsize=11)
    for spine in ax_band.spines.values():
        spine.set_visible(False)
    # thin white gaps between bands so rows read as separate strips
    for k in range(1, history.n_regions):
        ax_band.axhline(k + 0.5, color="white", linewidth=1.5)
    fig.colorbar(mesh_plot, ax=ax_band, label=labels_text, shrink=0.9)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_print_fonts(fig)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved region band plot ({metric}) to {output_path}")

# Categorical colours in fixed order: region i of the comparison always gets slot i.
COMPARISON_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
                     "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def plot_region_comparison(history: RegionHistory, regions, output_path,
                           metric: str = "attack_rate", title: str | None = None):
    """Line plot of one metric over time for a few chosen regions.

    regions: region numbers as shown on the region key (1-based), e.g. (1, 9).
    metric:  any name accepted by RegionHistory.metric ("attack_rate", "prevalence", ...).
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    regions = list(regions)
    if not regions or len(regions) > len(COMPARISON_COLORS):
        raise ValueError(f"Choose between 1 and {len(COMPARISON_COLORS)} regions.")
    for k in regions:
        if not 1 <= k <= history.n_regions:
            raise ValueError(f"Region {k} does not exist (regions are 1..{history.n_regions}).")

    times = np.asarray(history.times)
    values = history.metric(metric)                       # (n_times, n_regions)
    percent = metric in ("prevalence", "attack_rate", "share")
    scale = 100.0 if percent else 1.0
    y_label = {
        "attack_rate": "Ever infected (% of region's population)",
        "prevalence": "Currently infected (% of region's population)",
        "density": "Infected per unit area",
        "share": "Share of all infections (%)",
    }[metric]

    fig, ax = plt.subplots(figsize=(A4_TEXT_WIDTH_IN, 3.8), constrained_layout=True)
    for color, k in zip(COMPARISON_COLORS, regions):
        y = scale * values[:, k - 1]
        ax.plot(times, y, color=color, linewidth=2, label=f"Region {k}")

    ax.set_xlabel("Time")
    ax.set_ylabel(y_label)
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(title or f"Regions {', '.join(map(str, regions))}: {y_label.split(' (')[0].lower()}",
                 fontsize=11)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    apply_print_fonts(fig)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved region comparison ({metric}, regions {regions}) to {output_path}")
