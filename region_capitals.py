"""A capital city for each region of the default mesh.

Region numbers follow ``region_metrics.region_labels`` (1-based, reading order:
top to bottom, then left to right), so they match the "Region key" plots.

Each capital sits at (approximately) the region's most interior point, i.e. the
mesh node farthest from the region's outline. ``clearance`` is that distance:
a Gaussian bump of width sigma stays inside its region when 3 * sigma is below
it.
"""

import numpy as np

from region_metrics import region_labels

# region number -> (x, y, clearance to the region outline)
REGION_CAPITALS = {
    1: (0.40, 0.80, 0.097),
    2: (0.19, 0.62, 0.115),
    3: (0.80, 0.60, 0.098),
    4: (0.49, 0.64, 0.075),
    5: (0.61, 0.57, 0.071),
    6: (0.38, 0.56, 0.062),
    7: (0.39, 0.44, 0.055),
    8: (0.60, 0.43, 0.061),
    9: (0.49, 0.40, 0.049),
    10: (0.21, 0.37, 0.129),
    11: (0.77, 0.38, 0.112),
    12: (0.49, 0.23, 0.124),
}


def capital_location(region: int) -> tuple[float, float]:
    try:
        x, y, _ = REGION_CAPITALS[region]
    except KeyError as error:
        raise ValueError(
            f"No capital defined for region {region}; known regions: {sorted(REGION_CAPITALS)}"
        ) from error
    return x, y


def check_capitals(mesh, boundary_groups, regions=None) -> None:
    """Raise if a capital does not lie inside its own region on this mesh."""
    labels = region_labels(mesh, boundary_groups)
    n_regions = labels.max() + 1
    if n_regions != len(REGION_CAPITALS):
        raise ValueError(
            f"Mesh has {n_regions} regions but {len(REGION_CAPITALS)} capitals are defined."
        )
    regions = sorted(REGION_CAPITALS) if regions is None else list(regions)
    points = np.array([capital_location(k) for k in regions]).T
    triangles = mesh.element_finder()(points[0], points[1])
    for region, triangle in zip(regions, triangles):
        found = labels[triangle] + 1
        if found != region:
            raise ValueError(
                f"Capital of region {region} at {capital_location(region)} lies in region {found}."
            )
