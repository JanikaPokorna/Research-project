import argparse
from collections import Counter
from math import atan2, hypot, pi
from pathlib import Path

import gmsh


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_GEOMETRY = PROJECT_DIR / "Testovaci_a_nepotrebne_kody" / "complex_mesh.geo"
DEFAULT_OUTPUT = PROJECT_DIR / "hexagon_irregular_complex_very_refined.msh"
DEFAULT_SIZE = 0.008
DEFAULT_INTERFACE_SIZE = 0.002      # h_fine inside the barrier
DEFAULT_INTERFACE_DIST_MIN = 0.02   # = core_width + transition_width in diffusion_coefficients.py
DEFAULT_INTERFACE_DIST_MAX = 0.05   # size reaches DEFAULT_SIZE here

INTERNAL_INTERFACE_GROUP = "InternalInterface"
RADIAL_INTERFACE_GROUP = "RadialInterfaces"
PENTAGON_INTERFACE_GROUP = "PentagonInterface"
PENTAGON_SIDE_GROUP_PREFIX = "PentagonSide_"


def add_internal_interface_groups() -> dict[str, int]:
    curve_uses = Counter()
    for _, surface_tag in gmsh.model.getEntities(2):
        for dimension, curve_tag in gmsh.model.getBoundary(
            [(2, surface_tag)], combined=False, oriented=False
        ):
            if dimension == 1:
                curve_uses[curve_tag] += 1

    internal_curves = [tag for tag, uses in curve_uses.items() if uses > 1]
    if not internal_curves:
        raise RuntimeError("The complex geometry has no shared internal curves.")

    endpoint_counts = Counter()
    curve_endpoints = {}
    for curve_tag in internal_curves:
        endpoints = [
            tag
            for dimension, tag in gmsh.model.getBoundary(
                [(1, curve_tag)], combined=False, oriented=False
            )
            if dimension == 0
        ]
        if len(endpoints) != 2:
            raise RuntimeError(
                f"Expected two endpoints for internal curve {curve_tag}, "
                f"got {len(endpoints)}."
            )
        curve_endpoints[curve_tag] = endpoints
        endpoint_counts.update(endpoints)

    max_degree = max(endpoint_counts.values())
    center_points = [
        point_tag
        for point_tag, degree in endpoint_counts.items()
        if degree == max_degree
    ]
    if len(center_points) != 1:
        raise RuntimeError(
            "Could not uniquely identify the center point of the radial interfaces."
        )
    center_x, center_y, _ = gmsh.model.getValue(0, center_points[0], [])

    xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(-1, -1)
    geometry_tolerance = 1e-9 * max(xmax - xmin, ymax - ymin)
    radial_curves = []
    pentagon_curves = []
    for curve_tag, endpoints in curve_endpoints.items():
        point_a = gmsh.model.getValue(0, endpoints[0], [])
        point_b = gmsh.model.getValue(0, endpoints[1], [])
        dx = point_b[0] - point_a[0]
        dy = point_b[1] - point_a[1]
        segment_length = hypot(dx, dy)
        if segment_length <= geometry_tolerance:
            raise RuntimeError(f"Internal curve {curve_tag} has zero length.")

        perpendicular_distances = (
            abs(dx * (point_a[1] - center_y) - dy * (point_a[0] - center_x))
            / segment_length,
            abs(dx * (point_b[1] - center_y) - dy * (point_b[0] - center_x))
            / segment_length,
        )
        if max(perpendicular_distances) <= geometry_tolerance:
            radial_curves.append(curve_tag)
        else:
            pentagon_curves.append(curve_tag)

    if not radial_curves or not pentagon_curves:
        raise RuntimeError(
            "Expected both radial interfaces and internal polygon interfaces."
        )

    pentagon_lines = {}
    for curve_tag in pentagon_curves:
        point_a, point_b = (
            gmsh.model.getValue(0, point_tag, []) for point_tag in curve_endpoints[curve_tag]
        )
        dx = point_b[0] - point_a[0]
        dy = point_b[1] - point_a[1]
        length = hypot(dx, dy)
        ux, uy = dx / length, dy / length
        if ux < -geometry_tolerance or (
            abs(ux) <= geometry_tolerance and uy < 0.0
        ):
            ux, uy = -ux, -uy
        nx, ny = -uy, ux
        offset = nx * point_a[0] + ny * point_a[1]
        line_key = (round(ux, 10), round(uy, 10), round(offset, 10))
        pentagon_lines.setdefault(line_key, []).append(curve_tag)

    if len(pentagon_lines) != 5:
        raise RuntimeError(
            "Expected five straight pentagon sides, "
            f"found {len(pentagon_lines)}."
        )

    ordered_pentagon_lines = []
    for line_key, curves in pentagon_lines.items():
        ux, uy, _ = line_key
        points = [
            gmsh.model.getValue(0, point_tag, [])
            for curve_tag in curves
            for point_tag in curve_endpoints[curve_tag]
        ]
        projections = [ux * point[0] + uy * point[1] for point in points]
        projection_min, projection_max = min(projections), max(projections)
        midpoint_projection = (projection_min + projection_max) / 2.0
        midpoint_normal = line_key[2]
        midpoint_x = ux * midpoint_projection + (-uy) * midpoint_normal
        midpoint_y = uy * midpoint_projection + ux * midpoint_normal
        ordered_pentagon_lines.append(
            (midpoint_y, midpoint_x, line_key, curves, projection_min, projection_max)
        )
    start_index = min(
        range(len(ordered_pentagon_lines)),
        key=lambda index: (
            -ordered_pentagon_lines[index][0],
            ordered_pentagon_lines[index][1],
        ),
    )
    start_angle = atan2(
        ordered_pentagon_lines[start_index][0] - center_y,
        ordered_pentagon_lines[start_index][1] - center_x,
    )
    ordered_pentagon_lines.sort(
        key=lambda item: (
            start_angle - atan2(item[0] - center_y, item[1] - center_x)
        )
        % (2.0 * pi)
    )

    existing_tags = [
        tag for dimension, tag in gmsh.model.getPhysicalGroups(1) if dimension == 1
    ]
    physical_tag = max(existing_tags, default=0) + 1
    groups = [
        (INTERNAL_INTERFACE_GROUP, internal_curves),
        (RADIAL_INTERFACE_GROUP, radial_curves),
        (PENTAGON_INTERFACE_GROUP, pentagon_curves),
    ]
    for index, (_, _, _, curves, _, _) in enumerate(ordered_pentagon_lines):
        groups.append((f"{PENTAGON_SIDE_GROUP_PREFIX}{index}", curves))

    group_counts = {}
    for offset, (name, curves) in enumerate(groups):
        group_tag = gmsh.model.addPhysicalGroup(1, curves, physical_tag + offset)
        gmsh.model.setPhysicalName(1, group_tag, name)
        group_counts[name] = len(curves)
    for index, (_, _, _, _, projection_min, projection_max) in enumerate(
        ordered_pentagon_lines
    ):
        _, _, line_key, _, _, _ = ordered_pentagon_lines[index]
        ux, uy, offset = line_key
        start = (ux * projection_min - uy * offset, uy * projection_min + ux * offset)
        end = (ux * projection_max - uy * offset, uy * projection_max + ux * offset)
        print(
            f"{PENTAGON_SIDE_GROUP_PREFIX}{index}: "
            f"({start[0]:.6g}, {start[1]:.6g}) to "
            f"({end[0]:.6g}, {end[1]:.6g})."
        )
    return group_counts

def add_interface_refinement(fine: float, coarse: float, dist_min: float, dist_max: float) -> None:
    """Background size field h(d), d = distance to the InternalInterface curves."""
    group_tag = next(
        tag for dim, tag in gmsh.model.getPhysicalGroups(1)
        if gmsh.model.getPhysicalName(dim, tag) == INTERNAL_INTERFACE_GROUP
    )
    curves = [int(c) for c in gmsh.model.getEntitiesForPhysicalGroup(1, group_tag)]

    field = gmsh.model.mesh.field
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", curves)
    field.setNumber(distance, "Sampling", 500)   # points per curve used to evaluate d

    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", distance)
    field.setNumber(threshold, "SizeMin", fine)
    field.setNumber(threshold, "SizeMax", coarse)
    field.setNumber(threshold, "DistMin", dist_min)
    field.setNumber(threshold, "DistMax", dist_max)
    field.setAsBackgroundMesh(threshold)

def generate_mesh(
    geometry: Path,
    output: Path,
    size: float,
    interface_size: float = DEFAULT_INTERFACE_SIZE,
    dist_min: float = DEFAULT_INTERFACE_DIST_MIN,
    dist_max: float = DEFAULT_INTERFACE_DIST_MAX,
) -> None:
    if size <= 0.0:
        raise ValueError("Mesh size must be positive.")
    if not 0.0 < interface_size <= size:
        raise ValueError("Require 0 < interface_size <= size.")
    if not 0.0 <= dist_min < dist_max:
        raise ValueError("Require 0 <= dist_min < dist_max.")

    geometry = geometry.resolve()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMin", interface_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.open(str(geometry))
        group_counts = add_internal_interface_groups()
        add_interface_refinement(interface_size, size, dist_min, dist_max)
        gmsh.model.mesh.generate(2)

        triangle_count = 0
        for element_type in gmsh.model.mesh.getElements(dim=2)[0]:
            _, dimension, _, nodes_per_element, *_ = gmsh.model.mesh.getElementProperties(
                element_type
            )
            if dimension == 2 and nodes_per_element == 3:
                element_tags = gmsh.model.mesh.getElementsByType(element_type)[0]
                triangle_count += len(element_tags)

        if triangle_count == 0:
            raise RuntimeError("Gmsh did not generate any linear triangles.")

        gmsh.write(str(output))
        print(f"Generated {triangle_count} triangles at target size {size:g}.")
        for group_name, curve_count in group_counts.items():
            print(f"Tagged {curve_count} shared curves as {group_name}.")
        print(f"Saved refined complex hexagon mesh to {output}")
    finally:
        gmsh.finalize()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a refined mesh from the complex irregular hexagon geometry."
    )
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--size", type=float, default=DEFAULT_SIZE)
    parser.add_argument("--interface-size", type=float, default=DEFAULT_INTERFACE_SIZE)
    parser.add_argument("--interface-dist-min", type=float, default=DEFAULT_INTERFACE_DIST_MIN)
    parser.add_argument("--interface-dist-max", type=float, default=DEFAULT_INTERFACE_DIST_MAX)
    args = parser.parse_args()
    generate_mesh(args.geometry, args.output, args.size,
                  args.interface_size, args.interface_dist_min, args.interface_dist_max)


if __name__ == "__main__":
    main()