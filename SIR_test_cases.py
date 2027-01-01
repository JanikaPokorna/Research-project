import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from diffusion_coefficients import (
    DEFAULT_D_EPSILON,
    DEFAULT_TRANSITION_WIDTH,
    diffusion_coefficient,
)
from mesh_utils import load_gmsh_tri_with_boundary_groups
from region_capitals import capital_location, check_capitals
from run_reaction_diffusion_SIR_snapshots_adaptive import DEFAULT_MESH, run_simulation
D_EPSILON = DEFAULT_D_EPSILON


TRANSITION_WIDTH = DEFAULT_TRANSITION_WIDTH
D0 = 1e-3
D_HIGH = 1e-3

HYBRID_INTERFACE_GROUPS = ("RadialInterfaces", "PentagonInterface")
HYBRID_EXCLUDED_PENTAGON_LINES = (0, 1)

TEST_CASES = {
    "REF": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Reference: one Gaussian, uniform diffusion",
    },
    "IC-2G": {
        "initial": {
            "background": 0.0,
            "bumps": [
                ((0.3, 0.5), 0.20, 0.01),
                ((0.7, 0.5), 0.20, 0.01),
            ],
        },
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Two separated outbreak locations",
    },
    "IC-BG": {
        "initial": {
            "background": 0.005,
            "bumps": [((0.5, 0.5), 0.20, 0.01)],
        },
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Background infection plus a Gaussian outbreak",
    },
    "BETA-0": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 0.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        # Nothing grows: the bump only decays and spreads (~100x lower by the second
        # panel), so a linear scale shows nothing. A log scale keeps it visible, and the
        # epicentre dot would cover the whole sigma = 0.01 bump.
        "plot": {"color_scale": "log", "show_epicenters": False},
        "purpose": "No transmission",
    },
    "BETA-05": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 0.5, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Transmission near the homogeneous threshold",
    },
    "GAMMA-2": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 3.0, "gamma": 2.0, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Faster recovery",
    },
    "MU-02": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 3.0, "gamma": 0.5, "mu": 0.2,
        "diffusion": {"kind": "uniform", "D": D0},
        "purpose": "Nonzero demographic turnover",
    },
    "D-LOW": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {"kind": "uniform", "D": 1e-4},
        "purpose": "Lower uniform diffusion",
    },
    "D-ALL": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.20, 0.01)]},
        "beta": 3.0, "compare_regions": (1, 9), "gamma": 0.5, "mu": 0.0,
        "diffusion": {
            "kind": "distance",
            "interface_groups": "ALL_INTERNAL",
            "D_high": D_HIGH,
            "D_epsilon": D_EPSILON,
            "transition_width": TRANSITION_WIDTH,
        },
        "purpose": "Distance-based diffusion near all internal interfaces",
    },
    "CITIES": {
        "initial": {
            "background": 0.0,
            "bumps": [],
            # (region number, amplitude, sigma): Gaussian outbreak at that region's capital
            "cities": [(2, 0.20, 0.01), (5, 0.20, 0.01), (11, 0.20, 0.01)],
        },
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {
            "kind": "distance",
            "interface_groups": "ALL_INTERNAL",
            "D_high": D_HIGH,
            "D_epsilon": D_EPSILON,
            "transition_width": TRANSITION_WIDTH,
        },
        "purpose": (
            "Outbreaks in the capitals of regions 2, 5 and 11 spreading outward "
            "across reduced-diffusion region borders"
        ),
    },
    "D-HYB": {
        "initial": {"background": 0.0, "bumps": [((0.5, 0.5), 0.2, 0.01)]},
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {
            "kind": "distance",
            "interface_groups": HYBRID_INTERFACE_GROUPS,
            "exclude_interface_line_indices": {
                "PentagonInterface": HYBRID_EXCLUDED_PENTAGON_LINES,
            },
            "D_high": D_HIGH,
            "D_epsilon": D_EPSILON,
            "transition_width": TRANSITION_WIDTH,
        },
        "purpose": (
            "Reduced diffusion near all internal interfaces except pentagon "
            "sides 0 and 1, which are adjacent complete geometric lines."
        ),
    },
    "D-ALL-C4": {
        "initial": {
            "background": 0.0,
            "bumps": [],
            "cities": [(4, 0.20, 0.01)],
        },
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {
            "kind": "distance",
            "interface_groups": "ALL_INTERNAL",
            "D_high": D_HIGH,
            "D_epsilon": D_EPSILON,
            "transition_width": TRANSITION_WIDTH,
        },
        "purpose": "As D-ALL, but the outbreak starts at the capital of region 4",
    },
    "D-HYB-C4": {
        "initial": {
            "background": 0.0,
            "bumps": [],
            "cities": [(4, 0.20, 0.05)],
        },
        "beta": 3.0, "gamma": 0.5, "mu": 0.0,
        "diffusion": {
            "kind": "distance",
            "interface_groups": HYBRID_INTERFACE_GROUPS,
            "exclude_interface_line_indices": {
                "PentagonInterface": HYBRID_EXCLUDED_PENTAGON_LINES,
            },
            "D_high": D_HIGH,
            "D_epsilon": D_EPSILON,
            "transition_width": TRANSITION_WIDTH,
        },
        "purpose": "As D-HYB, but the outbreak starts at the capital of region 4",
    },
}


def initial_bumps(initial_spec):
    """All Gaussian bumps ((x, y), amplitude, sigma), city outbreaks at their capitals."""
    bumps = list(initial_spec.get("bumps", []))
    for region, amplitude, sigma in initial_spec.get("cities", []):
        bumps.append((capital_location(region), amplitude, sigma))
    return bumps


def epicenters(case_name):
    """(x, y) centre of every initial Gaussian bump of a test case."""
    return [center for center, _, _ in initial_bumps(TEST_CASES[case_name]["initial"])]


def make_initial_conditions(basis, initial_spec):
    """Build case-specific S, I, R fractions; the solver normalizes total mass."""
    x, y = basis.doflocs
    infected = np.full_like(x, initial_spec["background"], dtype=float)
    for (xc, yc), amplitude, sigma in initial_bumps(initial_spec):
        infected += amplitude * np.exp(
            -((x - xc) ** 2 + (y - yc) ** 2) / (2.0 * sigma**2)
        )
    recovered = np.zeros_like(infected)
    susceptible = 1.0 - infected - recovered
    if np.min(susceptible) < 0.0:
        raise ValueError("Initial condition gives negative susceptible density.")
    return susceptible, infected, recovered


def _interface_segments(
    mesh,
    boundary_groups,
    requested_groups,
    exclude_facet_indices=None,
    exclude_interface_line_indices=None,
):
    """Select named interface facets and optionally omit whole pentagon sides."""
    if requested_groups == "ALL_INTERNAL":
        group_names = tuple(
            name
            for name in boundary_groups
            if name == "InternalInterface" or "interface" in name.lower()
        )
    elif isinstance(requested_groups, str):
        group_names = (requested_groups,)
    else:
        group_names = tuple(requested_groups)

    missing = set(group_names) - boundary_groups.keys()
    if missing:
        raise ValueError(f"Mesh is missing requested interface groups: {sorted(missing)}")
    if not group_names:
        raise ValueError("No internal interface groups were selected.")
    if mesh.facets is None:
        raise ValueError("Mesh facets are unavailable.")

    facets = np.unique(np.concatenate([boundary_groups[name] for name in group_names]))
    excluded = set()
    for group_name, indices in (exclude_interface_line_indices or {}).items():
        if group_name != "PentagonInterface":
            raise ValueError(
                "Whole-line exclusions are currently supported only for "
                "'PentagonInterface'."
            )
        if isinstance(indices, (int, np.integer)):
            indices = (int(indices),)
        elif not isinstance(indices, (tuple, list, np.ndarray)):
            raise ValueError(f"Line indices for {group_name!r} must be an integer or sequence.")
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise ValueError(f"Line indices for {group_name!r} must be integers.")
            line_group = f"PentagonSide_{int(index)}"
            if line_group not in boundary_groups:
                available = sorted(
                    name for name in boundary_groups if name.startswith("PentagonSide_")
                )
                raise ValueError(
                    f"Pentagon line index {index} is unavailable. "
                    f"Available line groups: {available}"
                )
            line_facets = boundary_groups[line_group]
            if not np.isin(line_facets, facets).all():
                raise ValueError(
                    f"Cannot exclude {line_group}: it is not included in the "
                    "selected interface groups."
                )
            excluded.update(line_facets.tolist())

    for group_name, indices in (exclude_facet_indices or {}).items():
        if group_name not in boundary_groups:
            raise ValueError(f"Mesh is missing excluded facet group: {group_name!r}")
        if isinstance(indices, (int, np.integer)):
            indices = (int(indices),)
        elif not isinstance(indices, (tuple, list, np.ndarray)):
            raise ValueError(f"Facet indices for {group_name!r} must be an integer or sequence.")
        group_facets = boundary_groups[group_name]
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise ValueError(f"Facet indices for {group_name!r} must be integers.")
            if index < 0 or index >= len(group_facets):
                raise ValueError(
                    f"Facet index {index} is out of range for group {group_name!r} "
                    f"with {len(group_facets)} facets."
                )
            excluded.add(int(group_facets[index]))

    facets = np.asarray([facet for facet in facets if facet not in excluded], dtype=int)
    if not len(facets):
        raise ValueError("Facet selection is empty after exclusions.")
    return mesh.p[:, mesh.facets[:, facets]].transpose(2, 1, 0)


def make_diffusion_function(diffusion_spec, mesh, boundary_groups):
    """Adapt one case's diffusion specification to the adaptive solver callback."""
    if diffusion_spec["kind"] == "uniform":
        coefficient = diffusion_spec["D"]

        def uniform_diffusion(x, y, _segments, **_kwargs):
            shape = np.broadcast_arrays(np.asarray(x), np.asarray(y))[0].shape
            return np.full(shape, coefficient, dtype=float)

        return uniform_diffusion

    segments = _interface_segments(
        mesh,
        boundary_groups,
        diffusion_spec.get("interface_groups", "ALL_INTERNAL"),
        exclude_facet_indices=diffusion_spec.get("exclude_facet_indices"),
        exclude_interface_line_indices=diffusion_spec.get(
            "exclude_interface_line_indices"
        ),
    )
    if diffusion_spec["kind"] != "distance":
        raise ValueError(f"Unsupported diffusion kind: {diffusion_spec['kind']!r}")

    high = diffusion_spec["D_high"]
    epsilon = diffusion_spec["D_epsilon"]
    width = diffusion_spec["transition_width"]

    def distance_diffusion(x, y, _segments, **_kwargs):
        return diffusion_coefficient(
            x, y, segments,
            D_high=high,
            D_epsilon=epsilon,
            transition_width=width,
        )

    return distance_diffusion


def run_test_case(case_name, mesh_filename=None, **simulation_options):
    """Run one preset using the adaptive solver's configurable API."""
    try:
        case = TEST_CASES[case_name]
    except KeyError as error:
        raise ValueError(f"Unknown SIR test case: {case_name!r}") from error

    selected_mesh = Path(mesh_filename or DEFAULT_MESH)
    if not selected_mesh.is_absolute():
        selected_mesh = PROJECT_DIR / selected_mesh
    mesh, boundary_groups = load_gmsh_tri_with_boundary_groups(selected_mesh)
    cities = case["initial"].get("cities", [])
    if cities:
        check_capitals(mesh, boundary_groups, regions=[region for region, _, _ in cities])

    def case_initial_conditions(basis):
        return make_initial_conditions(basis, case["initial"])

    return run_simulation(
        mesh_filename=str(selected_mesh),
        beta=case["beta"],
        gamma=case["gamma"],
        mu=case["mu"],
        initial_condition_function=case_initial_conditions,
        diffusion_function=make_diffusion_function(
            case["diffusion"], mesh, boundary_groups
        ),
        **simulation_options,
    )
