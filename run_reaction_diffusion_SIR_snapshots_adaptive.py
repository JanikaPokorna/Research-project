import argparse
from collections.abc import Callable
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.tri import Triangulation
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import factorized
from region_metrics import RegionHistory, plot_region_bands

from diffusion_coefficients import (
    DEFAULT_CORE_WIDTH,
    DEFAULT_D_EPSILON,
    DEFAULT_D_HIGH,
    DEFAULT_TRANSITION_WIDTH,
    diffusion_coefficient,
    get_interface_segments,
)
from skfem import Basis, BilinearForm, FacetBasis, LinearForm, asm
from skfem.element import ElementTriP1
from skfem.models.poisson import mass


from mesh_utils import load_gmsh_tri_with_boundary_groups
from plot_style import A4_TEXT_WIDTH_IN, apply_print_fonts, font_scale, print_fonts

DEFAULT_T = 1000  # upper bound only: the run normally ends earlier via the stop criteria
DEFAULT_DT = 1e-3
DEFAULT_MIN_DT = 1e-8
# Early stop. The population is normalised to 1, so these are fractions of the total.
DEFAULT_EXTINCTION_TOL = 1e-6   # stop once total infected ∫I < this (after its peak)
DEFAULT_STEADY_RATE_TOL = 1e-5  # or once ∫(|dS/dt| + |dI/dt| + |dR/dt|) < this (endemic equilibrium)
DEFAULT_STOP_HOLD_TIME = 1.0    # a criterion must hold this long before the run stops
DEFAULT_MESH = "hexagon_irregular_complex_very_refined.msh"
DEFAULT_OUTPUT_DIR = "figures/reaction_diffusion_SIR_snapshots_adaptive"
DEFAULT_FRACTION_OUTPUT_DIR = "figures/reaction_diffusion_SIR_recovered_fraction"
MAX_SNAPSHOTS = 20
FIRST_SNAPSHOT_TIME = 0.0  # time of the first snapshot panel (0 = the initial condition)
# Centres of the Gaussian bumps in the default initial_conditions below.
DEFAULT_EPICENTERS = ((0.25, 0.5), (0.75, 0.5))
# Snapshot figures are placed one per portrait A4 page at the text width; fonts
# come from plot_style so they print at the same size as in every other figure.
LOG_SCALE_DECADES = 6  # depth of the log colour scale (color_scale="log")
EPICENTER_STYLE = dict(
    s=28, c="#8e24aa", edgecolors="white", linewidths=0.8, zorder=4,
)


def snapshot_grid(n_panels: int) -> tuple[int, int]:
    """(rows, cols) for n snapshot panels: two columns, so a portrait A4 page holds
    up to six panels as a 3x2 grid (more panels add rows)."""
    if n_panels <= 1:
        return 1, 1
    return int(np.ceil(n_panels / 2)), 2


def initial_conditions(basis: Basis):
    """Example initial condition with two infected Gaussian peaks."""
    x = basis.doflocs[0]
    y = basis.doflocs[1]

    # I0 = 0.1 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.05 ** 2)) 
    # S0 = 1.0 - I0
    # R0 = np.zeros_like(x)

    I0 = sum(
        0.1 * np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2 * 0.05 ** 2))
        for xc, yc in DEFAULT_EPICENTERS
    )
    S0 = 1.0 - I0
    R0 = np.zeros_like(x)
    return S0, I0, R0


def reaction_terms(S, I, R, nu, beta, mu, gamma, eps=1e-12):
    N = S + I + R
    incidence = beta * S * I / np.maximum(N, eps)

    fS = mu * N - incidence - mu * S
    fI = incidence - (gamma + mu) * I
    fR = gamma * I - mu * R
    return fS, fI, fR


def diffusion_matrix(basis: Basis, coefficient):
    """Build the weak diffusion operator for a spatially varying coefficient D(x, y)."""

    @BilinearForm
    def variable_diffusion(u, v, w):
        x, y = w.x
        return coefficient(x, y) * (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1])

    return asm(variable_diffusion, basis)


def assemble_boundary_fluxes(mesh, boundary_groups, fluxes, basis):
    boundary_load = np.zeros(basis.N)
    for group_name, facets in boundary_groups.items():
        if group_name not in fluxes:
            continue
        flux = fluxes[group_name]

        @LinearForm
        def boundary_flux(v, w):
            return flux * v

        facet_basis = FacetBasis(mesh, ElementTriP1(), facets=facets)
        boundary_load += asm(boundary_flux, facet_basis)
    return boundary_load


class SnapshotBuffer:
    """States on a uniform grid t_k = k * spacing, with bounded memory.

    The end time is not known in advance when the run can stop early, so the
    snapshots cannot be scheduled up front. When the buffer is full, every other
    state is dropped and the spacing doubles, so it always covers [0, t]
    roughly evenly. Each state keeps the actual time it was taken (the solver
    does not land exactly on the grid). States are stored as float32 to save memory.
    """

    def __init__(self, spacing: float, capacity: int):
        self.spacing = spacing
        self.capacity = max(capacity, 4)
        self.states: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.times: dict[int, float] = {}
        self.next_index = 0

    @property
    def next_time(self) -> float:
        return self.next_index * self.spacing

    def add(self, S, I, R, time: float) -> None:
        # Slot of this time; a long step may skip slots, which then stay empty.
        index = max(self.next_index, int(np.floor(time / self.spacing + 1e-9)))
        self.states[index] = tuple(field.astype(np.float32) for field in (S, I, R))
        self.times[index] = float(time)
        self.next_index = index + 1
        if len(self.states) > self.capacity:
            # Merge slot pairs (2j, 2j+1) into slot j, keeping the earlier state.
            states, times = {}, {}
            for k in sorted(self.states):
                if k // 2 not in states:
                    states[k // 2], times[k // 2] = self.states[k], self.times[k]
            self.states, self.times = states, times
            self.spacing *= 2.0
            self.next_index = (self.next_index + 1) // 2

    def nearest(self, time: float):
        index = min(self.states, key=lambda k: abs(self.times[k] - time))
        S, I, R = (field.astype(np.float64) for field in self.states[index])
        return self.times[index], S, I, R

# Snapshot panels after t = 0 are spread evenly in epidemic progress, from 5 % to 99 %
# of the total growth of the attack rate, instead of evenly in time.
PROGRESS_LEVELS = (0.05, 0.99)


def progress_snapshot_times(region_history, mu, t_start, t_end, n_snapshots):
    """Times of the panels after the first, evenly spaced in epidemic progress.

    Progress is the growth of the global attack rate A(t) = ∫(I+R) / ∫N since
    t_start, as a fraction of its total growth over the run. Falls back to evenly
    spaced times when A(t) is no progress measure (mu > 0: recovered people die)
    or barely changes (no outbreak, e.g. beta = 0).
    """
    n_rest = n_snapshots - 1
    times = np.asarray(region_history.times)
    S_k, I_k, R_k = region_history.totals()
    A = (I_k + R_k).sum(axis=1) / (S_k + I_k + R_k).sum(axis=1)
    keep = times >= t_start
    times, A = times[keep], A[keep]
    growth = A[-1] - A[0]
    if mu > 0.0 or growth < 1e-6:
        return np.linspace(t_start, t_end, n_snapshots)[1:]
    levels = A[0] + growth * np.linspace(*PROGRESS_LEVELS, n_rest)
    # first recorded time at which A reaches each level
    idx = np.searchsorted(np.maximum.accumulate(A), levels)
    return times[np.minimum(idx, len(times) - 1)]

def run_simulation(
    mesh_filename: str | None = None,
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
    n_snapshots: int = 6,
    min_dt: float = DEFAULT_MIN_DT,
    max_rejections: int = 20,
    diffusion_function: Callable = diffusion_coefficient,
    d_high: float = DEFAULT_D_HIGH,
    d_epsilon: float = DEFAULT_D_EPSILON,
    transition_width: float = DEFAULT_TRANSITION_WIDTH,
    core_width: float = DEFAULT_CORE_WIDTH,
    initial_condition_function: Callable = initial_conditions,
    beta: float = 3.0,
    gamma: float = 0.5,
    mu: float = 0.0,
    extinction_tol: float | None = DEFAULT_EXTINCTION_TOL,
    steady_rate_tol: float | None = DEFAULT_STEADY_RATE_TOL,
    stop_hold_time: float = DEFAULT_STOP_HOLD_TIME,
    frame_buffer: "SnapshotBuffer | None" = None,
):
    """Integrate up to T, or stop early once the epidemic is over.

    Early stop (tolerance None disables a criterion), with population = 1:
      extinction    ∫I < extinction_tol and ∫I below its peak (the outbreak has died out)
      steady state  ∫(|dS/dt| + |dI/dt| + |dR/dt|) < steady_rate_tol, only if mu > 0
                    (endemic equilibrium; with mu = 0 the outbreak always dies out, and a
                    slow leak through a barrier must not be mistaken for a steady state)
    The criterion must hold without a break for stop_hold_time.
    """
    if T < 0.0:
        raise ValueError("T must be nonnegative.")
    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if min_dt <= 0.0 or min_dt > dt:
        raise ValueError("min_dt must be positive and no greater than dt.")
    if not 1 <= n_snapshots <= MAX_SNAPSHOTS:
        raise ValueError(f"n_snapshots must be between 1 and {MAX_SNAPSHOTS}.")
    if max_rejections < 0:
        raise ValueError("max_rejections must be nonnegative.")
    if not all(np.isfinite(value) and value >= 0.0 for value in (beta, gamma, mu)):
        raise ValueError("beta, gamma, and mu must be finite and nonnegative.")
    for name, tol in (("extinction_tol", extinction_tol), ("steady_rate_tol", steady_rate_tol)):
        if tol is not None and not (np.isfinite(tol) and tol > 0.0):
            raise ValueError(f"{name} must be positive or None.")
    if not (np.isfinite(stop_hold_time) and stop_hold_time >= 0.0):
        raise ValueError("stop_hold_time must be finite and nonnegative.")

    msh_path = mesh_filename or str(Path(__file__).resolve().parent / DEFAULT_MESH)
    mesh, boundary_groups = load_gmsh_tri_with_boundary_groups(msh_path)
    interface_segments = get_interface_segments(mesh, boundary_groups)
    basis = Basis(mesh, ElementTriP1())
    region_history = RegionHistory(mesh, boundary_groups)

    # Zero flux through the outer boundary: a closed population.
    boundary_fluxes = {
        name: 0.0 for name in boundary_groups if name != "InternalInterface"
    }
    boundary_load = assemble_boundary_fluxes(mesh, boundary_groups, boundary_fluxes, basis)

    M = asm(mass, basis)
    # Row-sum mass lumping reduces small negative undershoots in P1 states.
    M = diags(np.asarray(M.sum(axis=1)).ravel())

    nu = 0.0

    def region_diffusion(x, y):
        return diffusion_function(
            x,
            y,
            interface_segments,
            D_high=d_high,
            D_epsilon=d_epsilon,
            transition_width=transition_width,
            core_width=core_width,
        )

    DS = DI = DR = region_diffusion
    Kdiffusion = diffusion_matrix(basis, DS)
    KS = KI = KR = Kdiffusion

    S, I, R = initial_condition_function(basis)
    ones = np.ones(basis.N)
    initial_total = float(ones @ (M @ (S + I + R)))

    if initial_total <= 0:
        raise ValueError("Initial total population must be positive.")

    S /= initial_total
    I /= initial_total
    R /= initial_total

    print("Initial total population:",
      float(ones @ (M @ (S + I + R))))
    region_history.record(0.0, S, I, R)
    picard_maxit = 20
    picard_tol = 1e-8
    positivity_tol = 1e-12

    # The end time is unknown when stopping early: keep the early snapshot exactly
    # and an evenly thinned record of states, then pick snapshots once the run ends.
    first_snapshot_time = min(FIRST_SNAPSHOT_TIME, T)
    first_snapshot = (0.0, S.copy(), I.copy(), R.copy())
    snapshot_buffer = SnapshotBuffer(spacing=min(0.01, T) if T > 0.0 else 1.0,
                                    capacity=max(8 * n_snapshots, 100))
    snapshot_buffer.add(S, I, R, 0.0)
    if frame_buffer is not None:
        frame_buffer.add(S, I, R, 0.0)

    infected_peak = float(ones @ (M @ I))
    stop_condition_since = None
    stop_reason = None

    current_time = 0.0
    dt_current = dt
    step_number = 0
    solver_cache = {}
    while current_time < T:
        landing_times = [T]
        if current_time < first_snapshot_time:
            landing_times.append(first_snapshot_time)
        next_target = min(landing_times)
        proposed_dt = min(dt_current, next_target - current_time)
        if proposed_dt <= 0.0:
            break

        trial_dt = proposed_dt
        rejections = 0
        accepted = False
        

        while not accepted:
            failure_reason = "unknown failure"
            solve_system = solver_cache.get(trial_dt)
            if solve_system is None:
                if len(solver_cache) >= 6:
                    solver_cache.clear()  # bound memory: each entry stores a full LU factorisation
                solve_system = factorized(((M / trial_dt) + Kdiffusion).tocsc())
                solver_cache[trial_dt] = solve_system

            rhsS_base = (M @ S) / trial_dt
            rhsI_base = (M @ I) / trial_dt
            rhsR_base = (M @ R) / trial_dt
            Sk, Ik, Rk = S.copy(), I.copy(), R.copy()
            converged = False
            state_scale = max(
                1.0,
                float(np.max(np.abs(S))),
                float(np.max(np.abs(I))),
                float(np.max(np.abs(R))),
            )
            allowed_negative = positivity_tol * state_scale

            for iteration in range(picard_maxit):
                fS, fI, fR = reaction_terms(Sk, Ik, Rk, nu, beta, mu, gamma)
                bS = rhsS_base + (M @ fS) + boundary_load
                bI = rhsI_base + (M @ fI) + boundary_load
                bR = rhsR_base + (M @ fR) + boundary_load

                Snew = cast(np.ndarray, solve_system(bS))
                Inew = cast(np.ndarray, solve_system(bI))
                Rnew = cast(np.ndarray, solve_system(bR))
                new_state = (Snew, Inew, Rnew)

                if not all(np.isfinite(field).all() for field in new_state):
                    failure_reason = f"non-finite iterate at Picard iteration {iteration + 1}"
                    break

                minimum_value = min(float(field.min()) for field in new_state)
                if minimum_value < -allowed_negative:
                    failure_reason = (
                        f"negative compartment value {minimum_value:.3e} at "
                        f"Picard iteration {iteration + 1}"
                    )
                    break

                # Remove only tiny negative round-off values within the tolerance.
                Snew, Inew, Rnew = (np.maximum(field, 0.0) for field in new_state)
                err = max(
                    np.linalg.norm(Snew - Sk),
                    np.linalg.norm(Inew - Ik),
                    np.linalg.norm(Rnew - Rk),
                )
                normU = max(
                    np.linalg.norm(Snew),
                    np.linalg.norm(Inew),
                    np.linalg.norm(Rnew),
                    1.0,
                )
                relative_change = err / normU
                Sk, Ik, Rk = Snew, Inew, Rnew

                if relative_change < picard_tol:
                    converged = True
                    break

            if converged:
                change_rate = sum(
                    float(ones @ (M @ np.abs(new - old)))
                    for new, old in ((Sk, S), (Ik, I), (Rk, R))
                ) / trial_dt
                S, I, R = Sk, Ik, Rk
                accepted = True
                step_number += 1
                new_time = current_time + trial_dt
                if abs(new_time - next_target) <= 1e-12 * max(1.0, next_target):
                    new_time = next_target  # land exactly on snapshot grid times
                current_time = min(new_time, T)
                region_history.record(current_time, S, I, R)
                if rejections:
                    print(
                        f"Accepted t={current_time:.6f} with dt={trial_dt:.3e} "
                        f"after {rejections} rejected attempt(s); "
                        f"Picard iterations={iteration + 1}."
                    )
                if rejections:
                    dt_current = min(dt, trial_dt * 1.25)
                else:
                    dt_current = min(dt, dt_current * 1.25)
                continue

            if failure_reason == "unknown failure":
                failure_reason = (
                    f"Picard did not converge in {picard_maxit} iterations "
                    f"(relative change={relative_change:.3e})"
                )

            rejections += 1
            if rejections > max_rejections:
                raise FloatingPointError(
                    f"Could not accept a step near t={current_time:.6g} after "
                    f"{max_rejections} rejections; last failure: {failure_reason}."
                )

            trial_dt *= 0.5
            if trial_dt < min_dt:
                raise FloatingPointError(
                    f"Required dt fell below min_dt={min_dt:.3e} near "
                    f"t={current_time:.6g}; last failure: {failure_reason}."
                )
            print(
                f"Rejected step near t={current_time:.6f}; retrying with "
                f"dt={trial_dt:.3e} ({failure_reason})."
            )

        if first_snapshot[0] < first_snapshot_time <= current_time:
            first_snapshot = (float(current_time), S.copy(), I.copy(), R.copy())
        if current_time >= snapshot_buffer.next_time:
            snapshot_buffer.add(S, I, R, current_time)
        if frame_buffer is not None and current_time >= frame_buffer.next_time:
            frame_buffer.add(S, I, R, current_time)

        if step_number % 1000 == 0:
            print(f"Accepted step {step_number}, t={current_time:.6f}, dt-next={dt_current:.3e}")

        infected_total = float(ones @ (M @ I))
        infected_peak = max(infected_peak, infected_total)
        reason = None
        if (extinction_tol is not None and infected_total < extinction_tol
                and infected_total < infected_peak):
            reason = f"epidemic died out (total infected {infected_total:.3e} < {extinction_tol:.1e})"
        elif steady_rate_tol is not None and mu > 0.0 and change_rate < steady_rate_tol:
            reason = f"steady state reached (rate of change {change_rate:.3e} < {steady_rate_tol:.1e})"
        if reason is None:
            stop_condition_since = None
        else:
            if stop_condition_since is None:
                stop_condition_since = current_time
            if current_time - stop_condition_since >= stop_hold_time:
                stop_reason = reason
                break

    if stop_reason is not None:
        print(f"Stopped early at t={current_time:.6f} after {step_number} steps: {stop_reason}.")
    else:
        print(f"Reached T={T:g} after {step_number} steps without meeting a stop criterion.")

    final_state = (float(current_time), S.copy(), I.copy(), R.copy())
    if n_snapshots == 1 or current_time == 0.0:
        snapshots = [final_state]
    else:
        panel_times = progress_snapshot_times(
            region_history, mu, first_snapshot[0], current_time, n_snapshots
        )
        snapshots = [first_snapshot]
        snapshots += [snapshot_buffer.nearest(time) for time in panel_times]

    final_total = float(ones @ (M @ (S + I + R)))
    print(f"Final total population: {final_total:.12f}")
    print(f"Change in total population: {final_total - 1.0:.3e}")
    return mesh, snapshots, region_history

def add_stop_arguments(parser: argparse.ArgumentParser) -> None:
    """CLI options for the early-stop criteria shared by the SIR runners."""
    parser.add_argument("--extinction-tol", type=float, default=DEFAULT_EXTINCTION_TOL,
                        help="Stop once total infected falls below this after its peak.")
    parser.add_argument("--steady-rate-tol", type=float, default=DEFAULT_STEADY_RATE_TOL,
                        help="Stop once the total rate of change of S, I, R falls below this.")
    parser.add_argument("--stop-hold-time", type=float, default=DEFAULT_STOP_HOLD_TIME,
                        help="How long a stop criterion must hold before stopping.")
    parser.add_argument("--no-early-stop", action="store_true",
                        help="Always integrate to --t-end.")


def stop_options(args: argparse.Namespace) -> dict:
    if args.no_early_stop:
        return {"extinction_tol": None, "steady_rate_tol": None}
    return {
        "extinction_tol": args.extinction_tol,
        "steady_rate_tol": args.steady_rate_tol,
        "stop_hold_time": args.stop_hold_time,
    }


def plot_recovered_fraction_snapshots(
    mesh,
    snapshots,
    output_dir: str | Path,
    output_prefix: str | None = None,
    epicenters=(),
    color_scale: str = "linear",
):
    """Save S, I, R fraction panels; ``epicenters`` are (x, y) outbreak origins
    drawn as a dot on every panel.

    S, I and R share one colour range per run, set by the infected fraction:
    ``color_scale="linear"`` spans 0 to the largest infected fraction rounded up to
    0.05; larger S and R values get the top colour. ``color_scale="log"`` is for runs
    where the fields barely leave their background (e.g. no transmission): it shows
    I, R and the susceptible deficit 1 - S on a log scale LOG_SCALE_DECADES decades
    below the largest infected fraction."""
    if color_scale not in ("linear", "log"):
        raise ValueError(f"color_scale must be 'linear' or 'log', not {color_scale!r}.")
    output_dir = Path(output_dir)
    epicenters = np.asarray(epicenters, dtype=float).reshape(-1, 2)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not snapshots:
        raise ValueError("No snapshots were generated.")
    if output_prefix is not None and (
        Path(output_prefix).name != output_prefix or output_prefix in {".", ".."}
    ):
        raise ValueError("output_prefix must be a filename prefix, not a path.")
    filename_prefix = f"{output_prefix}_" if output_prefix else ""

    triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
    boundary_edges = mesh.facets[:, mesh.boundary_facets()]
    boundary_segments = mesh.p[:, boundary_edges].transpose(2, 1, 0)
    compartment_fractions = {name: [] for name in ("S", "I", "R")}
    for _, susceptible, infected, recovered in snapshots:
        total = susceptible + infected + recovered
        for name, values in zip(("S", "I", "R"), (susceptible, infected, recovered)):
            fraction = np.divide(
                values,
                total,
                out=np.zeros_like(values),
                where=total > 1e-12,
            )
            if not np.isfinite(fraction).all():
                raise ValueError(f"{name} fractions contain non-finite values.")
            compartment_fractions[name].append(fraction)

        active = total > 1e-12
        fraction_sum = (
            compartment_fractions["S"][-1]
            + compartment_fractions["I"][-1]
            + compartment_fractions["R"][-1]
        )
        if not np.allclose(fraction_sum[active], 1.0, rtol=1e-10, atol=1e-10):
            raise ValueError("Compartment fractions do not sum to one.")

    fields = (
        ("S", "Susceptible fraction", "viridis"),
        ("I", "Infected fraction", "magma"),
        ("R", "Recovered fraction", "cividis"),
    )
    log_scale = color_scale == "log"
    labels = {name: (label, f"{name} / (S + I + R)") for name, label, _ in fields}
    for name, (label, _) in labels.items():
        values = compartment_fractions[name]
        fraction_min = min(float(v.min()) for v in values)
        fraction_max = max(float(v.max()) for v in values)
        if fraction_min < -1e-10 or fraction_max > 1.0 + 1e-10:
            raise ValueError(
                f"{label} outside [0, 1]: [{fraction_min:.6g}, {fraction_max:.6g}]."
            )
    if log_scale:
        # S sits near 1: show how far it has dropped, 1 - S, instead.
        compartment_fractions["S"] = [1.0 - v for v in compartment_fractions["S"]]
        labels["S"] = ("Susceptible deficit 1 - S", "1 - S / (S + I + R)")

    # One colour scale for S, I and R of a run, taken from the infected fraction so the
    # spread of the infection stays readable; larger S and R values get the top colour.
    infected_max = max(float(v.max()) for v in compartment_fractions["I"])
    exceeds_scale = {}
    if log_scale:
        color_max = max(infected_max, 1e-12)
        # Values below the floor get the bottom colour (log of 0 is undefined).
        color_min = color_max * 10.0 ** (-LOG_SCALE_DECADES)
        norm = LogNorm(vmin=color_min, vmax=color_max)
    else:
        # Largest infected fraction shown, rounded up to 0.05.
        color_min = 0.0
        color_max = max(np.ceil(infected_max * 20.0) / 20.0, 0.05)
        norm = Normalize(vmin=color_min, vmax=color_max)
    for name in ("S", "I", "R"):
        exceeds_scale[name] = any(
            float(v.max()) > color_max * (1 + 1e-9) for v in compartment_fractions[name]
        )

    for name, _, cmap in fields:
        field_values = compartment_fractions[name]
        label, colorbar_label = labels[name]
        if log_scale:
            color_levels = np.geomspace(color_min, color_max, 31)
        else:
            color_levels = np.linspace(color_min, color_max, 31)
        # tricontourf leaves values exactly on the top level unfilled (e.g. S = 1 where
        # no one is infected yet); nudging the top level up keeps them in the last band.
        color_levels[-1] += 1e-9 * color_max
        # Fields that never leave the background (e.g. R at t = 0) sit on the bottom level.
        color_levels[0] -= 1e-9 * color_max

        n_panels = len(snapshots)
        rows, cols = snapshot_grid(n_panels)
        # Exactly the A4 text width, so the figure prints at 100 % in portrait.
        fig_width = A4_TEXT_WIDTH_IN
        font = print_fonts(fig_width)
        # Bare maps, one shared colorbar, and the times listed once in the title.
        fig, axes = plt.subplots(
            rows, cols, figsize=(fig_width, 2.5 * rows + 0.9),
            constrained_layout=True, squeeze=False,
        )
        axes = axes.ravel()

        contour = None
        for idx in range(n_panels):
            ax = axes[idx]
            contour = ax.tricontourf(
                triangulation,
                # Clip round-off above the top level, which would otherwise be left unfilled.
                np.clip(field_values[idx], color_levels[0], color_max),
                levels=color_levels,
                norm=norm,
                cmap=cmap,
            )
            ax.add_collection(
                LineCollection(
                    boundary_segments,
                    colors="black",
                    linewidths=0.7,
                    zorder=3,
                )
            )
            if len(epicenters):
                ax.scatter(epicenters[:, 0], epicenters[:, 1], **EPICENTER_STYLE)
            ax.set_aspect("equal")
            ax.set_axis_off()

        for ax in axes[n_panels:]:
            ax.set_visible(False)
        if contour is not None:
            # Round tick values (0, 0.2, ... or 0, 0.05, ...), not the contour levels.
            if log_scale:
                # One tick per decade, plus the top of the scale.
                ticks = [10.0 ** k for k in range(int(np.ceil(np.log10(color_min))),
                                                  int(np.floor(np.log10(color_max))) + 1)]
                if not np.isclose(ticks[-1], color_max):
                    ticks.append(color_max)
            else:
                ticks = [tick for tick in MaxNLocator(nbins=5).tick_values(color_min, color_max)
                         if color_min - 1e-12 <= tick <= color_max + 1e-12]
            mappable = ScalarMappable(norm=norm, cmap=cmap)
            colorbar = fig.colorbar(
                mappable, ax=axes[:n_panels].tolist(), shrink=0.7, aspect=30,
                # Arrow on top when some values lie above the scale (shown in the top colour).
                extend="max" if exceeds_scale[name] else "neither",
            )
            colorbar.set_ticks(ticks)
            if log_scale:
                colorbar.set_ticklabels([f"{tick:.2g}" for tick in ticks])
                colorbar.ax.minorticks_off()
            colorbar.set_label(colorbar_label, fontsize=font["label"],
                               labelpad=6.0 * font_scale(fig_width))
            colorbar.ax.tick_params(labelsize=font["ticks"])
            # At most six times per line so the title fits above the panels.
            times = [f"{time:.2f}" for time, _, _, _ in snapshots]
            times_text = ",\n".join(", ".join(times[i:i + 6]) for i in range(0, len(times), 6))
            fig.suptitle(
                f"{label} at t = {times_text}\n(panels read left to right, top to bottom)",
                fontsize=font["title"],
            )

        if name == "R":
            combined_name = (
                f"{filename_prefix}"
                "reaction_diffusion_SIR_recovered_fraction_snapshots_adaptive.png"
            )
        else:
            combined_name = (
                f"{filename_prefix}"
                f"reaction_diffusion_SIR_{name}_fraction_snapshots_adaptive.png"
            )
        fraction_path = output_dir / combined_name
        fig.savefig(fraction_path, dpi=200)
        plt.close(fig)

        print(
            f"Saved {label.lower()} {n_panels}-panel plot to {fraction_path}; "
            f"colour bar {color_min:g}..{color_max:g}{' (log)' if log_scale else ''}, ticks {[round(float(t), 3) for t in ticks]}."
        )


def plot_snapshots(mesh, snapshots, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not snapshots:
        raise ValueError("No snapshots were generated.")

    triangulation = Triangulation(mesh.p[0], mesh.p[1], triangles=mesh.t.T)
    fields = (
        ("S", "Susceptible density", 1, "viridis"),
        ("I", "Infected density", 2, "magma"),
        ("R", "Recovered density", 3, "cividis"),
    )

    for field_name, field_label, field_index, cmap in fields:
        field_values = [snapshot[field_index] for snapshot in snapshots]
        vmin = min(float(values.min()) for values in field_values)
        vmax = max(float(values.max()) for values in field_values)
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-12

        rows, cols = snapshot_grid(len(snapshots))
        fig, axes = plt.subplots(
            rows, cols, figsize=(A4_TEXT_WIDTH_IN, 2.8 * rows), constrained_layout=True,
            squeeze=False,
        )
        axes = axes.ravel()

        for idx, (time, _, _, _) in enumerate(snapshots):
            ax = axes[idx]
            contour = ax.tricontourf(
                triangulation,
                field_values[idx],
                levels=30,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            ax.set_aspect("equal")
            ax.set_title(f"t = {time:.3f}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            fig.colorbar(contour, ax=ax, label=field_name)

        for ax in axes[len(snapshots):]:
            ax.set_visible(False)

        if field_name == "I":
            combined_name = "reaction_diffusion_SIR_snapshots_adaptive.png"
        else:
            combined_name = f"reaction_diffusion_SIR_{field_name}_snapshots_adaptive.png"
        combined_path = output_dir / combined_name
        apply_print_fonts(fig)
        fig.savefig(combined_path, dpi=200)
        plt.close(fig)

        for idx, (time, _, _, _) in enumerate(snapshots):
            fig_single, ax_single = plt.subplots(figsize=(5, 4))
            contour = ax_single.tricontourf(
                triangulation,
                field_values[idx],
                levels=30,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
            )
            ax_single.set_aspect("equal")
            ax_single.set_title(f"{field_label} at t = {time:.3f}")
            fig_single.colorbar(contour, ax=ax_single, label=field_name)
            apply_print_fonts(fig_single)
            fig_single.tight_layout()
            if field_name == "I":
                image_name = f"adaptive_snapshot_{idx + 1:02d}.png"
            else:
                image_name = f"adaptive_{field_name}_snapshot_{idx + 1:02d}.png"
            fig_single.savefig(output_dir / image_name, dpi=200)
            plt.close(fig_single)

        print(f"Saved {field_name} snapshot panels to {combined_path}")

    print(f"Saved individual snapshots in {output_dir}")


def main(
    mesh_filename: str | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_snapshots: int = 6,
    T: float = DEFAULT_T,
    dt: float = DEFAULT_DT,
    min_dt: float = DEFAULT_MIN_DT,
    max_rejections: int = 20,
    recovered_fraction_only: bool = True,
    fraction_output_dir: str | Path = DEFAULT_FRACTION_OUTPUT_DIR,
    diffusion_function: Callable = diffusion_coefficient,
    d_high: float = DEFAULT_D_HIGH,
    d_epsilon: float = DEFAULT_D_EPSILON,
    transition_width: float = DEFAULT_TRANSITION_WIDTH,
    core_width: float = DEFAULT_CORE_WIDTH,
    output_prefix: str | None = None,
    extinction_tol: float | None = DEFAULT_EXTINCTION_TOL,
    steady_rate_tol: float | None = DEFAULT_STEADY_RATE_TOL,
    stop_hold_time: float = DEFAULT_STOP_HOLD_TIME,
):
    mesh, snapshots, region_history = run_simulation(
        mesh_filename=mesh_filename,
        T=T,
        dt=dt,
        n_snapshots=n_snapshots,
        min_dt=min_dt,
        max_rejections=max_rejections,
        diffusion_function=diffusion_function,
        d_high=d_high,
        d_epsilon=d_epsilon,
        transition_width=transition_width,
        core_width=core_width,
        extinction_tol=extinction_tol,
        steady_rate_tol=steady_rate_tol,
        stop_hold_time=stop_hold_time,
    )
    plot_recovered_fraction_snapshots(
        mesh, snapshots, fraction_output_dir, output_prefix=output_prefix,
        epicenters=DEFAULT_EPICENTERS,
    )
    prefix = f"{output_prefix}_" if output_prefix else ""
    for metric in ("prevalence", "attack_rate"):
        plot_region_bands(
            mesh, region_history,
            Path(fraction_output_dir) / f"{prefix}region_bands_{metric}.png",
            metric=metric,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run reaction-diffusion SIR with rejected/retried adaptive time steps."
    )
    parser.add_argument("mesh", nargs="?", help="Optional path to a .msh file.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Legacy output directory retained for compatibility; the script now saves only recovered-fraction plots.",
    )
    parser.add_argument(
        "--fraction-output-dir",
        default=DEFAULT_FRACTION_OUTPUT_DIR,
        help="Folder for recovered-fraction and region-metric plots.",
    )
    parser.add_argument(
        "--output-prefix",
        help="Optional prefix for saved recovered-fraction plot filenames.",
    )
    parser.add_argument("--n-snapshots", type=int, default=6)
    parser.add_argument("--t-end", type=float, default=DEFAULT_T,
                        help="Maximum end time; the run usually stops earlier.")
    add_stop_arguments(parser)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="Initial and maximum time step.")
    parser.add_argument("--min-dt", type=float, default=DEFAULT_MIN_DT)
    parser.add_argument("--max-rejections", type=int, default=20)
    parser.add_argument("--d-high", type=float, default=DEFAULT_D_HIGH)
    parser.add_argument("--d-epsilon", type=float, default=DEFAULT_D_EPSILON)
    parser.add_argument("--transition-width", type=float, default=DEFAULT_TRANSITION_WIDTH    )
    parser.add_argument("--core-width", type=float, default=DEFAULT_CORE_WIDTH)
    args = parser.parse_args()

    main(
        mesh_filename=args.mesh,
        output_dir=args.output_dir,
        n_snapshots=args.n_snapshots,
        T=args.t_end,
        dt=args.dt,
        min_dt=args.min_dt,
        max_rejections=args.max_rejections,
        d_high=args.d_high,
        d_epsilon=args.d_epsilon,
        transition_width=args.transition_width,
        core_width=args.core_width,
        recovered_fraction_only=True,
        fraction_output_dir=args.fraction_output_dir,
        output_prefix=args.output_prefix,
        **stop_options(args),
    )
