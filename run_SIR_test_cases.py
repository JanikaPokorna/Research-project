import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from SIR_test_cases import TEST_CASES, run_test_case
from region_capitals import REGION_CAPITALS, capital_location
from region_metrics import plot_region_bands, plot_region_comparison, plot_region_key
from run_reaction_diffusion_SIR_snapshots_adaptive import (
    DEFAULT_DT,
    DEFAULT_MIN_DT,
    DEFAULT_T,
    MAX_SNAPSHOTS,
    add_stop_arguments,
    plot_recovered_fraction_snapshots,
    stop_options,
    SnapshotBuffer,
    progress_snapshot_times,
)
from sir_video import save_fraction_video

DEFAULT_CASE_OUTPUT_DIR = PROJECT_DIR / "figures" / "SIR_test_case_results"


def epicenters(case_name):
    """(x, y) centre of every initial Gaussian bump; city outbreaks sit at their capitals."""
    initial = TEST_CASES[case_name]["initial"]
    centers = [center for center, _, _ in initial.get("bumps", [])]
    centers += [capital_location(region) for region, _, _ in initial.get("cities", [])]
    return centers


def main():
    parser = argparse.ArgumentParser(
        description="Run selected adaptive SIR presets and save separate plots."
    )
    parser.add_argument(
        "cases",
        nargs="*",
        choices=tuple(TEST_CASES),
        help="Preset names to run; defaults to all available test cases.",
    )
    parser.add_argument("--mesh", help="Optional path to a .msh file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CASE_OUTPUT_DIR,
        help=f"Folder for case-specific plots (default: {DEFAULT_CASE_OUTPUT_DIR}).",
    )
    parser.add_argument("--t-end", type=float, default=DEFAULT_T,
                        help="Maximum end time; the run usually stops earlier.")
    add_stop_arguments(parser)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--min-dt", type=float, default=DEFAULT_MIN_DT)
    parser.add_argument(
        "--n-snapshots",
        type=int,
        default=6,
        choices=range(1, MAX_SNAPSHOTS + 1),
        metavar=f"1..{MAX_SNAPSHOTS}",
    )
    parser.add_argument("--max-rejections", type=int, default=20)
    parser.add_argument("--video", action="store_true",
                    help="Also save a video of the infected fraction.")
    args = parser.parse_args()

    case_names = args.cases or list(TEST_CASES)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case_name in case_names:
        print(f"Running SIR test case {case_name}...")
        frame_buffer = SnapshotBuffer(spacing=0.02, capacity=240) if args.video else None
        mesh, snapshots, region_history = run_test_case(
            case_name,
            mesh_filename=args.mesh,
            T=args.t_end,
            dt=args.dt,
            min_dt=args.min_dt,
            n_snapshots=args.n_snapshots,
            max_rejections=args.max_rejections,
            frame_buffer=frame_buffer,
            **stop_options(args),
        )
        if frame_buffer is not None:
            # End the video when 99 % of the final attack rate is reached (skips the tail);
            # the last of the progress-based snapshot times is exactly that moment.
            t_video_end = progress_snapshot_times(
                region_history, TEST_CASES[case_name]["mu"], 0.0, region_history.times[-1], 6
            )[-1]
            frames = [
                (frame_buffer.times[k], *(field.astype(float) for field in state))
                for k, state in sorted(frame_buffer.states.items())
                if frame_buffer.times[k] <= t_video_end
            ]
            save_fraction_video(
                mesh, frames, args.output_dir / f"{case_name}_infected_video.mp4",
                title=f"{case_name}: infected fraction",
                epicenters=epicenters(case_name),
            )
        plot_options = TEST_CASES[case_name].get("plot", {})
        plot_recovered_fraction_snapshots(
            mesh, snapshots, args.output_dir, output_prefix=case_name,
            epicenters=epicenters(case_name) if plot_options.get("show_epicenters", True) else (),
            color_scale=plot_options.get("color_scale", "linear"),
        )
        compare = TEST_CASES[case_name].get("compare_regions")
        if compare:
            plot_region_comparison(
                region_history,
                compare,
                args.output_dir / f"{case_name}_regions_{'_'.join(map(str, compare))}_attack_rate.png",
                metric="attack_rate",
            )
        outbreak_regions = [
            region for region, _, _ in TEST_CASES[case_name]["initial"].get("cities", [])
        ]
        plot_region_key(
            mesh,
            region_history.boundary_groups,
            args.output_dir / f"{case_name}_region_key.png",
            capitals=REGION_CAPITALS if outbreak_regions else None,
            outbreak_regions=outbreak_regions,
        )
        for metric in ("prevalence", "attack_rate"):
            plot_region_bands(
                mesh,
                region_history,
                args.output_dir / f"{case_name}_region_bands_{metric}.png",
                metric=metric,
                capitals=REGION_CAPITALS if outbreak_regions else None,
                outbreak_regions=outbreak_regions,
            )


if __name__ == "__main__":
    main()
