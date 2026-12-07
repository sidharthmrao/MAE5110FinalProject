"""Compare phase-rate MPC against fixed-rate playback using paired seeds.

Example:
    uv run --frozen scripts/evaluate_go2osc_mpc.py \
        --load_run RUN_NAME --checkpoint 2000 --seeds 1 2 3
"""

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path


CASES = {
    "forward": (0.7, 0.0, 0.0),
    "reverse": (-0.4, 0.0, 0.0),
    "hold": (0.0, 0.0, 0.0),
    "lateral": (0.3, 0.2, 0.0),
    "yaw": (0.3, 0.0, 0.4),
    "combined": (0.6, -0.15, -0.3),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument(
        "--task",
        choices=("go2osc", "go2osc_impulse", "go2osc_stairs"),
        default="go2osc",
    )
    parser.add_argument("--experiment-name")
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="Override random trial seeds."
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("fixed", "mpc", "oracle", "open-loop"),
    )
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--gait", choices=("free", "trot", "walk", "pace", "bound"))
    parser.add_argument("--initial-trot", action="store_true")
    parser.add_argument(
        "--stair-rise", type=float, help="Three-tread stair rise in metres."
    )
    parser.add_argument("--terrain-aware", action="store_true")
    parser.add_argument("--forward-speed", type=float, default=CASES["forward"][0])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("logs/go2osc/mpc_comparison")
    )
    args = parser.parse_args()
    if args.seeds is None:
        args.seeds = random.SystemRandom().sample(range(2**31), 3)
    impulse_task = args.task in {"go2osc_impulse", "go2osc_stairs"}
    if args.task == "go2osc_stairs" and args.stair_rise is None:
        parser.error("choose a playback stair height with --stair-rise")
    if impulse_task:
        args.cases = args.cases or (
            ["forward"]
            if args.stair_rise is not None
            else ["forward", "hold", "reverse"]
        )
        args.gait = args.gait or "trot"
        args.modes = args.modes or ["fixed", "mpc", "oracle", "open-loop"]
        if args.gait != "trot" or any(any(CASES[case][1:]) for case in args.cases):
            parser.error("go2osc_impulse requires trot and straight-line cases")
    else:
        args.cases = args.cases or ["forward", "lateral", "yaw", "combined"]
        args.gait = args.gait or "free"
        args.modes = args.modes or ["fixed", "mpc"]
        if "open-loop" in args.modes:
            parser.error("open-loop impulse requires --task go2osc_impulse")
    args.experiment_name = args.experiment_name or args.task
    if not math.isfinite(args.seconds) or args.seconds < 0.02:
        parser.error("--seconds must be finite and at least one control step (0.02 s)")
    if not math.isfinite(args.forward_speed) or not 0 < args.forward_speed <= 1:
        parser.error("--forward-speed must be in (0, 1] m/s")
    if args.initial_trot and args.gait != "free":
        parser.error("--initial-trot applies to free gait")
    if args.stair_rise is not None and (
        not impulse_task
        or not math.isfinite(args.stair_rise)
        or args.stair_rise <= 0
        or any(CASES[case][0] <= 0 for case in args.cases)
    ):
        parser.error(
            "stair trials require go2osc_impulse, a positive rise and forward cases"
        )
    if args.terrain_aware and (
        args.stair_rise is None or set(args.modes) - {"mpc", "oracle"}
    ):
        parser.error(
            "--terrain-aware requires --stair-rise and velocity feedback modes"
        )
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    playback = Path(__file__).with_name("play_go2osc_mpc.py")
    rows = []
    for case in args.cases:
        forward, lateral, yaw = CASES[case]
        if case == "forward":
            forward = args.forward_speed
        for seed in args.seeds:
            for mode in args.modes:
                result_path = output / f"{case}_seed{seed}_{mode}.json"
                command = [
                    sys.executable,
                    str(playback),
                    "--task",
                    args.task,
                    "--load_run",
                    args.load_run,
                    "--checkpoint",
                    str(args.checkpoint),
                    "--experiment_name",
                    args.experiment_name,
                    "--seed",
                    str(seed),
                    "--headless",
                    "--no-plots",
                    "--seconds",
                    str(args.seconds),
                    "--gait",
                    args.gait,
                    "--target-speed",
                    str(forward),
                    "--target-lateral",
                    str(lateral),
                    "--target-yaw",
                    str(yaw),
                    "--summary-json",
                    str(result_path),
                ]
                if mode == "fixed":
                    command.append("--no-mpc")
                elif mode == "oracle":
                    command.append("--oracle-velocity")
                elif mode == "open-loop":
                    impulse = 0.02 * (int(forward > 0) - int(forward < 0))
                    command.extend(["--no-mpc", "--open-loop-impulse", str(impulse)])
                if args.initial_trot:
                    command.append("--initial-trot")
                if args.stair_rise is not None:
                    command.extend(["--stair-rise", str(args.stair_rise)])
                if args.terrain_aware:
                    command.append("--terrain-aware")
                print(f"{case}, seed {seed}, {mode}", flush=True)
                subprocess.run(command, check=True)
                rows.append(
                    {
                        "case": case,
                        "mode": mode,
                        "run": args.load_run,
                        "experiment": args.experiment_name,
                        "checkpoint": args.checkpoint,
                        **json.loads(result_path.read_text()),
                    }
                )
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    if args.stair_rise is not None:
        for mode in args.modes:
            trials = [row["staircase"] for row in rows if row["mode"] == mode]
            topped = sum(row["all_feet_reached_top"] for row in trials)
            completed = sum(row["completed"] for row in trials)
            print(
                f"{mode}: {topped}/{len(trials)} reached the top, {completed} completed"
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    x = np.arange(len(args.cases))
    metrics = (
        ("Forward RMSE (m/s)", lambda r: r["velocity_rmse"][0]),
        ("Lateral RMSE (m/s)", lambda r: r["velocity_rmse"][1]),
        ("Yaw RMSE (rad/s)", lambda r: r["velocity_rmse"][2]),
        ("Time simulated (s)", lambda r: r["elapsed_seconds"]),
        (
            "Per-foot vertical waveform RMSE (BW)",
            lambda r: np.mean(r["vertical_force_rmse"]),
        ),
        ("Total vertical RMSE to 1 BW", lambda r: r["total_vertical_rmse_to_one_bw"]),
    )
    for ax, (label, metric) in zip(axes.flat, metrics):
        for mode, shift, color in (
            ("fixed", -0.30, "#707b86"),
            ("mpc", -0.10, "#b65e10"),
            ("oracle", 0.10, "#226a83"),
            ("open-loop", 0.30, "#7460a0"),
        ):
            if mode not in args.modes:
                continue
            samples = [
                [metric(r) for r in rows if r["case"] == case and r["mode"] == mode]
                for case in args.cases
            ]
            ax.bar(
                x + shift,
                [np.mean(s) for s in samples],
                0.19,
                color=color,
                alpha=0.6,
                label=mode,
            )
            for position, values in zip(x + shift, samples):
                ax.scatter([position] * len(values), values, color=color, s=12)
        ax.set_xticks(x, args.cases, rotation=25)
        ax.set_ylabel(label)
        ax.legend()
    image = output / "comparison.png"
    fig.savefig(image, dpi=160)
    plt.close(fig)
    if impulse_task:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        ax.axline((0, 0), slope=1, color="#707b86", linestyle="--")
        for mode in args.modes:
            windows = [
                w for row in rows if row["mode"] == mode for w in row["impulse_windows"]
            ]
            if windows:
                ax.scatter(
                    [w["command_bw_s"] for w in windows],
                    [w["measured_bw_s"] for w in windows],
                    alpha=0.55,
                    label=mode,
                )
        ax.set(
            xlabel="Commanded impulse (BW·s)",
            ylabel="Measured impulse (BW·s)",
            title="Completed impulse windows",
        )
        if ax.collections:
            ax.legend()
        fig.savefig(output / "impulse_response.png", dpi=160)
        plt.close(fig)
    print(f"Saved paired results: {output / 'summary.json'}")
    print(f"Saved comparison plot: {image}")


if __name__ == "__main__":
    main()
