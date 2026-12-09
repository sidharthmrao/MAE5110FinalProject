# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo"]
#
# [tool.marimo.runtime]
# # Run this like a normal notebook: top to bottom, one cell at a time. "lazy"
# # turns marimo's reactive execution off, so editing a parameter only marks the
# # cells below it stale instead of instantly re-firing them -- which matters a
# # lot when the cell below clones a repo or launches a training run.
# on_cell_change = "lazy"
# ///
"""BigRedGym cloud training as a marimo notebook (runs on MoLab).

The marimo port of ``notebooks/colab_train.ipynb``: clone/refresh the repo,
install the locked GPU dependency graph with uv, train, then download the
checkpoints as a zip.

    uv run marimo edit notebooks/molab_train.py     # local
    # MoLab: upload this file to molab.marimo.io, pick a GPU runtime, run.

Only marimo itself is imported here; the repo and its dependencies live in a
separate uv environment driven through subprocess, exactly as in the Colab
notebook. Disconnect the runtime when you are done or it keeps burning compute.

How to use it: run the cells in order. Parameters live in their own cell above
each step -- edit the constants, run that cell, then run the step below it. A
step that fails raises, so a red cell means stop and read the log rather than
carry on. Nothing runs on its own, and nothing re-runs behind your back.
"""

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import re
    import subprocess
    import textwrap
    import zipfile
    from pathlib import Path

    import marimo as mo

    return Path, mo, os, re, subprocess, textwrap, zipfile


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # BigRedGym Training in the Cloud!

    | Section | Does |
    |---|---|
    | 1 Setup | Clones/Updates the repo and installs the locked GPU deps with `uv` |
    | 2 Train | Runs `scripts/train.py`, streaming the log below the cell |
    | 3 Results | Graphs training rewards and shows individual episode rewards when available |
    | 4 Download | Zips a run's checkpoints and hands you the download |

    For each cell below, run it using **Shift + Enter**, or hit the small yellow play button on the top right.
    """)
    return


@app.cell
def _(mo, Path, os, subprocess):
    # --- environment ---------------------------------------------------------
    WORK = mo.notebook_dir()

    def _is_checkout(path):
        _result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
        )
        return (
            _result.returncode == 0
            and Path(_result.stdout.strip()).resolve() == path.resolve()
        )

    # A previous failed clone can leave a non-Git directory behind. Preserve
    # it and use the first reusable or empty location on every rerun.
    for _suffix in ("", "_training", *(f"_training_{i}" for i in range(2, 100))):
        _candidate = WORK / f"BigRedGym{_suffix}"
        if (
            not _candidate.exists()
            or _is_checkout(_candidate)
            or (_candidate.is_dir() and not any(_candidate.iterdir()))
        ):
            REPO = _candidate
            break
    else:
        raise RuntimeError(
            "No free BigRedGym checkout directory under the notebook folder"
        )
    if REPO != WORK / "BigRedGym":
        print(f"Existing non-Git folder kept; using {REPO} for the checkout")
    WARP_CACHE = WORK / "warp_cache"
    WARP_CACHE.mkdir(parents=True, exist_ok=True)

    # uv installs to ~/.local/bin; keep the compiled warp kernels across runs.
    _uv_bin = str(Path.home() / ".local/bin")
    if _uv_bin not in os.environ["PATH"].split(os.pathsep):
        os.environ["PATH"] = f"{_uv_bin}{os.pathsep}{os.environ['PATH']}"
    os.environ["WARP_CACHE_PATH"] = str(WARP_CACHE)
    os.environ["MPLBACKEND"] = "Agg"

    # MoLab exports its own Python environment. Remove those settings before
    # selecting the cloned repo's required Python version in the setup cell.
    _shadowing = (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",
    )
    ENV = {
        k: v
        for k, v in os.environ.items()
        if k not in _shadowing and not (k.startswith("UV_") and k != "UV_CACHE_DIR")
    }
    print(f"work dir : {WORK}")
    print(f"repo     : {REPO}")
    return ENV, REPO, WORK


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1 Setup

    This notebook defaults to training `go2trot_stride` on the `dev-go2trot-oscillators` branch.
    """)
    return


@app.cell
def _():
    # --- edit, run this cell, then run the next one --------------------------
    BRANCH = "dev-go2trot-oscillators"
    REPO_URL = "https://github.com/sidharthmrao/MAE5110FinalProject.git"
    return BRANCH, REPO_URL


@app.cell
def _(BRANCH, ENV, REPO, REPO_URL, re, subprocess, textwrap):
    import tomllib

    _script = textwrap.dedent(f"""
        set -euo pipefail

        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

        if [ -e {REPO}/.git ]; then
            git -C {REPO} remote set-url origin {REPO_URL}
            git -C {REPO} fetch origin {BRANCH}
            git -C {REPO} checkout {BRANCH}
            git -C {REPO} pull --ff-only origin {BRANCH}
        else
            git clone --branch {BRANCH} {REPO_URL} {REPO}
        fi

    """)
    subprocess.run(["bash", "-c", _script], check=True, env=ENV)
    with (REPO / "pyproject.toml").open("rb") as _file:
        _requires = tomllib.load(_file)["project"]["requires-python"]
    _match = re.search(r"(?:==|>=|~=)\s*(\d+\.\d+)", _requires)
    if _match is None:
        raise ValueError(f"Cannot select a Python version from {_requires!r}")
    _python_version = _match.group(1)
    ENV["UV_PYTHON"] = _python_version
    _commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, env=ENV, text=True
    ).strip()
    print(f"repo checkout: {BRANCH} @ {_commit}; requires-python: {_requires}")
    # Both commands are safe to repeat: uv reuses an installed Python and an
    # environment that already matches the lockfile.
    subprocess.run(
        ["uv", "python", "install", _python_version],
        cwd=REPO,
        env=ENV,
        check=True,
    )
    # --extra gpu pulls mujoco-warp (CUDA); --no-dev skips pytest/ruff/marimo.
    subprocess.run(
        ["uv", "sync", "--frozen", "--extra", "gpu", "--no-dev"],
        cwd=REPO,
        env=ENV,
        check=True,
    )
    print("\nsetup done")
    return


@app.cell
def _(ENV, REPO, subprocess):
    # Sanity check: imports resolve and the GPU is visible. If `cuda` is False,
    # make sure that you are using the right GPU runtime. If you have questions
    # on this, please post on ED.
    _check = (
        "import torch, mujoco, mujoco_warp; "
        "print('torch', torch.__version__, '| mujoco', mujoco.__version__, "
        "'| cuda', torch.cuda.is_available(), "
        "'|', torch.cuda.get_device_name(0) "
        "if torch.cuda.is_available() else 'NO GPU')"
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "--extra",
            "gpu",
            "--no-dev",
            "python",
            "-c",
            _check,
        ],
        cwd=REPO,
        env=ENV,
        check=True,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2 Train

    Here, as this is running on GPU, we use `MuJoCo-Warp`, which makes use of the parallel
    nature of the GPU that the server comes with, in this case an RTX Blackwell 6000, with over 96 GB of VRAM!

    Below, we specify the task that we actually want to train on. Notice we have to specify
    the task *and* the device to train on.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Optional: W&B logging.** Paste your API key below, run the login cell,
    then set `USE_WANDB`, `WANDB_ENTITY` and `WANDB_PROJECT` in the cell after it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    wandb_key = mo.ui.text(
        kind="password", label="W&B API Key (wandb.ai/authorize)", full_width=True
    )
    wandb_key
    return (wandb_key,)


@app.cell
def _(mo, wandb_key, subprocess, REPO, ENV):
    mo.stop(not wandb_key.value, mo.md("Paste your W&B key above, then run this cell."))
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "--extra",
            "gpu",
            "--no-dev",
            "wandb",
            "login",
            "--relogin",
            wandb_key.value,
        ],
        cwd=REPO,
        env=ENV,
        check=True,
    )
    print("wandb login saved to ~/.netrc")


@app.cell
def _():
    # --- edit, run this cell, then **run the next one** --------------------------
    TASK = "go2trot_stride"
    DEVICE = "cuda:0"  # specifies which GPU to use - do not edit this line unless you know what this means!
    NUM_ENVS = 512
    MAX_ITERATIONS = 2000
    TRAIN_SEED = None  # Leave unset for randomized training.
    EXPERIMENT_NAME = ""  # blank -> task name; also used in the W&B run name
    RESUME = False  # resume the newest run for this experiment (if you stopped a training run)
    USE_WANDB = True
    UPLOAD_MODEL_TO_WANDB = (
        True  # upload final checkpoint to the same W&B run, when enabled
    )

    # WANDB Flags needed for sign-in
    WANDB_ENTITY = ""  # enter your W&B username if you enable the flag
    WANDB_PROJECT = ""  # enter your W&B project name that you want to save to
    return (
        DEVICE,
        EXPERIMENT_NAME,
        MAX_ITERATIONS,
        NUM_ENVS,
        RESUME,
        TASK,
        TRAIN_SEED,
        UPLOAD_MODEL_TO_WANDB,
        USE_WANDB,
        WANDB_ENTITY,
        WANDB_PROJECT,
    )


@app.cell
def _(
    DEVICE,
    ENV,
    EXPERIMENT_NAME,
    MAX_ITERATIONS,
    NUM_ENVS,
    REPO,
    RESUME,
    TASK,
    TRAIN_SEED,
    UPLOAD_MODEL_TO_WANDB,
    USE_WANDB,
    WANDB_ENTITY,
    WANDB_PROJECT,
    subprocess,
):
    # --- run this cell to train the policy! notice the outputs, what do you think they mean? --------------------------
    _cmd = ["uv", "run", "--no-sync", "--extra", "gpu", "--no-dev"]
    _cmd += ["scripts/train.py"]
    _cmd += ["--task", TASK, "--device", DEVICE, "--headless"]
    _cmd += ["--num_envs", str(int(NUM_ENVS))]
    _cmd += ["--max_iterations", str(int(MAX_ITERATIONS))]
    _run_label = EXPERIMENT_NAME.strip() or TASK
    if TRAIN_SEED is not None:
        _cmd += ["--seed", str(int(TRAIN_SEED))]
    _cmd += ["--run_name", _run_label]
    if EXPERIMENT_NAME.strip():
        _cmd += ["--experiment_name", EXPERIMENT_NAME.strip()]
    if RESUME:
        _cmd += ["--resume"]
    if USE_WANDB:
        # The repo only checks entity/project against None, so "" would slip
        # through as "enabled" -- catch it here with a readable message.
        if not (WANDB_ENTITY.strip() and WANDB_PROJECT.strip()):
            raise ValueError(
                "USE_WANDB is True: set WANDB_ENTITY and WANDB_PROJECT in the cell above"
            )
        _cmd += ["--wandb_entity", WANDB_ENTITY, "--wandb_project", WANDB_PROJECT]
        if UPLOAD_MODEL_TO_WANDB:
            _cmd += ["--wandb_log_final_model"]
    else:
        _cmd += ["--disable_wandb"]

    print(" ".join(_cmd), "\n", flush=True)
    # Streamed line by line rather than captured, so the log appears while
    # training runs instead of all at once at the end.
    _proc = subprocess.Popen(
        _cmd,
        cwd=REPO,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for _line in _proc.stdout:
        print(_line, end="")
    if _proc.wait() != 0:
        raise RuntimeError(f"training exited with code {_proc.returncode}")
    print("\ntraining finished")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3 Training results

    The first two cells graph iteration averages from `vitals.jsonl`.
    The episode cell reads `episodes.jsonl` when available.
    """)
    return


@app.cell
def _(EXPERIMENT_NAME, REPO, TASK):
    import json as _json

    _experiment = EXPERIMENT_NAME.strip() or TASK
    _logs = list((REPO / "logs" / _experiment).glob("*/vitals.jsonl"))
    if not _logs:
        raise FileNotFoundError(f"No training log under logs/{_experiment}")
    latest_log = max(_logs, key=lambda path: path.stat().st_mtime)
    with latest_log.open() as _file:
        training_rows = [_json.loads(line) for line in _file if line.strip()]
    print(f"Training results: {latest_log.parent}")
    return latest_log, training_rows


@app.cell
def _(mo):
    import html as _html

    def training_chart(title, series, y_label):
        """Draw named (iteration, value) series as an SVG."""
        _points = [point for _, _, values in series for point in values]
        if not _points:
            raise ValueError(f"No values to graph for {title}")
        _xmin = min(point[0] for point in _points)
        _xmax = max(point[0] for point in _points)
        _ymin = min(point[1] for point in _points)
        _ymax = max(point[1] for point in _points)
        _pad = max((_ymax - _ymin) * 0.05, 1e-6)
        _ymin -= _pad
        _ymax += _pad

        def _xy(point):
            x, y = point
            return f"{65 + 720 * (x - _xmin) / max(_xmax - _xmin, 1):.1f},{270 - 230 * (y - _ymin) / (_ymax - _ymin):.1f}"

        _lines = "".join(
            f'<polyline points="{" ".join(map(_xy, values))}" fill="none" '
            f'stroke="{color}" stroke-width="2"/>'
            for _, color, values in series
            if values
        )
        _legend = " ".join(
            f'<span style="color:{color};margin-right:15px">● {_html.escape(name)}</span>'
            for name, color, _ in series
        )
        return mo.Html(
            f"<div><strong>{_html.escape(title)}</strong>"
            f'<svg viewBox="0 0 820 320" style="width:100%;max-width:900px" role="img" '
            f'aria-label="{_html.escape(title)}">'
            f'<line x1="65" y1="40" x2="65" y2="270" stroke="currentColor"/>'
            f'<line x1="65" y1="270" x2="785" y2="270" stroke="currentColor"/>'
            f"{_lines}"
            f'<text x="65" y="290" font-size="12">{_xmin}</text>'
            f'<text x="785" y="290" text-anchor="end" font-size="12">{_xmax}</text>'
            f'<text x="57" y="44" text-anchor="end" font-size="12">{_ymax:.3g}</text>'
            f'<text x="57" y="270" text-anchor="end" font-size="12">{_ymin:.3g}</text>'
            f'<text x="410" y="315" text-anchor="middle" font-size="12">Iteration · {_html.escape(y_label)}</text>'
            f"</svg><div>{_legend}</div></div>"
        )

    return (training_chart,)


@app.cell
def _(latest_log, training_chart, training_rows):
    import math as _math

    _reward = [
        (int(row["iteration"]), float(row["rewards/total_rewards"]))
        for row in training_rows
        if "rewards/total_rewards" in row
        and _math.isfinite(float(row["rewards/total_rewards"]))
    ]
    training_chart(
        f"Average completed-episode reward · {latest_log.parent.name}",
        [("Total reward", "#2563eb", _reward)],
        "reward per second",
    )
    return


@app.cell
def _(latest_log, training_chart, training_rows):
    import math as _math

    def _metric(key):
        return [
            (int(row["iteration"]), float(row[key]))
            for row in training_rows
            if key in row and _math.isfinite(float(row[key]))
        ]

    _series = [
        (label, color, points)
        for label, color, key in (
            ("Linear velocity", "#2563eb", "tracking_lin_vel"),
            ("Angular velocity", "#d97706", "tracking_ang_vel"),
            ("Trot support", "#059669", "trot_support"),
            ("Step length", "#7c3aed", "step_length"),
        )
        if (points := _metric(f"rewards/{key}"))
    ]
    if _series:
        training_chart(
            f"Velocity and trot rewards · {latest_log.parent.name}",
            _series,
            "reward per second",
        )
    else:
        print(f"No velocity or trot rewards in {latest_log}")
    return


@app.cell
def _(latest_log):
    import json as _json

    # None prints every episode. Keep the notebook responsive for large runs.
    EPISODES_TO_PRINT = 50
    _path = latest_log.with_name("episodes.jsonl")
    if not _path.exists():
        print(
            f"No per-episode log at {_path}; train with the updated logger to create it."
        )
    else:
        from collections import deque as _deque

        with _path.open() as _file:
            _lines = (
                list(_file)
                if EPISODES_TO_PRINT is None
                else list(_deque(_file, maxlen=EPISODES_TO_PRINT))
            )
        print(f"Individual episode reward totals: {_path}")
        print("Set EPISODES_TO_PRINT = None to print every episode.")
        for _line in _lines:
            _episode = _json.loads(_line)
            print(
                f"iteration={_episode['iteration']} env={_episode['env_id']} "
                f"duration={_episode['duration_s']:.2f}s"
            )
            for _name, _value in _episode["rewards"].items():
                print(f"  {_name}: {_value:.4f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4 Download checkpoints

    Runs live at `logs/<experiment_name>/<Mon##_HH-MM-SS>_<run>/model_<iter>.pt`.
    The zip carries each run's saved configs next to its checkpoints, so
    `--resume` and playback work from the extracted copy.

    Nothing here depends on section 2, so you can zip a run while training
    continues -- or in a runtime where the checkpoints are already on disk.
    Re-run the listing cell to pick up checkpoints written since you last ran it.
    """)
    return


@app.cell
def _(Path, re):
    def iteration(p: Path) -> int:
        return int(re.search(r"model_(\d+)\.pt", p.name).group(1))

    def find_runs(logs: Path) -> list[Path]:
        """Run dirs holding checkpoints, newest-touched first."""
        return sorted(
            {p.parent for p in logs.glob("*/*/model_*.pt")},
            key=lambda d: max(p.stat().st_mtime for p in d.glob("model_*.pt")),
            reverse=True,
        )

    return find_runs, iteration


@app.cell
def _(REPO, find_runs, iteration):
    runs = find_runs(REPO / "logs")
    if not runs:
        print(f"no checkpoints under {REPO / 'logs'} yet -- train first")
    for _run in runs:
        _ckpts = sorted(_run.glob("model_*.pt"), key=iteration)
        print(
            f"{_run.parent.name}/{_run.name}: {len(_ckpts)} ckpt, "
            f"iters {iteration(_ckpts[0])}..{iteration(_ckpts[-1])}"
        )
    return (runs,)


@app.cell
def _():
    # --- edit, run this cell, then run the next one --------------------------
    # None -> the newest run only. Otherwise a list of the `experiment/run`
    # names printed above, e.g. ["go2trot/Sep10_12-00-00_go2trot"].
    RUNS_TO_ZIP = None
    return (RUNS_TO_ZIP,)


@app.cell
def _(Path, RUNS_TO_ZIP, WORK, iteration, mo, runs, zipfile):
    if not runs:
        raise RuntimeError("no checkpoints to zip -- run section 2 first")
    if RUNS_TO_ZIP is None:
        _picked = runs[:1]
    else:
        _wanted = set(RUNS_TO_ZIP)
        _picked = [r for r in runs if f"{r.parent.name}/{r.name}" in _wanted]
        _missing = _wanted - {f"{r.parent.name}/{r.name}" for r in _picked}
        if _missing:
            raise RuntimeError(f"no such run(s): {sorted(_missing)}")

    _name = (
        f"{_picked[0].name}.zip" if len(_picked) == 1 else "bigredgym_checkpoints.zip"
    )
    _zip = WORK / "exports" / _name
    _zip.parent.mkdir(parents=True, exist_ok=True)

    # Checkpoints are already-compressed tensors; ZIP_STORED keeps this fast.
    with zipfile.ZipFile(_zip, "w", compression=zipfile.ZIP_STORED) as _zf:
        for _run in _picked:
            for _f in sorted(_run.rglob("*")):
                if _f.is_file():
                    _arc = Path(_run.parent.name) / _run.name / _f.relative_to(_run)
                    _zf.write(_f, _arc)
            _ckpts = sorted(_run.glob("model_*.pt"), key=iteration)
            print(
                f"added {_run.parent.name}/{_run.name}: {len(_ckpts)} ckpt, "
                f"iters {iteration(_ckpts[0])}..{iteration(_ckpts[-1])}"
            )
    print(f"\n{_zip.name} -- {_zip.stat().st_size / 1e6:.1f} MB")

    # Lazy read: the archive is only slurped into memory when you click.
    mo.download(
        data=lambda p=_zip: p.read_bytes(), filename=_zip.name, label="Download"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Now you've trained a policy, and downloaded its log! Now try and running `play.py` locally on your machine - how does it look?
    What can you improve?
    """)
    return


if __name__ == "__main__":
    app.run()
