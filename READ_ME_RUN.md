# Go2Osc training and deployment configuration

The training task on this branch is `go2osc`. The Phase 1 branches
`dev-straight-phase1-sim2real` and `dev-straight-phase1-safe-sim2real` also
use the task name `go2osc`; the branch and saved training snapshot determine
which policy was trained.

This branch has one deployment adapter:
`go2_deploy/custom_implementation/go2osc_custom.py`. The policy takes a
391-value observation with a shared vertical peak and per-foot phase inputs.
The actor exports 12 joint actions, two estimated planar velocities, and
four estimated vertical foot forces. The action head consumes the six
estimates, and the deployment adapter passes the previous velocity estimate
to the signed phase-rate MPC. MPC advances the oscillator from its selected
rates and adjusts the shared vertical peak. The actor has no velocity
command or velocity-tracking reward. `POLICY.md` describes the reward weights,
randomization, observation order, and estimator architecture.

## Train

Train the `go2osc` task on this branch. The trainer writes its checkpoint and
source snapshot to `logs/go2osc/<run_name>/`. There is no checkpoint in the PR;
the instructors can train their own run from this source.

### Commanded horizontal impulse

Train `go2osc_impulse` from scratch using the same W&B notebook workflow.
The notebook selects this task and leaves the training seed unset. The policy has two new
observations for the signed impulse command and the elapsed fraction of its
window, so use `RESUME = False` when moving from an older Go2Osc checkpoint.

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2osc_impulse \
  --device cuda:0 --num_envs 512 --max_iterations 2000 \
  --run_name signed_impulse --headless --disable_wandb
```

The oscillator sets coordinated trot phases, and the vertical support reward
still distributes load across stance feet. The horizontal reward compares
the requested net fore–aft impulse with the sum of actual foot forces
integrated at physics rate over a 240 ms window. Commands are sampled across
±0.025 BW·s, with explicit zero-command windows. Only the critic sees the
ongoing measured impulse. The policy sees the command and window progress.

In simulation, the speed controller requests
`0.5 × (target_vx − estimated_vx) / 9.81` BW·s at each window boundary and
clips it to the trained range. This is a proportional outer loop for
straight-line motion. The checkpoint needs its new observation layout, and
the existing hardware adapter supports the legacy waveform task.

```bash
uv run --frozen python scripts/evaluate_go2osc_mpc.py \
  --task go2osc_impulse --load_run <run_name> --checkpoint <iteration> \
  --seconds 8 --output-dir logs/go2osc_impulse/eval/<run_name>
```

The evaluator draws three fresh trial seeds by default and records them in
the results. It runs forward, hold, and reverse trials at fixed trot
cadence. It compares a zero-impulse baseline, fixed signed commands
of ±0.02 BW·s, velocity feedback, and true simulated velocity feedback.
The `mpc` mode label selects the velocity-to-impulse outer loop for this task.
Check survival first, then look for positive measured impulse on positive
open-loop commands, negative impulse on negative commands, and small
hold drift. `impulse_response.png` plots each completed window against the
identity line. `summary.json` records per-window pairs, impulse RMSE, and
speed error. Falls truncate completed-window data, so read impulse error
alongside elapsed time.

### Command horizontal and vertical impulse per leg

Train `go2osc_vertical_impulse` from scratch. This task builds on
`go2osc_contact_impulse` and keeps its coordinated trot and signed
horizontal targets. Each leg also gets a positive world-up impulse target.
Both commands are sampled at the middle of swing and scored independently
after the next full scheduled stance. The environment integrates normalized
foot forces at 200 Hz, with the same force caps used for foot-load
measurements. Only the critic sees the accumulated measured impulse.

Near 2 Hz, the nominal vertical target is 0.125 body-weight seconds per
foot per stance. It is based on a quarter of the body-weight impulse over
one cycle. Training draws each foot's target at 80–120% of nominal,
adjusting nominal for its cadence. Commands are limited to 0.08–0.20
body-weight seconds. Horizontal commands still range from −0.0125 to +0.0125
body-weight seconds. Vertical impulse tracking has weight 2. Vertical
support stays active at weight 4, down from 12, because a strong nominal
load-sharing target can compete with unequal vertical impulse targets.
The actor gains four normalized vertical impulse commands and the critic
additionally gains four measured impulse progress values. Use a fresh run.

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2osc_vertical_impulse \
  --device cuda:0 --num_envs 512 --max_iterations 2000 \
  --run_name per_leg_xz_impulse --headless --disable_wandb
```

For CPU use `--device cpu --num_envs 64` and omit `--extra gpu`.
For the W&B notebook set `TASK = "go2osc_vertical_impulse"` and
`RESUME = False`. To test fixed commands in the MuJoCo viewer:

```bash
uv run --frozen python scripts/play.py --task go2osc_vertical_impulse \
  --load_run <run_name> --checkpoint 2000 --num_envs 1 \
  --leg-impulses 0 0 0 0 --leg-vertical-impulses 0.11 0.14 0.14 0.11
```

Both controls take values in FL, FR, RL, RR order. Commands take effect
as each leg enters its next swing midpoint. Add `--headless --steps 400`
for a bounded simulation run.

### Compare GRF rewards

Keep the same rollout budget and starting checkpoint across variants.
The trainer accepts `--go2osc-grf-reward`, and the W&B notebook exposes the
same choice as `GRF_REWARD`.

| Mode | Reward change | Question |
| --- | --- | --- |
| `waveform` | Existing vertical and forward waveforms plus the forward impulse term | What does the current policy learn under the same training budget? |
| `impulse` | Keeps vertical tracking. Replaces the instantaneous forward penalty with a weight-2 penalty on per-foot forward impulse over 250 ms. | Does allowing short braking and propulsion transients improve gait or signed force response? |
| `support` | Distributes approximately one body weight over the stance envelope at nominal amplitude. The support target fades near all-swing, and a Huber loss limits the influence of impact spikes. Both forward penalties are disabled. | Can the policy learn repeatable support and contact timing with a simpler force objective? |

```bash
for mode in waveform impulse support; do
  uv run --frozen python scripts/train.py --task go2osc --device cuda:0 \
    --num_envs 512 --max_iterations 300 --save_interval 50 \
    --experiment_name go2osc_grf --run_name "$mode" \
    --go2osc-grf-reward "$mode" --headless --disable_wandb
done
```

The first 300 iterations use the coordinated-gait curriculum. Evaluate
steady support and forward motion there before drawing conclusions about
independent signed rates. A compatible checkpoint can be used for a faster
matched comparison by appending the same
`--resume --load_run <starting_run> --checkpoint <iteration>` to each command.
The starting run must live under the experiment directory selected above.

### Evaluate GRF and MPC

```bash
uv run --frozen python scripts/evaluate_go2osc_mpc.py \
  --experiment-name go2osc_grf --load_run <run_name> --checkpoint <iteration> \
  --gait free --initial-trot --cases forward hold reverse \
  --modes fixed mpc oracle --seconds 8 \
  --output-dir logs/go2osc_grf/eval/<run_name>
```

Repeat without `--initial-trot` to test independent initial phases. Both
initializations use the same sampled reference phase per seed. The three MPC
modes compare fixed phase rates, estimated planar velocity, and true simulated
planar velocity supplied to the planner. The policy still uses its own
observations and estimates in all three modes.

Compare survival and time to termination first. A rollout that ends during
the one-second warmup provides startup evidence only. Then compare contact
F1, vertical speed RMS, total vertical force error, mean speed and speed
RMSE. The force report measures the original planner waveform for every
variant, including `support`. Forward impulse totals are control-rate
estimates over each recorded rollout. Compare them over equal durations and
read the braking and propulsion totals alongside net force.

With all four phase rates positive and cycling, the forward waveform
requests about 0.064 body weights of mean net thrust. That corresponds to
about 0.62 m/s² of acceleration for straight motion if tracked in isolation.
Windowed impulse tracking can relax timing, but it retains this mean bias.
The next planner experiment for steady speed is to request a net impulse
from the velocity error, then allocate it across stance feet within
friction limits. The current free-gait lateral cost is constant across
candidates, so use lateral trials to document drift with the current planner.

If force shaping produces stable support with little command response, the
existing `go2footload` task provides a velocity-conditioned comparison. It
trains the actor with planar velocity and yaw commands while tracking foot
load. Its `go2hipload` counterpart switches the load signal to torso-axis
hip reaction. Use the same motion commands, cadence, seed, and budget for
both. Compare actual foot contact load in both cases because hip reaction
includes limb inertia and can remain nonzero in swing.

### Local CPU pilot

Each reward used 20 iterations from scratch, 64 MuJoCo environments, and
training seed 123. The forward evaluation used three playback seeds, a
coordinated start, free-gait MPC, and a 0.70 m/s target.

| Reward | Finished 6 s | Time simulated | Mean forward speed |
| --- | ---: | ---: | ---: |
| Waveform | 0/3 | 0.54–0.56 s | −0.154 m/s |
| Impulse | 0/3 | 0.62–0.66 s | −0.147 m/s |
| Support | 3/3 | 6.00 s | +0.002 m/s |

The waveform and impulse policies fell during MPC warmup. At the matching
0.5 s cutoff with fixed rates, total vertical RMSE to one body weight was
0.450, 0.471, and 0.547 BW respectively, so the support policy's survival
advantage came with larger startup force error. Over six seconds it averaged
0.161 BW RMSE and also survived all three independent-phase starts.

The support policy survived all hold and reverse trials. Mean forward
velocities were −0.004 m/s for hold and −0.017 m/s for a −0.40 m/s target.
Using true velocity in MPC yielded +0.002 m/s on forward and −0.015 m/s on
reverse. The pilot establishes a stable starting point for further training.
Its policies were evaluated in simulation during the early coordinated
curriculum. Per-trial JSON and plots are under `logs/go2osc_grf_pilot/eval/`.

## Check a newly trained run in simulation

```bash
uv run --frozen python scripts/play_go2osc_mpc.py \
  --load_run <run_name> --checkpoint <iteration> --gait free
```

Use `--no-mpc` with the same seed for comparison. The viewer accepts `I/K`
for forward, `J/L` for lateral and `N/M` for yaw target changes. Visual
playback continues after falls and timeouts until Ctrl-C or viewer close;
`--seconds` applies only to headless playback. On exit, the script saves
trajectory, gait, and requested-versus-measured 3D foot-force plots.

## Export after training

```bash
uv run --frozen python scripts/export_go2_policy.py \
  --name <bundle_name> --run_name <run_name> --checkpoint <iteration>
```

The bundle is written to `logs/policies/<bundle_name>/`. Hardware control
remains gated until the Go2's joint position limits are verified and course
staff approve the configuration. The MPC response gains have not been fitted
to this policy on a robot; validate its velocity tracking and stability first.
