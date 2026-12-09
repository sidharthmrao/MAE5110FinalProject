# Oscillator deployment

Use the standard exporter and remote deploy helper. The exporter records the
task's training gains and 50 Hz control rate, and saves the estimator alongside
the 12 joint actions in the same bundle.

From the repo root on your computer:

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2osc_swing \
  --backend mujoco --device cuda:0 --num_envs 64 --headless \
  --disable_wandb --run_name variable_stance

uv run --frozen python scripts/export_go2_policy.py \
  --task go2osc_swing --name variable_stance --run_name <training_run>

uv run --frozen python scripts/deploy_go2_remote.py \
  --bundle logs/policies/variable_stance --host unitree@192.168.123.18
```

Use a freshly trained checkpoint from this branch; the swing-height input has
been removed. Training samples a shared 16–26 cm swing distance. Nominal
cadence is 0.4 divided by distance in meters, with no speed tracking reward.
Deployment starts with a 20 cm distance command (2 Hz).
GRF is used to score liftoff near 180°, touchdown near 360°, and contact
during the 0–180° stance half. Time with all four feet unloaded is
penalized. GRF does not change oscillator rate.
Train a new checkpoint with these rewards before deployment.

The bundle carries the task, so the deploy helper does not need `--task`.
Stop any old deploy session before relaunching. For the signed waveform policy,
select `go2osc` at export; its hardware approval and joint limit checks still
apply.
