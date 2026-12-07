"""Collect MuJoCo foot wrenches and oscillator stance impulse during playback."""

import math

import mujoco
import numpy as np


CONTACT_THRESHOLD_BW = 0.05


def gait_contact_figure(
    edges, target_contact, actual_contact, foot_labels, *, title,
    target_label="Desired contact",
):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    def intervals(mask):
        transitions = np.diff(np.r_[False, mask, False].astype(int))
        starts = edges[np.flatnonzero(transitions == 1)]
        ends = edges[np.flatnonzero(transitions == -1)]
        return list(zip(starts, ends - starts))

    fig, ax = plt.subplots(figsize=(13, 4.5), constrained_layout=True)
    agreement = (target_contact == actual_contact).mean(axis=0) * 100
    for leg in range(len(foot_labels)):
        ax.broken_barh(
            intervals(target_contact[:, leg]), (leg - 0.30, 0.60),
            facecolors="#a6cbe2",
        )
        ax.broken_barh(
            intervals(actual_contact[:, leg]), (leg - 0.11, 0.22),
            facecolors="#ff7f0e",
        )
    ax.set_yticks(
        range(len(foot_labels)),
        [f"{name} ({match:.0f}% match)" for name, match in zip(foot_labels, agreement)],
    )
    ax.set_xlim(0, edges[-1])
    ax.set_ylim(len(foot_labels) - 0.5, -0.5)
    ax.grid(axis="x", alpha=0.25)
    ax.set(
        title=title,
        xlabel=f"Time (s) · actual contact threshold = {CONTACT_THRESHOLD_BW:.2f} BW",
    )
    ax.legend(
        handles=[
            Patch(facecolor="#a6cbe2", label=target_label),
            Patch(facecolor="#ff7f0e", label="Actual contact"),
        ],
        loc="upper right",
        ncol=2,
    )
    return fig


class ContactPlots:
    def __init__(self, env, output_dir):
        self.env = env
        self.output_dir = output_dir
        self.model = env._backend._model_for_env(0)
        self.data = env._backend._datas[0]
        self.base_id = self.model.body("base").id
        feet = env.robot_layout.body_groups["feet"]
        self.foot_labels = [name.split("_", 1)[0] for name in feet]
        self.foot_indices = {
            self.model.body(name).id: index for index, name in enumerate(feet)
        }
        self.body_weight = 9.81 * self.model.body_mass.sum()
        self.dt = env.dt / env.cfg.control.decimation
        self.forces = []
        self.moments = []
        self.stance = []
        self.scored = []
        self.impulse = []
        self.commands = []

    def __enter__(self):
        self.env.stance_observer = self.record
        return self

    def __exit__(self, *_exc):
        self.env.stance_observer = None
        if self.forces:
            self.save()

    def _foot_ground_forces(self):
        force = np.zeros((len(self.foot_indices), 3))
        contact_wrench = np.empty(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            body1, body2 = self.model.geom_bodyid[contact.geom]
            if body1 == 0 and body2 in self.foot_indices:
                foot, sign = body2, 1
            elif body2 == 0 and body1 in self.foot_indices:
                foot, sign = body1, -1
            else:
                continue

            mujoco.mj_contactForce(self.model, self.data, index, contact_wrench)
            frame = contact.frame.reshape(3, 3)
            force[self.foot_indices[foot]] += sign * (frame.T @ contact_wrench[:3])
        return force

    def record(self, in_stance, scored):
        base_rotation = self.data.xmat[self.base_id].reshape(3, 3)
        yaw = math.atan2(base_rotation[1, 0], base_rotation[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        world_to_heading = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

        self.forces.append(self._foot_ground_forces() @ world_to_heading.T)
        # MuJoCo reports each foot's external wrench about the robot subtree CoM.
        # The torque occupies the first three components, in world axes.
        foot_torques = self.data.cfrc_ext[list(self.foot_indices), :3]
        self.moments.append(world_to_heading @ foot_torques.sum(axis=0))
        self.stance.append(in_stance[0].numpy().copy())
        self.scored.append(scored[0].numpy().copy())
        self.impulse.append(self.env.measured_impulse[0].numpy().copy())
        self.commands.append(self.env.impulse_command[0].numpy().copy())

    def save(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.output_dir.mkdir(parents=True, exist_ok=True)
        edges = self.dt * np.arange(len(self.forces) + 1)
        time = edges[1:]
        forces = np.stack(self.forces)
        moments = np.stack(self.moments)
        stance = np.stack(self.stance)
        scored = np.stack(self.scored)
        impulse = np.stack(self.impulse)
        commands = np.stack(self.commands)

        fig, axes = plt.subplots(
            len(self.foot_labels), 2, sharex=True, sharey="col",
            figsize=(11, 8), layout="constrained",
        )
        fig.suptitle("Foot–ground force and fore–aft impulse per scheduled stance")
        for leg, label in enumerate(self.foot_labels):
            force_ax, impulse_ax = axes[leg]
            for component, name in enumerate(("Forward", "Lateral", "Vertical")):
                force_ax.plot(time, forces[:, leg, component], lw=0.9, label=name)
            force_ax.set_ylabel(f"{label} (N)")
            impulse_ax.plot(
                time, np.where(stance[:, leg], impulse[:, leg], np.nan),
                lw=1, label="Accumulated",
            )
            impulse_ax.plot(
                time, np.where(stance[:, leg], commands[:, leg], np.nan),
                "--", lw=1, label="Command",
            )
            complete = scored[:, leg]
            impulse_ax.scatter(
                time[complete], impulse[complete, leg], s=11, c="#184e77",
                zorder=3, label="Stance total",
            )
            impulse_ax.set_ylabel("BW·s")
            for ax in (force_ax, impulse_ax):
                ax.axhline(0, color="0.6", lw=0.6, zorder=0)
                ax.grid(alpha=0.2)

        axes[0, 0].set_title("Ground-reaction force")
        axes[0, 1].set_title("Impulse used by the training reward")
        for ax in axes[0]:
            ax.legend(loc="upper right", fontsize="small", ncol=3)
        for ax in axes[-1]:
            ax.set_xlabel("Time (s)")
        self._save_figure(plt, fig, "foot_forces_and_impulses.png")

        fig, axes = plt.subplots(
            3, 1, sharex=True, figsize=(10, 5), layout="constrained",
        )
        fig.suptitle(
            "MuJoCo external torque from the feet about the robot center of mass"
        )
        for component, (ax, label) in enumerate(zip(axes, ("Roll", "Pitch", "Yaw"))):
            ax.plot(time, moments[:, component], lw=0.9)
            ax.axhline(0, color="0.6", lw=0.6, zorder=0)
            ax.grid(alpha=0.2)
            ax.set_ylabel(f"{label} (N·m)")
        axes[-1].set_xlabel("Time (s)")
        self._save_figure(plt, fig, "body_contact_torque.png")

        actual_contact = forces[:, :, 2] > CONTACT_THRESHOLD_BW * self.body_weight
        fig = gait_contact_figure(
            edges,
            stance,
            actual_contact,
            self.foot_labels,
            title="Gait: scheduled stance versus actual foot contact",
            target_label="Scheduled stance",
        )
        self._save_figure(plt, fig, "gait_contact.png")

    def _save_figure(self, plt, figure, name):
        path = self.output_dir / name
        figure.savefig(path, dpi=180)
        plt.close(figure)
        print(f"Saved contact plot: {path.resolve()}")
