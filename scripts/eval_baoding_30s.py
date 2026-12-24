"""Long-horizon (30 s) deterministic evaluation & drop-cause analyzer for Baoding.

Evaluates one or more PPO or Dex-SuperMimic checkpoints under strict final Baoding gates
over a continuous 30 s rollout with ``auto_reset=False``, capturing
the exact terminal physics state at first drop (zero reset ambiguity), survival
rates, steady-state RPM, action smoothness, and optional physics perturbation
stress tests (mass / friction scaling).

Usage:
    RAT_REST_POSE=half_grip CUDA_VISIBLE_DEVICES=1 .venv/bin/python \\
        scripts/eval_baoding_30s.py --device cuda:0 --num-envs 256 \\
        --seconds 30 --checkpoints path/to/s42.pth path/to/s43.pth path/to/s44.pth
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _parse_args() -> argparse.Namespace:
    ap: argparse.ArgumentParser = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoints", nargs="+", required=True, help="Checkpoints at the same control frequency."
    )
    ap.add_argument(
        "--task",
        type=str,
        default="RotateAnyThings-ShadowHand-Baoding-v0",
        help="Registered task ID to match actor observation layout and task config.",
    )
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--rest-pose", type=str, default="half_grip")
    ap.add_argument(
        "--mass-scale", type=float, default=1.0, help="Multiply ball mass for stress test."
    )
    ap.add_argument(
        "--friction-scale", type=float, default=1.0, help="Multiply geom friction for stress test."
    )
    ap.add_argument(
        "--push-accel-xy",
        type=float,
        default=0.0,
        help="Random transient lateral impulse acceleration (m/s^2, mass-scaled) for stress test.",
    )
    ap.add_argument(
        "--push-accel-z",
        type=float,
        default=0.0,
        help="Random transient vertical impulse acceleration (m/s^2, mass-scaled) for stress test.",
    )
    ap.add_argument(
        "--action-delay-ms",
        type=float,
        default=0.0,
        help="Fixed control action latency in milliseconds (rounded to 5 ms physics substeps).",
    )
    ap.add_argument("--json-out", type=str, default="", help="Optional path to dump JSON report.")
    return ap.parse_args()


ARGS: argparse.Namespace = _parse_args()
os.environ["RAT_REST_POSE"] = ARGS.rest_pose

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
import rotate_any_things  # noqa: F401, E402
import rotate_any_things.tasks.rotate_multi.mdp as rotate_mdp  # noqa: E402
from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import (  # noqa: E402
    quat_apply_wxyz,
)
from rotate_any_things.direct.multi_pair_env import history_frame  # noqa: E402
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (  # noqa: E402
    DEFAULTS as BAODING_BOX,
    evaluate_task_box,
)


class RoaPolicy:
    """Deployed multi-pair ROA actor: latent from the proprio history only (no descriptor)."""

    def __init__(self, raw_ckpt: dict[str, Any], device: str) -> None:
        from rotate_any_things.rl.ppo import RoaActorCritic

        layout: dict[str, Any] = raw_ckpt["roa_layout"]
        self.model: RoaActorCritic = RoaActorCritic(**layout)
        self.model.load_state_dict(raw_ckpt["model"])
        self.model.to(device).eval()
        self.model.deploy = True
        self.hist_len: int = layout["hist_len"]
        self.priv_dim: int = layout["priv_dim"]
        self.history: torch.Tensor | None = None
        self.fresh: torch.Tensor | None = None

    def reset(self, env_ids: torch.Tensor) -> None:
        self.fresh[env_ids] = True

    @torch.no_grad()
    def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        actor_obs: torch.Tensor = obs["actor"].float()
        frame: torch.Tensor = history_frame(actor_obs)
        if self.history is None:
            self.history = frame[:, None].repeat(1, self.hist_len, 1)
            self.fresh = torch.zeros(actor_obs.shape[0], device=actor_obs.device, dtype=torch.bool)
        self.history = torch.cat([self.history[:, 1:], frame[:, None]], dim=1)
        self.history[self.fresh] = frame[self.fresh, None].expand(-1, self.hist_len, -1)
        self.fresh[:] = False
        full_obs: torch.Tensor = torch.cat(
            [actor_obs, self.history.flatten(1), actor_obs.new_zeros(actor_obs.shape[0], self.priv_dim)],
            dim=-1,
        )
        mu: torch.Tensor = self.model._actor_params(full_obs)[0]
        return torch.clamp(mu, -1.0, 1.0)


def load_policy(
    checkpoint_path: Path,
    device: str,
) -> Any:
    """Load the deterministic actor with its training-time normalization."""
    raw_ckpt: dict[str, Any] = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    if "modules" in raw_ckpt:
        from rotate_any_things.rl.supermimic import Actor

        actor: Actor = Actor(187)
        actor.load_state_dict(raw_ckpt["modules"]["actor"])
        actor.to(device).eval()
        return lambda obs: actor(obs["actor"])
    if "roa_layout" in raw_ckpt:
        return RoaPolicy(raw_ckpt, device)
    state_dict: dict[str, torch.Tensor] = raw_ckpt["model"]
    mean: torch.Tensor
    var: torch.Tensor
    weights: list[torch.Tensor]
    biases: list[torch.Tensor]
    mu_weight: torch.Tensor
    mu_bias: torch.Tensor
    if "actor_rms.mean" in state_dict and "actor_mu.weight" in state_dict:
        mean = state_dict["actor_rms.mean"].to(device).float()
        var = state_dict["actor_rms.var"].to(device).float()
        layer_indices: list[int] = sorted(
            int(k.split(".")[1])
            for k in state_dict
            if k.startswith("actor_mlp.") and k.endswith(".weight")
        )
        weights = [
            state_dict[f"actor_mlp.{idx}.weight"].to(device).float() for idx in layer_indices
        ]
        biases = [state_dict[f"actor_mlp.{idx}.bias"].to(device).float() for idx in layer_indices]
        mu_weight = state_dict["actor_mu.weight"].to(device).float()
        mu_bias = state_dict["actor_mu.bias"].to(device).float()
    else:
        mean = state_dict["running_mean_std.running_mean"].to(device).float()
        var = state_dict["running_mean_std.running_var"].to(device).float()
        weights = [
            state_dict[f"a2c_network.actor_mlp.{idx}.weight"].to(device).float()
            for idx in (0, 2, 4, 6)
        ]
        biases = [
            state_dict[f"a2c_network.actor_mlp.{idx}.bias"].to(device).float()
            for idx in (0, 2, 4, 6)
        ]
        mu_weight = state_dict["a2c_network.mu.weight"].to(device).float()
        mu_bias = state_dict["a2c_network.mu.bias"].to(device).float()

    def policy_fn(obs_in: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        actor_obs: torch.Tensor = obs_in["actor"] if isinstance(obs_in, dict) else obs_in
        clipped_obs: torch.Tensor = torch.clamp(actor_obs.float(), -5.0, 5.0)
        normed_obs: torch.Tensor = (clipped_obs - mean) / torch.sqrt(var + 1e-5)
        hidden: torch.Tensor = torch.clamp(normed_obs, -5.0, 5.0)
        for weight_mat, bias_vec in zip(weights, biases):
            hidden = torch.nn.functional.elu(hidden @ weight_mat.T + bias_vec)
        raw_action: torch.Tensor = hidden @ mu_weight.T + mu_bias
        return torch.clamp(raw_action, -1.0, 1.0)

    return policy_fn


def _apply_physics_stress(
    env: ManagerBasedRlEnv,
    mass_scale: float,
    friction_scale: float,
) -> None:
    """Optionally scale object mass or contact friction in the compiled Warp model."""
    fields_to_expand: list[str] = []
    if abs(mass_scale - 1.0) > 1e-6:
        fields_to_expand.extend(["body_mass", "body_inertia"])
    if abs(friction_scale - 1.0) > 1e-6:
        fields_to_expand.append("geom_friction")
    if fields_to_expand:
        env.sim.expand_model_fields(tuple(fields_to_expand))
    if abs(mass_scale - 1.0) > 1e-6:
        for obj_name in ("object_1", "object_2"):
            entity: Any = env.scene[obj_name]
            body_ids: list[int] = list(entity.indexing.body_ids.tolist())
            env.sim.model.body_mass[:, body_ids] *= mass_scale
            env.sim.model.body_inertia[:, body_ids] *= mass_scale
    if abs(friction_scale - 1.0) > 1e-6:
        env.sim.model.geom_friction[:, :, 0] *= friction_scale


def evaluate_checkpoint(
    env: ManagerBasedRlEnv,
    ckpt_path: Path,
    total_steps: int,
    seed: int,
) -> dict[str, Any]:
    """Run one continuous deterministic rollout and aggregate survival & drop metrics."""
    policy: Any = load_policy(ckpt_path, str(env.device))
    torch.manual_seed(seed)
    np.random.seed(seed)
    obs, _ = env.reset()

    b: int = env.num_envs
    dev: torch.device = env.device
    cycle: Any = env.reward_manager.get_term_cfg("swap_cycle").func
    fell_cfg: Any = env.termination_manager.get_term_cfg("objects_fell")
    task_box: Any = (fell_cfg.params or {}).get("box", BAODING_BOX)

    # Optional runtime mass-scaled impulse disturbance (mirrors training ADR push, warmup-safe).
    push_xy: float = float(ARGS.push_accel_xy)
    push_z: float = float(ARGS.push_accel_z)
    push_enabled: bool = push_xy > 0.0 or push_z > 0.0
    push_cooldown: torch.Tensor = torch.empty(b, device=dev).uniform_(1.2, 2.8)
    push_rem: torch.Tensor = torch.zeros(b, device=dev)
    push_active: torch.Tensor = torch.zeros(b, dtype=torch.bool, device=dev)
    obj1_ent: Any = env.scene["object_1"]
    obj2_ent: Any = env.scene["object_2"]
    obj1_bids: list[int] = list(obj1_ent.indexing.body_ids.tolist())
    obj2_bids: list[int] = list(obj2_ent.indexing.body_ids.tolist())
    zero_wrench: torch.Tensor = torch.zeros((b, 1, 3), device=dev)

    def _clear_push(ids: torch.Tensor | None = None) -> None:
        if not push_enabled:
            return
        if ids is None:
            obj1_ent.write_external_wrench_to_sim(zero_wrench, zero_wrench)
            obj2_ent.write_external_wrench_to_sim(zero_wrench, zero_wrench)
            push_active.fill_(False)
            push_rem.zero_()
            push_cooldown.uniform_(1.2, 2.8)
        elif len(ids) > 0:
            z_sub: torch.Tensor = torch.zeros((len(ids), 1, 3), device=dev)
            obj1_ent.write_external_wrench_to_sim(z_sub, z_sub, env_ids=ids)
            obj2_ent.write_external_wrench_to_sim(z_sub, z_sub, env_ids=ids)
            push_active[ids] = False
            push_rem[ids] = 0.0
            push_cooldown[ids] = torch.empty(len(ids), device=dev).uniform_(1.2, 2.8)

    def _tick_push(step_idx: int) -> None:
        if not push_enabled or step_idx <= round(0.4 / env.step_dt):
            return
        dt_s: float = env.step_dt
        push_rem[push_active] -= dt_s
        expired: torch.Tensor = push_active & (push_rem <= 0.0)
        if bool(expired.any()):
            exp_ids: torch.Tensor = expired.nonzero(as_tuple=False).squeeze(-1)
            _clear_push(exp_ids)
        push_cooldown[~push_active] -= dt_s
        trig: torch.Tensor = (~push_active) & (push_cooldown <= 0.0)
        if bool(trig.any()):
            trig_ids: torch.Tensor = trig.nonzero(as_tuple=False).squeeze(-1)
            n_t: int = len(trig_ids)
            choice: torch.Tensor = torch.rand(n_t, device=dev)
            hit1: torch.Tensor = choice < 0.6
            hit2: torch.Tensor = choice >= 0.4
            for ent, bids, mask in ((obj1_ent, obj1_bids, hit1), (obj2_ent, obj2_bids, hit2)):
                if not bool(mask.any()):
                    continue
                sub_ids: torch.Tensor = trig_ids[mask]
                n_s: int = len(sub_ids)
                mass_s: torch.Tensor = env.sim.model.body_mass[sub_ids][:, bids].unsqueeze(-1)
                ax: torch.Tensor = (torch.rand((n_s, 1, 1), device=dev) * 2.0 - 1.0) * push_xy
                ay: torch.Tensor = (torch.rand((n_s, 1, 1), device=dev) * 2.0 - 1.0) * push_xy
                az: torch.Tensor = (torch.rand((n_s, 1, 1), device=dev) * 2.0 - 1.0) * push_z
                force: torch.Tensor = torch.cat([ax, ay, az], dim=-1) * mass_s
                lever: torch.Tensor = (torch.rand((n_s, 1, 3), device=dev) * 2.0 - 1.0) * 0.005
                torque: torch.Tensor = torch.cross(lever, force, dim=-1)
                ent.write_external_wrench_to_sim(force, torque, env_ids=sub_ids)
            push_rem[trig_ids] = torch.empty(n_t, device=dev).uniform_(0.05, 0.15)
            push_active[trig_ids] = True
            push_cooldown[trig_ids] = torch.empty(n_t, device=dev).uniform_(1.5, 3.0)

    _clear_push(None)

    alive: torch.Tensor = torch.ones(b, dtype=torch.bool, device=dev)
    first_drop_step: torch.Tensor = torch.full((b,), -1, dtype=torch.int32, device=dev)
    phases_at_10s: torch.Tensor = torch.zeros(b, dtype=torch.float32, device=dev)
    phases_at_end: torch.Tensor = torch.zeros(b, dtype=torch.float32, device=dev)
    alive_at_10s: torch.Tensor = torch.zeros(b, dtype=torch.bool, device=dev)

    drop_reasons: dict[str, int] = {
        "fall_center": 0,
        "fall_pair_dist": 0,
        "fall_x": 0,
        "fall_spin_low": 0,
        "fall_spin_high": 0,
        "fall_z_diff": 0,
        "nan": 0,
    }
    pre_drop_center_finger: list[float] = []
    pre_drop_palm_drift: list[float] = []
    pre_drop_axis_tilt: list[float] = []
    pre_drop_behind_lf: list[float] = []
    pre_drop_phase_idx: list[int] = []

    prev_action: torch.Tensor | None = None
    act_rate_sum: float = 0.0
    act_rate_cnt: int = 0
    jvel_rms_sum: float = 0.0
    jvel_rms_cnt: int = 0
    palm_drift_sum: float = 0.0
    axis_tilt_sum: float = 0.0
    center_drift_sum: float = 0.0
    behind_lf_max: float = 0.0
    alive_step_cnt: int = 0

    robot: Any = env.scene["robot"]
    palm_id: int = int(robot.find_bodies(".*palm")[0][0])
    conj_sign: torch.Tensor = torch.tensor([1.0, -1.0, -1.0, -1.0], device=dev)

    def _pair_angle() -> torch.Tensor:
        p1: torch.Tensor = env.scene["object_1"].data.root_link_pos_w
        p2: torch.Tensor = env.scene["object_2"].data.root_link_pos_w
        pq: torch.Tensor = robot.data.body_link_quat_w[:, palm_id]
        v_p: torch.Tensor = quat_apply_wxyz(pq * conj_sign, p2 - p1)
        return torch.atan2(v_p[:, 2], v_p[:, 0])

    prev_ang: torch.Tensor = _pair_angle()
    cum_ang: torch.Tensor = torch.zeros(b, dtype=torch.float32, device=dev)
    raw_turns_10s: torch.Tensor = torch.zeros(b, dtype=torch.float32, device=dev)
    step_10s: int = min(round(10 / env.step_dt), total_steps)

    with torch.no_grad():
        for step in range(1, total_steps + 1):
            action: torch.Tensor = policy(obs)
            if prev_action is not None and bool(alive.any()):
                delta_a: torch.Tensor = (action - prev_action)[alive]
                act_rate_sum += float(delta_a.norm(dim=-1).mean().item())
                act_rate_cnt += 1
            prev_action = action.clone()

            obs, _, terminated, truncated, _ = env.step(action)
            _tick_push(step)
            cur_ang: torch.Tensor = _pair_angle()
            da: torch.Tensor = torch.atan2(
                torch.sin(cur_ang - prev_ang), torch.cos(cur_ang - prev_ang)
            )
            cum_ang = torch.where(alive, cum_ang + da, cum_ang)
            prev_ang = cur_ang
            term_bool: torch.Tensor = terminated.bool()
            trunc_bool: torch.Tensor = truncated.bool()
            done_bool: torch.Tensor = term_bool | trunc_bool
            newly_dead: torch.Tensor = alive & term_bool

            # Evaluate exact terminal/alive physics state BEFORE resetting done envs.
            rep: Any = evaluate_task_box(env, ("object_1", "object_2"), task_box)
            palm_d: torch.Tensor = rotate_mdp.palm_axis_drift(env)
            axis_t: torch.Tensor = rotate_mdp.axis_tilt(env)
            behind_lf: torch.Tensor = rotate_mdp.ball_behind_lf(env)

            if bool(newly_dead.any()):
                first_drop_step[newly_dead] = step
                phases_at_end[newly_dead] = cycle.phase_total[newly_dead].float()
                nan_term: torch.Tensor = env.termination_manager.get_term("nan_term").bool()
                drop_reasons["fall_center"] += int(rep.center_fall[newly_dead].sum().item())
                drop_reasons["fall_pair_dist"] += int(rep.pair_dist[newly_dead].sum().item())
                drop_reasons["fall_x"] += int(rep.x[newly_dead].sum().item())
                drop_reasons["fall_spin_low"] += int(rep.spin_low[newly_dead].sum().item())
                drop_reasons["fall_spin_high"] += int(rep.spin_high[newly_dead].sum().item())
                drop_reasons["fall_z_diff"] += int(rep.z_diff[newly_dead].sum().item())
                drop_reasons["nan"] += int(nan_term[newly_dead].sum().item())
                pre_drop_center_finger.extend(rep.center_finger[newly_dead].detach().cpu().tolist())
                pre_drop_palm_drift.extend(palm_d[newly_dead].detach().cpu().tolist())
                pre_drop_axis_tilt.extend(axis_t[newly_dead].detach().cpu().tolist())
                pre_drop_behind_lf.extend(behind_lf[newly_dead].detach().cpu().tolist())
                pre_drop_phase_idx.extend(cycle.phase_idx[newly_dead].detach().cpu().tolist())
                alive[newly_dead] = False

            if bool(alive.any()):
                center_drift_sum += float(rep.center_drift[alive].mean().item())
                palm_drift_sum += float(palm_d[alive].mean().item())
                axis_tilt_sum += float(axis_t[alive].mean().item())
                cur_lf: float = float(behind_lf[alive].max().item())
                behind_lf_max = max(behind_lf_max, cur_lf)
                jvel: torch.Tensor = robot.data.joint_vel[alive]
                jvel_rms_sum += float(torch.sqrt((jvel * jvel).mean(dim=-1)).mean().item())
                jvel_rms_cnt += 1
                alive_step_cnt += 1

            if step == step_10s:
                alive_at_10s = alive.clone()
                phases_at_10s = torch.where(alive, cycle.phase_total.float(), phases_at_end)
                raw_turns_10s = cum_ang.abs() / (2.0 * float(np.pi))
            if step == total_steps:
                phases_at_end = torch.where(alive, cycle.phase_total.float(), phases_at_end)

            if bool(done_bool.any()) and step < total_steps:
                done_ids: torch.Tensor = done_bool.nonzero(as_tuple=False).squeeze(-1)
                _clear_push(done_ids)
                obs, _ = env.reset(env_ids=done_ids)
                if isinstance(policy, RoaPolicy):
                    policy.reset(done_ids)
                prev_ang = _pair_angle()

    surv_steps: torch.Tensor = torch.where(
        first_drop_step > 0, first_drop_step, torch.full_like(first_drop_step, total_steps)
    )
    surv_sec: np.ndarray = surv_steps.cpu().numpy().astype(np.float64) * env.step_dt
    dropped_mask: np.ndarray = (first_drop_step > 0).cpu().numpy()
    n_dropped: int = int(dropped_mask.sum())
    surv_mask: np.ndarray = ~dropped_mask
    phases_end_np: np.ndarray = phases_at_end.cpu().numpy().astype(np.float64)
    phases_10s_np: np.ndarray = phases_at_10s.cpu().numpy().astype(np.float64)
    total_sec: float = float(total_steps) * env.step_dt

    surv_rpm: float = (
        float((phases_end_np[surv_mask].mean() / 2.0) * (60.0 / total_sec))
        if int(surv_mask.sum()) > 0
        else 0.0
    )
    phase0_drop_frac: float | None = (
        float(np.mean([1.0 if p == 0 else 0.0 for p in pre_drop_phase_idx]))
        if pre_drop_phase_idx
        else None
    )
    raw_turns_end_np: np.ndarray = cum_ang.abs().cpu().numpy().astype(np.float64) / (
        2.0 * float(np.pi)
    )
    raw_turns_10s_np: np.ndarray = raw_turns_10s.cpu().numpy().astype(np.float64)
    raw_surv_rpm: float = (
        float(raw_turns_end_np[surv_mask].mean() * (60.0 / total_sec))
        if int(surv_mask.sum()) > 0
        else 0.0
    )
    result: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "control_hz": round(1 / env.step_dt),
        "num_envs": b,
        "horizon_s": total_sec,
        "survival_10s": float(alive_at_10s.float().mean().item()),
        "survival_end": float(alive.float().mean().item()),
        "mean_survival_s": float(surv_sec.mean()),
        "drop_time_median_s": float(np.median(surv_sec[dropped_mask])) if n_dropped > 0 else None,
        "drop_time_p10_s": float(np.percentile(surv_sec[dropped_mask], 10))
        if n_dropped > 0
        else None,
        "phases_10s_mean": float(phases_10s_np.mean()),
        "phases_end_mean": float(phases_end_np.mean()),
        "phases_end_survivors": float(phases_end_np[surv_mask].mean())
        if int(surv_mask.sum()) > 0
        else 0.0,
        "survivor_rpm": surv_rpm,
        "raw_turns_10s_mean": float(raw_turns_10s_np.mean()),
        "raw_turns_end_mean": float(raw_turns_end_np.mean()),
        "raw_survivor_rpm": raw_surv_rpm,
        "n_dropped": n_dropped,
        "drop_reasons": drop_reasons,
        "drop_phase0_frac": phase0_drop_frac,
        "alive_center_drift_mm": (center_drift_sum / max(1, alive_step_cnt)) * 1e3,
        "alive_palm_drift_rad": palm_drift_sum / max(1, alive_step_cnt),
        "alive_axis_tilt": axis_tilt_sum / max(1, alive_step_cnt),
        "alive_behind_lf_max_mm": behind_lf_max * 1e3,
        "action_rate_l2": act_rate_sum / max(1, act_rate_cnt),
        "joint_vel_rms": jvel_rms_sum / max(1, jvel_rms_cnt),
        "drop_center_finger_mm": float(np.mean(pre_drop_center_finger) * 1e3)
        if pre_drop_center_finger
        else None,
        "drop_palm_drift_rad": float(np.mean(pre_drop_palm_drift)) if pre_drop_palm_drift else None,
        "drop_axis_tilt": float(np.mean(pre_drop_axis_tilt)) if pre_drop_axis_tilt else None,
    }
    return result


def main() -> None:
    env_cfg: Any = load_env_cfg(ARGS.task, play=True)
    rates: set[int] = set()
    path: str
    for path in ARGS.checkpoints:
        checkpoint: dict[str, Any] = torch.load(path, map_location="meta", weights_only=False)
        rates.add(checkpoint["config"]["control_hz"] if "modules" in checkpoint else 20)
    if len(rates) != 1:
        raise ValueError("Evaluate 20 Hz and 50 Hz checkpoints in separate runs")
    env_cfg.decimation = round(1 / (rates.pop() * env_cfg.sim.mujoco.timestep))
    env_cfg.scene.num_envs = int(ARGS.num_envs)
    env_cfg.episode_length_s = float(ARGS.seconds)
    env_cfg.auto_reset = False
    # Strict final gates (disable curriculum widening during evaluation).
    if "swap_cycle" in env_cfg.rewards:
        env_cfg.rewards["swap_cycle"].params["use_curriculum"] = False
    delay_substeps: int = max(0, int(round(float(ARGS.action_delay_ms) / 5.0)))
    if delay_substeps > 0 and "joint_pos" in env_cfg.actions:
        if hasattr(env_cfg.actions["joint_pos"], "max_delay_substeps"):
            env_cfg.actions["joint_pos"].max_delay_substeps = delay_substeps

    env: ManagerBasedRlEnv = ManagerBasedRlEnv(cfg=env_cfg, device=ARGS.device)
    _apply_physics_stress(env, ARGS.mass_scale, ARGS.friction_scale)
    if delay_substeps > 0:
        act_term: Any = env.action_manager.get_term("joint_pos")
        if hasattr(act_term, "set_delay_range"):
            act_term.set_delay_range(delay_substeps, delay_substeps, resample=True)

    total_steps: int = int(round(ARGS.seconds / env.step_dt))
    reports: list[dict[str, Any]] = []
    for ckpt_str in ARGS.checkpoints:
        ckpt_path: Path = Path(ckpt_str)
        rep: dict[str, Any] = evaluate_checkpoint(env, ckpt_path, total_steps, ARGS.seed)
        reports.append(rep)
        tag: str = ckpt_path.parents[2].name
        print(
            f"\n=== {tag} ({ckpt_path.name}) | mass×{ARGS.mass_scale:.2f} "
            f"fric×{ARGS.friction_scale:.2f} push=({ARGS.push_accel_xy:.1f},{ARGS.push_accel_z:.1f}) "
            f"delay={ARGS.action_delay_ms:.0f}ms ==="
        )
        print(
            f"  Survival: 10s={rep['survival_10s']:.1%} | {rep['horizon_s']:.0f}s={rep['survival_end']:.1%} "
            f"| mean={rep['mean_survival_s']:.2f}s | drop_med={rep['drop_time_median_s']}"
        )
        print(
            f"  Phases  : 10s={rep['phases_10s_mean']:.2f} | {rep['horizon_s']:.0f}s={rep['phases_end_mean']:.2f} "
            f"(survivors={rep['phases_end_survivors']:.2f}, {rep['survivor_rpm']:.1f} RPM) "
            f"| raw_turns 10s={rep['raw_turns_10s_mean']:.2f} -> {rep['horizon_s']:.0f}s={rep['raw_turns_end_mean']:.2f} "
            f"({rep['raw_survivor_rpm']:.1f} RPM)"
        )
        print(
            f"  Quality : center_drift={rep['alive_center_drift_mm']:.1f}mm "
            f"palm_drift={rep['alive_palm_drift_rad']:.3f}rad axis_tilt={rep['alive_axis_tilt']:.3f} "
            f"act_rate={rep['action_rate_l2']:.3f} jvel_rms={rep['joint_vel_rms']:.2f}"
        )
        print(
            f"  Drops ({rep['n_dropped']}/{rep['num_envs']}, phase0_frac={rep['drop_phase0_frac']}): "
            f"{rep['drop_reasons']}"
        )
        if rep["drop_center_finger_mm"] is not None:
            print(
                f"  At-drop : center_finger={rep['drop_center_finger_mm']:+.1f}mm "
                f"palm_drift={rep['drop_palm_drift_rad']:.3f}rad axis_tilt={rep['drop_axis_tilt']:.3f}"
            )

    if ARGS.json_out:
        out_path: Path = Path(ARGS.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report -> {out_path}")

    env.close()


if __name__ == "__main__":
    main()
