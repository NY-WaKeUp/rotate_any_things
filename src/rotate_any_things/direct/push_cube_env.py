"""ManiSkill-style PushCube task implemented cleanly on DirectEnv + MuJoCo Warp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import torch

from mjlab.asset_zoo.robots.i2rt_yam.yam_constants import (
    get_yam_robot_cfg,
)
from mjlab.entity import Entity, EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from rotate_any_things.direct.base_env import DirectEnv, DirectEnvCfg


def _get_cube_spec(
    cube_size: float = 0.02,
    mass: float = 0.05,
    rgba: tuple[float, float, float, float] = (0.85, 0.25, 0.20, 1.0),
) -> mujoco.MjSpec:
    spec: mujoco.MjSpec = mujoco.MjSpec()
    body: Any = spec.worldbody.add_body(name="cube")
    body.add_freejoint(name="cube_joint")
    body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(cube_size, cube_size, cube_size),
        mass=mass,
        rgba=rgba,
    )
    return spec


@dataclass(kw_only=True)
class PushCubeDirectEnvCfg(DirectEnvCfg):
    """Configuration for :class:`PushCubeDirectEnv`."""

    goal_radius: float = 0.05
    cube_half_size: float = 0.02


def make_push_cube_direct_cfg(
    *,
    num_envs: int = 4096,
    seed: int | None = None,
) -> PushCubeDirectEnvCfg:
    """Build a minimal ManiSkill-style PushCube config using mjlab's i2rt_yam arm."""
    cube_cfg: EntityCfg = EntityCfg(spec_fn=_get_cube_spec)
    scene_cfg: SceneCfg = SceneCfg(
        num_envs=num_envs,
        env_spacing=1.5,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={
            "robot": get_yam_robot_cfg(),
            "cube": cube_cfg,
        },
    )
    return PushCubeDirectEnvCfg(
        scene=scene_cfg,
        sim=SimulationCfg(
            nconmax=55,
            njmax=600,
            mujoco=MujocoCfg(
                timestep=0.005,
                integrator="implicitfast",
                impratio=10,
                cone="elliptic",
                solver="newton",
                iterations=10,
                ls_iterations=20,
            ),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(0.30, 0.0, 0.15),
            distance=0.8,
            elevation=-35.0,
            azimuth=135.0,
        ),
        decimation=4,
        episode_length_s=3.0,
        seed=seed,
    )


class PushCubeDirectEnv(DirectEnv):
    """Push a 4 cm cube to a randomized 2D table goal using the i2rt_yam arm."""

    cfg: PushCubeDirectEnvCfg

    def _setup_task(self) -> None:
        self._robot: Entity = self.scene["robot"]
        self._cube: Entity = self.scene["cube"]

        site_ids: list[int]
        site_ids, _ = self._robot.find_sites(("tcp_site",))
        self._tcp_site_id: int = int(site_ids[0])

        ctrl_ids: list[int]
        ctrl_names: list[str]
        ctrl_ids, ctrl_names = self._robot.find_joints_by_actuator_names((".*",))
        self._ctrl_joint_ids: torch.Tensor = torch.tensor(
            ctrl_ids, device=self.device, dtype=torch.long
        )
        # Map [-1, 1] actions across the reachable tabletop workspace (rad / m).
        scale_map: dict[str, float] = {
            "joint1": 1.0,
            "joint2": 1.4,
            "joint3": 1.2,
            "joint4": 1.2,
            "joint5": 1.0,
            "joint6": 1.0,
            "left_finger": 0.02,
        }
        scales: list[float] = [scale_map[name] for name in ctrl_names]
        self._action_scale: torch.Tensor = torch.tensor(
            scales, device=self.device, dtype=torch.float32
        )
        self._default_ctrl_pos: torch.Tensor = (
            self._robot.data.default_joint_pos[:, self._ctrl_joint_ids].clone()
        )
        self._goal_pos: torch.Tensor = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=torch.float32
        )

    def _observation_shapes(self) -> dict[str, tuple[int, ...]]:
        return {"actor": (31,), "critic": (37,)}

    def _action_dim(self) -> int:
        return int(self._ctrl_joint_ids.numel())

    def _initialize_episode(self, env_ids: torch.Tensor) -> None:
        n: int = int(len(env_ids))
        dev: str = self.device
        origins: torch.Tensor = self.scene.env_origins[env_ids]

        # Position fixed-base mocap robot at each environment's grid origin.
        root_state: torch.Tensor = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += origins
        self._robot.write_mocap_pose_to_sim(root_state[:, :7], env_ids=env_ids)

        # Reset robot near home pose with small joint perturbation.
        qpos: torch.Tensor = self._robot.data.default_joint_pos[env_ids].clone()
        noise: torch.Tensor = (
            torch.rand((n, self._action_dim()), device=dev) * 2.0 - 1.0
        ) * 0.02
        qpos[:, self._ctrl_joint_ids] += noise
        qvel: torch.Tensor = torch.zeros_like(qpos)
        self._robot.write_joint_state_to_sim(qpos, qvel, env_ids=env_ids)

        # Spawn cube in front of robot in env-local coordinates, then shift by env_origins.
        cube_x: torch.Tensor = 0.24 + torch.rand(n, device=dev) * 0.12
        cube_y: torch.Tensor = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.14
        cube_z: torch.Tensor = torch.full(
            (n,), self.cfg.cube_half_size + 0.005, device=dev
        )
        yaw: torch.Tensor = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
        half_yaw: torch.Tensor = 0.5 * yaw
        cube_pose: torch.Tensor = torch.zeros((n, 7), device=dev, dtype=torch.float32)
        cube_pose[:, 0] = origins[:, 0] + cube_x
        cube_pose[:, 1] = origins[:, 1] + cube_y
        cube_pose[:, 2] = origins[:, 2] + cube_z
        cube_pose[:, 3] = torch.cos(half_yaw)
        cube_pose[:, 6] = torch.sin(half_yaw)
        cube_vel: torch.Tensor = torch.zeros((n, 6), device=dev, dtype=torch.float32)
        self._cube.write_root_link_pose_to_sim(cube_pose, env_ids=env_ids)
        self._cube.write_root_link_velocity_to_sim(cube_vel, env_ids=env_ids)

        # Sample a 2D push goal 8-16 cm forward from the spawned cube.
        goal_x: torch.Tensor = torch.clamp(
            cube_x + 0.08 + torch.rand(n, device=dev) * 0.08, 0.25, 0.48
        )
        goal_y: torch.Tensor = torch.clamp(
            cube_y + (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.12, -0.20, 0.20
        )
        self._goal_pos[env_ids, 0] = goal_x
        self._goal_pos[env_ids, 1] = goal_y
        self._goal_pos[env_ids, 2] = self.cfg.cube_half_size

    def _apply_action(self, actions: torch.Tensor) -> None:
        clipped: torch.Tensor = torch.clamp(actions, -1.0, 1.0)
        targets: torch.Tensor = self._default_ctrl_pos + clipped * self._action_scale
        self._robot.set_joint_position_target(targets, joint_ids=self._ctrl_joint_ids)

    def evaluate(self) -> dict[str, Any]:
        origins: torch.Tensor = self.scene.env_origins
        tcp_pos: torch.Tensor = (
            self._robot.data.site_pos_w[:, self._tcp_site_id] - origins
        )
        cube_pos: torch.Tensor = self._cube.data.root_link_pos_w - origins
        tcp_to_obj_dist: torch.Tensor = torch.norm(cube_pos - tcp_pos, dim=-1)
        obj_to_goal_dist: torch.Tensor = torch.norm(
            self._goal_pos[:, :2] - cube_pos[:, :2], dim=-1
        )
        success: torch.Tensor = obj_to_goal_dist <= self.cfg.goal_radius
        terminated: torch.Tensor = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        time_out: torch.Tensor = self.episode_length_buf >= self.max_episode_length
        return {
            "terminated": terminated,
            "time_out": time_out,
            "success": success,
            "tcp_to_obj_dist": tcp_to_obj_dist,
            "obj_to_goal_dist": obj_to_goal_dist,
            "tcp_pos": tcp_pos,
            "cube_pos": cube_pos,
        }

    def compute_dense_reward(
        self, actions: torch.Tensor, info: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reaching: torch.Tensor = 1.0 - torch.tanh(5.0 * info["tcp_to_obj_dist"])
        push: torch.Tensor = 1.0 - torch.tanh(5.0 * info["obj_to_goal_dist"])
        success_bonus: torch.Tensor = info["success"].to(torch.float32) * 1.0
        action_penalty: torch.Tensor = -0.002 * (actions * actions).sum(dim=-1)
        reward: torch.Tensor = reaching + 2.0 * push + success_bonus + action_penalty
        return reward, {
            "reaching": reaching,
            "push": push,
            "success_bonus": success_bonus,
            "action_penalty": action_penalty,
        }

    def _get_obs(
        self,
        info: dict[str, Any],
        *,
        update_history: bool = True,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del info, update_history, env_ids
        origins: torch.Tensor = self.scene.env_origins
        tcp_pos: torch.Tensor = (
            self._robot.data.site_pos_w[:, self._tcp_site_id] - origins
        )
        cube_pos: torch.Tensor = self._cube.data.root_link_pos_w - origins
        actor_obs: torch.Tensor = torch.cat(
            [
                self._robot.data.joint_pos,
                self._robot.data.joint_vel,
                tcp_pos,
                cube_pos,
                self._cube.data.root_link_quat_w,
                self._goal_pos[:, :2],
                cube_pos - tcp_pos,
            ],
            dim=-1,
        )
        critic_obs: torch.Tensor = torch.cat(
            [
                actor_obs,
                self._cube.data.root_link_lin_vel_w,
                self._cube.data.root_link_ang_vel_w,
            ],
            dim=-1,
        )
        return {"actor": actor_obs, "critic": critic_obs}


def make_push_cube_env(
    *,
    num_envs: int = 4096,
    device: str = "cuda:1",
    seed: int | None = 42,
) -> PushCubeDirectEnv:
    """Construct a ManiSkill-style :class:`PushCubeDirectEnv`."""
    cfg: PushCubeDirectEnvCfg = make_push_cube_direct_cfg(
        num_envs=num_envs, seed=seed
    )
    return PushCubeDirectEnv(cfg=cfg, device=device)
