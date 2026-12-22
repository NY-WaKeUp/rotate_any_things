"""ManiSkill / DirectRLEnv-style base environment backed by ``mjlab.sim`` (MuJoCo Warp)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import torch
import warp as wp

from mjlab.scene import Scene, SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from mjlab.utils import random as random_utils
from mjlab.utils.spaces import Box
from mjlab.utils.spaces import Dict as DictSpace
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


@dataclass(kw_only=True)
class DirectEnvCfg:
    """Base configuration for a :class:`DirectEnv`."""

    scene: SceneCfg
    sim: SimulationCfg
    viewer: ViewerConfig
    decimation: int = 10
    episode_length_s: float = 10.0
    seed: int | None = None
    auto_reset: bool = True


class DirectEnv:
    """ManiSkill / DirectRLEnv-style task base class running on MuJoCo Warp.

    Subclasses organize task logic cleanly through lifecycle hooks instead of
    manager registries:
      - ``_setup_task()``: cache entity handles, joint indices, and buffers.
      - ``_initialize_episode(env_ids)``: reset robot/objects and episode state.
      - ``_apply_action(actions)``: process policy actions and set actuator targets.
      - ``evaluate()``: compute task state, ``terminated``, and ``time_out`` flags.
      - ``compute_dense_reward(actions, info)``: compute reward from ``info``.
      - ``_get_obs(info, update_history=..., env_ids=...)``: build observation dict.
    """

    metadata: dict[str, Any] = {
        "render_modes": [None, "rgb_array"],
        "mujoco_version": mujoco.__version__,
        "warp_version": wp.config.version,
    }

    def __init__(
        self,
        cfg: DirectEnvCfg,
        device: str = "cuda:0",
        render_mode: str | None = None,
    ) -> None:
        self.cfg: DirectEnvCfg = cfg
        if self.cfg.seed is not None:
            self.cfg.seed = self.seed(self.cfg.seed)

        self._sim_step_counter: int = 0
        self.common_step_counter: int = 0
        self.extras: dict[str, Any] = {}
        self.obs_buf: dict[str, torch.Tensor] = {}
        self._has_substep_hook: bool = False
        # Set True when a subclass substep kernel writes sim.data.ctrl directly,
        # avoiding 10 redundant scene.write_data_to_sim() scatter calls per step.
        self._substep_writes_sim_directly: bool = False

        self.scene: Scene = Scene(self.cfg.scene, device=device)
        self.sim: Simulation = Simulation(
            num_envs=self.scene.num_envs,
            cfg=self.cfg.sim,
            spec=self.scene.spec,
            variant_info=self.scene.collect_variant_info(),
            device=device,
        )
        self.scene.initialize(
            mj_model=self.sim.mj_model,
            model=self.sim.model,
            data=self.sim.data,
        )
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)

        dr_fields: tuple[str, ...] = self._domain_randomization_fields()
        if dr_fields:
            self.sim.expand_model_fields(dr_fields)

        num_envs: int = self.scene.num_envs
        self.episode_length_buf: torch.Tensor = torch.zeros(
            num_envs, device=device, dtype=torch.long
        )
        self.reset_terminated: torch.Tensor = torch.zeros(
            num_envs, device=device, dtype=torch.bool
        )
        self.reset_time_outs: torch.Tensor = torch.zeros(
            num_envs, device=device, dtype=torch.bool
        )
        self.reset_buf: torch.Tensor = torch.zeros(
            num_envs, device=device, dtype=torch.bool
        )
        self._manual_reset_pending: torch.Tensor = torch.zeros(
            num_envs, device=device, dtype=torch.bool
        )

        self.render_mode: str | None = render_mode
        self._offline_renderer: OffscreenRenderer | None = None
        if self.render_mode == "rgb_array":
            renderer: OffscreenRenderer = OffscreenRenderer(
                model=self.sim.mj_model,
                cfg=self.cfg.viewer,
                scene=self.scene,
                sim_model=self.sim.model,
                expanded_fields=self.sim.expanded_fields,
            )
            renderer.initialize()
            self._offline_renderer = renderer
        self.metadata["render_fps"] = 1.0 / self.step_dt

        self._setup_task()
        self._configure_spaces()

    @property
    def num_envs(self) -> int:
        """Number of parallel environments."""
        return self.scene.num_envs

    @property
    def physics_dt(self) -> float:
        """Physics substep duration in seconds."""
        return float(self.cfg.sim.mujoco.timestep)

    @property
    def step_dt(self) -> float:
        """Control step duration in seconds."""
        return self.physics_dt * float(self.cfg.decimation)

    @property
    def device(self) -> str:
        """Torch/Warp device string."""
        return self.sim.device

    @property
    def max_episode_length_s(self) -> float:
        """Maximum episode length in seconds."""
        return float(self.cfg.episode_length_s)

    @property
    def max_episode_length(self) -> int:
        """Maximum episode length in control steps."""
        return math.ceil(self.max_episode_length_s / self.step_dt)

    @property
    def unwrapped(self) -> "DirectEnv":
        """Base environment for wrapper compatibility."""
        return self

    @staticmethod
    def seed(seed: int = -1) -> int:
        """Seed Python, NumPy, and Torch RNGs."""
        if seed == -1:
            seed = int(np.random.randint(0, 10_000))
        random_utils.seed_rng(seed)
        return seed

    def _domain_randomization_fields(self) -> tuple[str, ...]:
        """Return model field names to expand per-world before task setup."""
        return ()

    def _setup_task(self) -> None:
        """Initialize subclass-specific entity references, buffers, and spaces."""
        raise NotImplementedError

    def _configure_spaces(self) -> None:
        """Populate Gym-compatible single/batched observation and action spaces."""
        from mjlab.utils.spaces import batch_space

        obs_shapes: dict[str, tuple[int, ...]] = self._observation_shapes()
        single_obs: DictSpace = DictSpace()
        for key, shape in obs_shapes.items():
            single_obs.spaces[key] = Box(shape=shape, low=-math.inf, high=math.inf)
        self.single_observation_space: DictSpace = single_obs
        self.single_action_space: Box = Box(
            shape=(self._action_dim(),), low=-math.inf, high=math.inf
        )
        self.observation_space: Any = batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space: Any = batch_space(self.single_action_space, self.num_envs)

    def _observation_shapes(self) -> dict[str, tuple[int, ...]]:
        """Return per-group observation shapes for space registration."""
        raise NotImplementedError

    def _action_dim(self) -> int:
        """Return flat per-env action dimension."""
        raise NotImplementedError

    def _initialize_episode(self, env_ids: torch.Tensor) -> None:
        """Reset entities and task state for ``env_ids``."""
        raise NotImplementedError

    def _apply_action(self, actions: torch.Tensor) -> None:
        """Process policy actions and write joint/actuator targets."""
        raise NotImplementedError

    def _substep_hook(self, substep: int) -> None:
        """Optional hook called before each physics substep when ``_has_substep_hook=True``."""
        del substep

    def _post_step_events(self, info: dict[str, Any]) -> None:
        """Optional step-mode event hook called after reward computation and before auto-reset."""
        del info

    def evaluate(self) -> dict[str, Any]:
        """Compute task-level evaluation flags (``terminated``, ``time_out``, metrics)."""
        raise NotImplementedError

    def compute_dense_reward(
        self, actions: torch.Tensor, info: dict[str, Any]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute per-env reward tensor and per-term breakdown."""
        raise NotImplementedError

    def _get_obs(
        self,
        info: dict[str, Any],
        *,
        update_history: bool = True,
        env_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build observation dictionary."""
        raise NotImplementedError

    def reset(
        self,
        *,
        seed: int | None = None,
        env_ids: torch.Tensor | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Reset specified environments (all if ``env_ids is None``)."""
        del options
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        if seed is not None:
            self.seed(seed)

        self.extras["log"] = {}
        self.episode_length_buf[env_ids] = 0
        self._manual_reset_pending[env_ids] = False
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        self._initialize_episode(env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        # Skip empty sensor pass when no sensors are configured on the scene.
        if self.scene.sensor_context is not None:
            self.sim.sense()

        self.obs_buf = self._get_obs({}, update_history=True, env_ids=env_ids)
        return self.obs_buf, self.extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        """Advance simulation by one control step and return 5-tuple."""
        if not self.cfg.auto_reset and bool(self._manual_reset_pending.any()):
            pending: list[int] = (
                self._manual_reset_pending.nonzero(as_tuple=False).squeeze(-1).cpu().tolist()
            )
            raise RuntimeError(
                f"Environments {pending} must be reset via reset(env_ids=...) "
                "before calling step() again when auto_reset=False."
            )

        self.extras["log"] = {}
        actions_dev: torch.Tensor = actions.to(self.device)
        self._apply_action(actions_dev)

        decimation: int = int(self.cfg.decimation)
        if self._has_substep_hook:
            if self._substep_writes_sim_directly:
                # Substep hook already populated sim.data.ctrl via Warp kernel.
                for substep in range(decimation):
                    self._substep_hook(substep)
                    self.sim.step()
            else:
                for substep in range(decimation):
                    self._substep_hook(substep)
                    self.scene.write_data_to_sim()
                    self.sim.step()
        else:
            self.scene.write_data_to_sim()
            for _ in range(decimation):
                self.sim.step()

        self._sim_step_counter += decimation
        self.episode_length_buf += 1
        self.common_step_counter += 1

        info: dict[str, Any] = self.evaluate()
        self.reset_terminated = info["terminated"]
        self.reset_time_outs = info["time_out"]
        self.reset_buf = self.reset_terminated | self.reset_time_outs

        reward: torch.Tensor
        reward_terms: dict[str, torch.Tensor]
        reward, reward_terms = self.compute_dense_reward(actions_dev, info)
        self.reward_buf: torch.Tensor = reward
        self.extras["reward_terms"] = reward_terms
        self.extras["eval"] = info
        self._post_step_events(info)

        reset_env_ids: torch.Tensor = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if self.cfg.auto_reset and len(reset_env_ids) > 0:
            self.episode_length_buf[reset_env_ids] = 0
            self.sim.reset(reset_env_ids)
            self.scene.reset(reset_env_ids)
            self._initialize_episode(reset_env_ids)
            self.scene.write_data_to_sim()
        elif len(reset_env_ids) > 0:
            self._manual_reset_pending[reset_env_ids] = True

        self.sim.forward()
        # Skip empty sensor pass when no sensors are configured on the scene.
        if self.scene.sensor_context is not None:
            self.sim.sense()
        self.obs_buf = self._get_obs(info, update_history=True)
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )

    def get_observations(self) -> dict[str, torch.Tensor]:
        """Return the latest observation buffer."""
        return self.obs_buf

    def render(self) -> np.ndarray | None:
        """Render the current state if ``render_mode == 'rgb_array'``."""
        if self.render_mode is None or self.render_mode == "human":
            return None
        if self.render_mode == "rgb_array":
            if self._offline_renderer is None:
                raise ValueError("Offline renderer not initialized")
            self._offline_renderer.update(self.sim.data, debug_vis_callback=None)
            return self._offline_renderer.render()
        raise NotImplementedError(f"Unsupported render_mode: {self.render_mode}")

    def close(self) -> None:
        """Release offscreen renderer resources."""
        if self._offline_renderer is not None:
            self._offline_renderer.close()
            self._offline_renderer = None
