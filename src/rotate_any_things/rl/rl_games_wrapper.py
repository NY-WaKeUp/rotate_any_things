"""rl_games IVecEnv wrapper for mjlab ManagerBasedRlEnv."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import gymnasium as gym
import numpy as np
import torch
from rl_games.common import env_configurations, vecenv
from rl_games.common.ivecenv import IVecEnv

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import ViewerConfig

from rotate_any_things.rl.run_layout import merge_meta


# rl_games looks this name up in its own vecenv/env_configurations registries, and the PPO
# config's ``env_name`` has to match it. One constant, imported by both sides: a rename can no
# longer half-apply and fail inside rl_games with a message that names nothing.
RL_GAMES_ENV_NAME: Final[str] = "mjlab_rlgpu"

# mjlab 在 reset 批次上产出的 episode 级指标，转成 rl_games `IsaacAlgoObserver` 认识的
# `infos["episode"]` 键。`IsaacAlgoObserver` 会对每步的 dict 在两次 print 之间取均值，
# 于是 W&B 上 `<前缀>/<项>` 是这段时间内**所有结束 episode** 的均值，而不是最后一个
# step 的瞬时值（8192 envs 下每步只有约 14 个 env 结束，逐点采样会非常抖）。
#
# `Episode_Termination/*` 故意不转发：它的值是“本 step 结束的 env 里有多少个”，区间平均
# 后单位不可读。终止原因由 `Episode_Metrics/termination_*` / `fall_*`（reduce="last"）
# 以“结束 episode 的占比”给出。
_EPISODE_LOG_PREFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("Episode_Reward/", "Reward/"),  # 已乘权重，按 episode 秒数归一（mjlab 口径）
    ("Episode_Metrics/", "Metrics/"),
)


def _aim_offscreen_camera_at_env0(env: ManagerBasedRlEnv) -> None:
    """Shift a WORLD-view lookat from env-local to world coordinates.

    mjlab's ``ViewerConfig.lookat`` is world-absolute, but a grid scene puts env 0 at a
    corner of the grid, while our baseline-derived view is expressed around one hand.
    mjlab 1.6 offers no env-relative WORLD lookat, so the offscreen camera is the seam.
    """
    viewer = env.cfg.viewer
    if viewer.origin_type not in (
        ViewerConfig.OriginType.WORLD,
        ViewerConfig.OriginType.AUTO,
    ):
        return  # ASSET_ROOT / ASSET_BODY are tracking cameras: lookat is the body itself.
    renderer = env._offline_renderer
    if renderer is None:  # defensive: render_mode != "rgb_array"
        return
    origin = env.scene.env_origins[0].detach().cpu().numpy()
    renderer._cam.lookat[:] = origin + np.asarray(viewer.lookat, dtype=np.float64)


class _LoggedVideoRecorder(VideoRecorder):
    """VideoRecorder that reports saved clips and cannot take the training down.

    A clip write is auxiliary logging: if ffmpeg is missing/misconfigured or the disk is full,
    print loudly, stop recording and keep training. (2026-11-24: a replaced imageio-ffmpeg
    binary killed a run at the next clip; a 5000-epoch policy must not die for a video.)
    """

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        *,
        on_saved: Callable[[Path], None] | None = None,
        **kwargs: Any,
    ):
        self._on_saved = on_saved
        super().__init__(env, **kwargs)

    def _finish_recording(self) -> None:
        path = self.current_video_path
        recorded = bool(self.current_video_frames)
        try:
            super()._finish_recording()
        except Exception as exc:
            print(f"[video] WARNING: cannot write {path}: {exc!r}; video disabled", flush=True)
            # mjlab leaves the recorder mid-finish when write_video throws; reset it and stop
            # triggering so the failure is reported once, not every interval.
            self.step_trigger = None
            self.episode_trigger = None
            self.is_recording = False
            self.current_video_frames = []
            self.current_video_path = None
            self.trigger_type = None
            return
        # mjlab clears current_video_path; capture it before. A close() with frames pending also
        # lands here, so an interrupted clip is uploaded rather than silently dropped.
        if recorded and path is not None and self._on_saved is not None:
            try:
                self._on_saved(path)
            except Exception as exc:
                print(f"[video] WARNING: upload failed for {path}: {exc!r}", flush=True)


class MjlabRlGamesEnv(IVecEnv):
    """Wraps an mjlab ManagerBasedRlEnv for rl_games PPO."""

    def __init__(
        self,
        env_cfg: ManagerBasedRlEnvCfg,
        device: str = "cuda:0",
        clip_obs: float = 5.0,
        clip_actions: float = 1.0,
        meta_path: str | None = None,
        video_folder: str | Path | None = None,
        video_length: int | None = 200,
        video_interval: int | None = 6000,
        on_video_saved: Callable[[Path], None] | None = None,
    ):
        env: ManagerBasedRlEnv = ManagerBasedRlEnv(
            cfg=env_cfg,
            device=device,
            # Offscreen (EGL) rendering only exists in rgb_array mode; it also allocates the
            # renderer up front, so a headless host fails at construction, not mid-training.
            render_mode="rgb_array" if video_folder is not None else None,
        )
        if video_folder is not None:
            _aim_offscreen_camera_at_env0(env)
            if video_interval is None:
                # Play / inspection: one clip per episode, recorded to its end.
                recorder_kwargs: dict[str, Any] = {
                    "video_folder": video_folder,
                    "episode_trigger": lambda episode: True,
                    "video_length": video_length,
                    "name_prefix": "play",
                }
                schedule = "every episode (full length)"
            else:
                recorder_kwargs = {
                    "video_folder": video_folder,
                    "step_trigger": lambda step: step % video_interval == 0,
                    "video_length": video_length,
                    "name_prefix": "train",
                }
                schedule = f"{video_length} frames every {video_interval} env steps"
            env = _LoggedVideoRecorder(env, on_saved=on_video_saved, **recorder_kwargs)
            print(f"[video] env 0 -> {video_folder} ({schedule})", flush=True)
        self.env = env
        self.device = device
        self.num_envs = self.env.num_envs
        self.clip_obs = clip_obs
        self.clip_actions = clip_actions
        # 最近一次 episode 指标；没有 env reset 的 step 复用上一次的值，保证
        # `infos["episode"]` 的键集合恒定（IsaacAlgoObserver 按第一个 dict 的键遍历）。
        self._episode_log: dict[str, Any] = {}

        actor_dim = int(self.env.observation_manager.group_obs_dim["actor"][0])
        critic_dim = int(self.env.observation_manager.group_obs_dim["critic"][0])
        action_dim = int(self.env.action_manager.total_action_dim)
        # Record the real observation/action dimensions in the run's meta.json; rl_games
        # itself is the enforcement point (a shape mismatch fails at checkpoint load).
        self.meta_path = meta_path
        if meta_path is not None:
            merge_meta(meta_path, obs_dim=actor_dim, critic_dim=critic_dim, action_dim=action_dim)

        self._obs_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(actor_dim,), dtype=np.float32
        )
        self._state_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(critic_dim,), dtype=np.float32
        )
        self._act_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32
        )

    def _format_obs(self, obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        actor_obs = torch.clamp(obs_dict["actor"], -self.clip_obs, self.clip_obs)
        critic_obs = torch.clamp(obs_dict["critic"], -self.clip_obs, self.clip_obs)
        return {"obs": actor_obs, "states": critic_obs}

    def _take_episode_log(self, extras: dict[str, Any]) -> dict[str, Any]:
        """把 mjlab 的 ``extras["log"]``（仅 reset 步非空）转成 ``infos["episode"]``。"""
        log = extras.get("log")
        if log:
            named: dict[str, Any] = {}
            for key, value in log.items():
                for src, dst in _EPISODE_LOG_PREFIXES:
                    if key.startswith(src):
                        named[dst + key[len(src) :]] = value
                        break
            self._episode_log = named
        # 交给 observer 的是浅拷贝：IsaacAlgoObserver 会就地改写 dict 里的值
        # （把 python float 包成 tensor、给 0-d 张量补 batch 维）。
        return dict(self._episode_log)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        actions = actions.to(self.device)
        if actions.ndim == 1:
            # rl_games' player squeezes the batch dim when the env batch is 1; restore it so the
            # action manager sees (num_envs=1, action_dim) instead of one action per joint.
            actions = actions.unsqueeze(0)
        actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        obs_dict, rewards, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)
        info: dict[str, Any] = dict(extras)
        info["time_outs"] = truncated
        info["episode"] = self._take_episode_log(extras)
        return self._format_obs(obs_dict), rewards, dones, info

    def reset(self) -> dict[str, torch.Tensor]:
        obs_dict, extras = self.env.reset()
        self._take_episode_log(extras)
        return self._format_obs(obs_dict)

    def get_number_of_agents(self) -> int:
        return 1

    # rl_games' player path (BasePlayer.create_env -> env_configurations.get_env_info) reads
    # these two attributes directly, unlike the training path which uses get_env_info().
    @property
    def observation_space(self) -> gym.spaces.Space:
        return self._obs_space

    @property
    def action_space(self) -> gym.spaces.Space:
        return self._act_space

    def get_env_info(self) -> dict[str, Any]:
        return {
            "action_space": self._act_space,
            "observation_space": self._obs_space,
            "state_space": self._state_space,
            "agents": 1,
            "value_size": 1,
        }

    def set_train_info(self, env_frames: int, *args: Any, **kwargs: Any) -> None:
        del env_frames, args, kwargs

    def get_env_state(self) -> dict[str, Any]:
        return {}

    def set_env_state(self, env_state: dict[str, Any]) -> None:
        del env_state

    def close(self) -> None:
        self.env.close()


# rl_games never closes the env it creates (no agent.close() in its train/play path), so the
# final in-progress clip would be dropped and the EGL renderer torn down during interpreter
# shutdown. Track the process's env so the entrypoint can close it deterministically.
_created_envs: list[MjlabRlGamesEnv] = []


def close_registered_envs() -> None:
    """Close every env created by :func:`register_rl_games_env` (flush video, free EGL)."""
    while _created_envs:
        _created_envs.pop().close()


def register_rl_games_env(
    env_cfg: ManagerBasedRlEnvCfg,
    device: str = "cuda:0",
    clip_obs: float = 5.0,
    clip_actions: float = 1.0,
    meta_path: str | None = None,
    video_folder: str | Path | None = None,
    video_length: int | None = 200,
    video_interval: int | None = 6000,
    on_video_saved: Callable[[Path], None] | None = None,
) -> str:
    """Register an mjlab env factory in rl_games under :data:`RL_GAMES_ENV_NAME`."""
    env_name = RL_GAMES_ENV_NAME

    def _create_vec_env(**kwargs: Any) -> MjlabRlGamesEnv:
        del kwargs
        env = MjlabRlGamesEnv(
            env_cfg=env_cfg,
            device=device,
            clip_obs=clip_obs,
            clip_actions=clip_actions,
            meta_path=meta_path,
            video_folder=video_folder,
            video_length=video_length,
            video_interval=video_interval,
            on_video_saved=on_video_saved,
        )
        _created_envs.append(env)
        return env

    vecenv.register(
        env_name,
        lambda config_name, num_actors, **kwargs: env_configurations.configurations[
            config_name
        ]["env_creator"](**kwargs),
    )
    env_configurations.register(
        env_name,
        {
            "vecenv_type": env_name,
            "env_creator": _create_vec_env,
        },
    )
    return env_name
