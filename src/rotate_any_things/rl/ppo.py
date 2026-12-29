"""Single-file ManiSkill/CleanRL-style white-box PPO (Sync, DDP, RLinf Async) on DirectEnv."""

from __future__ import annotations

import math
import os
import queue
import socket
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import tyro
import warp as wp

from rotate_any_things.direct import (
    DirectEnv,
    make_direct_env,
    make_push_cube_env,
)
from rotate_any_things.direct.multi_pair_env import MultiPairEnv, parse_pair
from rotate_any_things.direct.rotate_pair_env import make_rotate_pair_direct_cfg
from rotate_any_things.recipe import recipe_payload, stamp_recipe

_DEFAULT_MLP_UNITS: tuple[int, ...] = (512, 512, 256, 128)
_HALF_LOG_2PI: float = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_2PI_E: float = 0.5 * math.log(2.0 * math.pi * math.e)
_WARP_INITIALIZED: bool = False

__all__ = [
    "AsymmetricActorCritic",
    "PPOConfig",
    "RolloutBatch",
    "RolloutBuffer",
    "RunningMeanStd",
    "compute_gae_from_tensors",
    "main",
    "ppo_update_step",
    "run_ppo",
    "train_async",
    "train_ddp",
    "train_single_gpu_async",
    "train_sync",
    "update_adaptive_lr",
]


@wp.kernel
def _compute_gae_kernel(
    rewards: wp.array2d(dtype=wp.float32),
    dones: wp.array2d(dtype=wp.uint8),
    time_outs: wp.array2d(dtype=wp.uint8),
    values: wp.array2d(dtype=wp.float32),
    last_values: wp.array(dtype=wp.float32),
    advantages: wp.array2d(dtype=wp.float32),
    returns: wp.array2d(dtype=wp.float32),
    horizon: int,
    gamma: float,
    tau: float,
    reward_scale: float,
    value_bootstrap: int,
) -> None:
    env_id = wp.tid()
    last_gae = float(0.0)
    next_val = last_values[env_id]
    for k in range(horizon):
        t = horizon - 1 - k
        v = values[t, env_id]
        r = rewards[t, env_id] * reward_scale
        if value_bootstrap != 0 and time_outs[t, env_id] != wp.uint8(0):
            r = r + gamma * v
        mask = float(1.0)
        if dones[t, env_id] != wp.uint8(0):
            mask = float(0.0)
        delta = r + gamma * next_val * mask - v
        last_gae = delta + gamma * tau * mask * last_gae
        advantages[t, env_id] = last_gae
        returns[t, env_id] = last_gae + v
        next_val = v


# =============================================================================
# 1. Configuration (parsed directly by tyro.cli)
# =============================================================================


@dataclass
class PPOConfig:
    """Configuration for white-box Sync / DDP / Async PPO."""

    # Task
    task: Literal["rotate_pair", "push_cube"] = "rotate_pair"
    object_type: str = "baoding"
    object_pair: tuple[str, str] | None = None
    pairs: tuple[str, ...] = ()
    """Train one policy on several pairs (e.g. baoding cube cylinder+cube); sync mode only."""
    roa_hist_len: int = 30
    roa_latent_dim: int = 8
    roa_lambda_start_epoch: int = 2000
    roa_lambda_end_epoch: int = 4000
    """ROA regularization weight ramps linearly 0 -> 1 between these epochs."""
    num_envs: int = 8192
    seed: int = 42
    # Matches train_queue.sh / eval_baoding_30s.py baseline rest pose.
    rest_pose: str = "half_grip"

    # Architecture & PPO variant knobs
    hidden_units: tuple[int, ...] = (512, 512, 256, 128)
    activation: Literal["elu", "tanh"] = "elu"
    init_mode: Literal["default", "orthogonal"] = "default"
    normalize_obs: bool = True
    normalize_value: bool = True
    use_aux_value: bool = True
    target_kl_stop: float = 0.0

    # Execution mode
    mode: Literal["sync", "ddp", "async", "single_gpu_async"] = "sync"
    device: str = "cuda:0"
    learner_device: str = "cuda:1"
    use_bf16: bool = False
    compile_ppo: bool = False

    # PPO hyperparameters (aligned with rl_games_cfg.py)
    max_epochs: int = 5000
    horizon_length: int = 8
    minibatch_size: int = 16384
    mini_epochs: int = 5
    gamma: float = 0.99
    tau: float = 0.95
    lr: float = 5e-4
    adaptive_lr: bool = True
    kl_threshold: float = 0.016
    e_clip: float = 0.2
    critic_coef: float = 4.0
    bounds_loss_coef: float = 0.0001
    entropy_coef: float = 0.0
    grad_norm: float = 1.0
    reward_scale: float = 0.01
    clip_obs: float = 5.0
    clip_value: bool = True
    value_bootstrap: bool = True
    normalize_advantage: bool = True
    # Matches rl_games PPODataset(permute=False) + env-major swap_and_flatten01.
    shuffle_minibatches: bool = False
    # Matches train.py _configure_determinism (disables TF32 matmul/cudnn).
    allow_tf32: bool = False

    # RLinf-style decoupled async parameters
    max_lag: int = 2
    is_ratio_clip: float = 2.0
    queue_size: int = 2

    # Logging / checkpoints
    log_interval: int = 10
    save_interval: int = 500
    resume: str | None = None
    # Optional per-run ADR schedule overrides (rotate_pair DirectEnv).
    adr_advance_phases: float | None = None
    adr_retreat_phases: float | None = None
    adr_min_gate_level: int | None = None
    adr_update_interval_steps: int | None = None
    # Optional explicit curriculum/ADR overrides when resuming older checkpoints.
    resume_curriculum_level: int | None = None
    resume_init_rand_level: float | None = None
    resume_adr_level: float | None = None
    out_dir: str = "runs/direct_ppo"
    wandb: bool = False
    wandb_project: str = "rotate_any_things"
    wandb_entity: str | None = "phil_ning"
    wandb_base_url: str = "http://10.7.30.150:30091"


# =============================================================================
# 2. Normalizer & Asymmetric Actor-Critic Network
# =============================================================================


class RunningMeanStd(nn.Module):
    """Batched running mean/variance normalizer with optional DDP synchronization."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-5) -> None:
        super().__init__()
        self.epsilon: float = float(epsilon)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor, *, ddp: bool = False) -> None:
        """Update running statistics from a batch ``x`` of shape ``[N, *shape]``."""
        x64: torch.Tensor = x.to(torch.float64)
        batch_count: torch.Tensor = torch.tensor(
            float(x64.shape[0]), device=x64.device, dtype=torch.float64
        )
        batch_sum: torch.Tensor = x64.sum(dim=0)
        batch_sq_sum: torch.Tensor = (x64 * x64).sum(dim=0)

        if ddp and dist.is_available() and dist.is_initialized():
            dist.all_reduce(batch_count, op=dist.ReduceOp.SUM)
            dist.all_reduce(batch_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(batch_sq_sum, op=dist.ReduceOp.SUM)

        if float(batch_count.item()) <= 0.0:
            return
        batch_mean: torch.Tensor = batch_sum / batch_count
        batch_var: torch.Tensor = torch.clamp(
            batch_sq_sum / batch_count - batch_mean * batch_mean, min=0.0
        )
        self._merge(batch_mean, batch_var, batch_count)

    @torch.no_grad()
    def _merge(
        self,
        batch_mean: torch.Tensor,
        batch_var: torch.Tensor,
        batch_count: torch.Tensor,
    ) -> None:
        delta: torch.Tensor = batch_mean - self.mean
        tot_count: torch.Tensor = self.count + batch_count
        new_mean: torch.Tensor = self.mean + delta * (batch_count / tot_count)
        m_a: torch.Tensor = self.var * self.count
        m_b: torch.Tensor = batch_var * batch_count
        m2: torch.Tensor = (
            m_a + m_b + (delta * delta) * (self.count * batch_count / tot_count)
        )
        new_var: torch.Tensor = m2 / tot_count
        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        """Normalize and optionally clamp tensor ``x``."""
        mean32: torch.Tensor = self.mean.to(x.dtype)
        std32: torch.Tensor = torch.sqrt(self.var.to(x.dtype) + self.epsilon)
        out: torch.Tensor = (x - mean32) / std32
        if clip > 0.0:
            out = torch.clamp(out, -clip, clip)
        return out

    def denormalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        """Undo normalization (used for value predictions, clamped to [-clip, clip])."""
        mean32: torch.Tensor = self.mean.to(x.dtype)
        std32: torch.Tensor = torch.sqrt(self.var.to(x.dtype) + self.epsilon)
        val: torch.Tensor = torch.clamp(x, -clip, clip) if clip > 0.0 else x
        return val * std32 + mean32


def _build_trunk(
    in_dim: int,
    hidden_units: tuple[int, ...],
    activation: Literal["elu", "tanh"] = "elu",
) -> nn.Sequential:
    act_cls: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.ELU
    layers: list[nn.Module] = []
    prev_dim: int = in_dim
    for h_dim in hidden_units:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(act_cls())
        prev_dim = h_dim
    return nn.Sequential(*layers)


def _build_mlp(
    in_dim: int,
    hidden_units: tuple[int, ...],
    out_dim: int,
    activation: Literal["elu", "tanh"] = "elu",
) -> nn.Sequential:
    trunk: nn.Sequential = _build_trunk(in_dim, hidden_units, activation=activation)
    last_h: int = hidden_units[-1] if hidden_units else in_dim
    return nn.Sequential(*list(trunk), nn.Linear(last_h, out_dim))


def _ortho_init_linear(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)


class AsymmetricActorCritic(nn.Module):
    """Separate Actor (obs->action + aux value) and Central Critic (state->1)."""

    def __init__(
        self,
        actor_dim: int = 187,
        critic_dim: int = 201,
        action_dim: int = 20,
        hidden_units: tuple[int, ...] = _DEFAULT_MLP_UNITS,
        activation: Literal["elu", "tanh"] = "elu",
        init_mode: Literal["default", "orthogonal"] = "default",
        normalize_obs: bool = True,
        normalize_value: bool = True,
    ) -> None:
        super().__init__()
        self.actor_dim: int = int(actor_dim)
        self.critic_dim: int = int(critic_dim)
        self.action_dim: int = int(action_dim)
        self.normalize_obs: bool = bool(normalize_obs)
        self.normalize_value: bool = bool(normalize_value)

        last_h: int = hidden_units[-1] if hidden_units else actor_dim
        self.actor_mlp: nn.Sequential = _build_trunk(
            actor_dim, hidden_units, activation=activation
        )
        self.actor_mu: nn.Linear = nn.Linear(last_h, action_dim)
        self.actor_value: nn.Linear = nn.Linear(last_h, 1)
        self.critic_mlp: nn.Sequential = _build_mlp(
            critic_dim, hidden_units, 1, activation=activation
        )
        self.log_std: nn.Parameter = nn.Parameter(torch.zeros(action_dim))

        if init_mode == "orthogonal":
            sqrt2: float = math.sqrt(2.0)
            for mod in self.actor_mlp:
                if isinstance(mod, nn.Linear):
                    _ortho_init_linear(mod, sqrt2)
            critic_layers: list[nn.Module] = list(self.critic_mlp)
            for mod in critic_layers[:-1]:
                if isinstance(mod, nn.Linear):
                    _ortho_init_linear(mod, sqrt2)
            last_critic: nn.Module = critic_layers[-1]
            if isinstance(last_critic, nn.Linear):
                _ortho_init_linear(last_critic, 1.0)
            _ortho_init_linear(self.actor_mu, 0.01)
            _ortho_init_linear(self.actor_value, 1.0)
        else:
            # Match rl_games network_builder.py: zero all Linear biases under default init.
            for module in (
                self.actor_mlp,
                self.actor_mu,
                self.actor_value,
                self.critic_mlp,
            ):
                for sub in module.modules():
                    if isinstance(sub, nn.Linear) and sub.bias is not None:
                        nn.init.zeros_(sub.bias)

        self.actor_rms: RunningMeanStd = RunningMeanStd((actor_dim,))
        self.critic_rms: RunningMeanStd = RunningMeanStd((critic_dim,))
        self.value_rms: RunningMeanStd = RunningMeanStd(())

    def actor_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters updated by the actor optimizer."""
        return [
            *list(self.actor_mlp.parameters()),
            *list(self.actor_mu.parameters()),
            *list(self.actor_value.parameters()),
            self.log_std,
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters updated by the central critic optimizer."""
        return list(self.critic_mlp.parameters())

    def auxiliary_loss(
        self, actor_obs: torch.Tensor, *, clip_obs: float = 5.0
    ) -> torch.Tensor:
        """Extra actor-side loss added to the PPO actor loss (none for the plain model)."""
        del clip_obs
        return actor_obs.new_zeros(())

    def _actor_params(
        self, actor_obs: torch.Tensor, *, clip_obs: float = 5.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clipped: torch.Tensor = (
            torch.clamp(actor_obs, -clip_obs, clip_obs) if clip_obs > 0.0 else actor_obs
        )
        normed: torch.Tensor = (
            self.actor_rms.normalize(clipped, clip=clip_obs)
            if self.normalize_obs
            else clipped
        )
        feat: torch.Tensor = self.actor_mlp(normed)
        mu: torch.Tensor = self.actor_mu(feat)
        sigma: torch.Tensor = torch.exp(self.log_std).expand_as(mu)
        return mu, sigma

    @torch.no_grad()
    def act_only(
        self,
        actor_obs: torch.Tensor,
        *,
        deterministic: bool = False,
        clip_obs: float = 5.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Actor-only inference for rollout workers: returns (action, log_prob, mu, sigma)."""
        mu: torch.Tensor
        sigma: torch.Tensor
        mu, sigma = self._actor_params(actor_obs, clip_obs=clip_obs)
        action: torch.Tensor = (
            mu if deterministic else mu + sigma * torch.randn_like(mu)
        )
        z: torch.Tensor = (action - mu) / sigma
        log_prob: torch.Tensor = (-0.5 * z * z - self.log_std - _HALF_LOG_2PI).sum(
            dim=-1
        )
        return action, log_prob, mu, sigma

    @torch.no_grad()
    def value(self, critic_obs: torch.Tensor, *, clip_obs: float = 5.0) -> torch.Tensor:
        """Return denormalized scalar value prediction ``[B]``."""
        clipped: torch.Tensor = (
            torch.clamp(critic_obs, -clip_obs, clip_obs)
            if clip_obs > 0.0
            else critic_obs
        )
        normed: torch.Tensor = (
            self.critic_rms.normalize(clipped, clip=clip_obs)
            if self.normalize_obs
            else clipped
        )
        val_norm: torch.Tensor = self.critic_mlp(normed).squeeze(-1)
        return (
            self.value_rms.denormalize(val_norm) if self.normalize_value else val_norm
        )

    @torch.no_grad()
    def act(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        *,
        deterministic: bool = False,
        clip_obs: float = 5.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full actor+critic inference: returns (action, log_prob, value, mu, sigma)."""
        action: torch.Tensor
        log_prob: torch.Tensor
        mu: torch.Tensor
        sigma: torch.Tensor
        action, log_prob, mu, sigma = self.act_only(
            actor_obs, deterministic=deterministic, clip_obs=clip_obs
        )
        val: torch.Tensor = self.value(critic_obs, clip_obs=clip_obs)
        return action, log_prob, val, mu, sigma

    def evaluate(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        *,
        clip_obs: float = 5.0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Differentiable evaluation: (log_prob, entropy, value_norm, aux_val_norm, mu, sigma)."""
        clipped_a: torch.Tensor = (
            torch.clamp(actor_obs, -clip_obs, clip_obs) if clip_obs > 0.0 else actor_obs
        )
        normed_a: torch.Tensor = (
            self.actor_rms.normalize(clipped_a, clip=clip_obs)
            if self.normalize_obs
            else clipped_a
        )
        feat: torch.Tensor = self.actor_mlp(normed_a)
        mu: torch.Tensor = self.actor_mu(feat)
        sigma: torch.Tensor = torch.exp(self.log_std).expand_as(mu)
        aux_val_norm: torch.Tensor = self.actor_value(feat).squeeze(-1)

        z: torch.Tensor = (actions - mu) / sigma
        log_prob: torch.Tensor = (-0.5 * z * z - self.log_std - _HALF_LOG_2PI).sum(
            dim=-1
        )
        entropy: torch.Tensor = (
            (self.log_std + _HALF_LOG_2PI_E).sum().expand(mu.shape[0])
        )

        clipped_c: torch.Tensor = (
            torch.clamp(critic_obs, -clip_obs, clip_obs)
            if clip_obs > 0.0
            else critic_obs
        )
        normed_c: torch.Tensor = (
            self.critic_rms.normalize(clipped_c, clip=clip_obs)
            if self.normalize_obs
            else clipped_c
        )
        val_norm: torch.Tensor = self.critic_mlp(normed_c).squeeze(-1)
        return log_prob, entropy, val_norm, aux_val_norm, mu, sigma

    @torch.no_grad()
    def export_actor_payload(self) -> dict[str, torch.Tensor]:
        """Export actor weights + actor_rms on CPU for async rollout sync."""
        payload: dict[str, torch.Tensor] = {}
        for name, param in self.actor_mlp.state_dict().items():
            payload[f"actor_mlp.{name}"] = param.detach().to("cpu").clone()
        for name, param in self.actor_mu.state_dict().items():
            payload[f"actor_mu.{name}"] = param.detach().to("cpu").clone()
        payload["log_std"] = self.log_std.detach().to("cpu").clone()
        for name, buf in self.actor_rms.state_dict().items():
            payload[f"actor_rms.{name}"] = buf.detach().to("cpu").clone()
        return payload

    @torch.no_grad()
    def load_actor_payload(self, payload: dict[str, torch.Tensor]) -> None:
        """Load CPU actor payload exported by :meth:`export_actor_payload`."""
        device: torch.device = self.log_std.device
        mlp_state: dict[str, torch.Tensor] = {}
        mu_state: dict[str, torch.Tensor] = {}
        rms_state: dict[str, torch.Tensor] = {}
        for key, tensor in payload.items():
            if key.startswith("actor_mlp."):
                mlp_state[key[len("actor_mlp.") :]] = tensor.to(device)
            elif key.startswith("actor_mu."):
                mu_state[key[len("actor_mu.") :]] = tensor.to(device)
            elif key.startswith("actor_rms."):
                rms_state[key[len("actor_rms.") :]] = tensor.to(device)
            elif key == "log_std":
                self.log_std.copy_(tensor.to(device))
        if mlp_state:
            self.actor_mlp.load_state_dict(mlp_state)
        if mu_state:
            self.actor_mu.load_state_dict(mu_state)
        if rms_state:
            self.actor_rms.load_state_dict(rms_state)


class HistoryEncoder(nn.Module):
    """HORA-style adaptation module: per-step MLP then three temporal 1D convolutions."""

    def __init__(self, hist_len: int, frame_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.hist_len: int = int(hist_len)
        self.frame_dim: int = int(frame_dim)
        self.frame_mlp: nn.Sequential = nn.Sequential(
            nn.Linear(frame_dim, 32), nn.ELU(), nn.Linear(32, 32), nn.ELU()
        )
        self.temporal: nn.Sequential = nn.Sequential(
            nn.Conv1d(32, 32, 9, stride=2), nn.ELU(),
            nn.Conv1d(32, 32, 5), nn.ELU(),
            nn.Conv1d(32, 32, 5), nn.ELU(),
            nn.Flatten(),
        )
        flat_dim: int = int(self.temporal(torch.zeros(1, 32, hist_len)).shape[-1])
        self.head: nn.Linear = nn.Linear(flat_dim, latent_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        frames: torch.Tensor = self.frame_mlp(
            history.reshape(-1, self.hist_len, self.frame_dim)
        )
        return self.head(self.temporal(frames.transpose(1, 2)))


class RoaActorCritic(AsymmetricActorCritic):
    """Single-stage Regularized Online Adaptation (Fu et al., CoRL 2022, arXiv:2210.10044).

    Actor obs layout: ``[base | history (hist_len x frame_dim) | privileged descriptor]``.
    The policy acts on ``[base, z]``: ``z = mu(e)`` while training, ``z = phi(history)`` when
    ``deploy`` is set. Loss: ``lam * |z_mu - sg z_phi|^2 + |sg z_mu - z_phi|^2``.
    """

    def __init__(
        self,
        *,
        base_actor_dim: int,
        hist_len: int,
        frame_dim: int,
        priv_dim: int,
        latent_dim: int,
        critic_dim: int,
        action_dim: int,
        hidden_units: tuple[int, ...] = _DEFAULT_MLP_UNITS,
        activation: Literal["elu", "tanh"] = "elu",
        init_mode: Literal["default", "orthogonal"] = "default",
        normalize_obs: bool = True,
        normalize_value: bool = True,
    ) -> None:
        self_kwargs: dict[str, Any] = {
            "base_actor_dim": base_actor_dim, "hist_len": hist_len, "frame_dim": frame_dim,
            "priv_dim": priv_dim, "latent_dim": latent_dim, "critic_dim": critic_dim,
            "action_dim": action_dim, "hidden_units": tuple(hidden_units),
            "activation": activation, "init_mode": init_mode,
            "normalize_obs": normalize_obs, "normalize_value": normalize_value,
        }
        super().__init__(
            actor_dim=base_actor_dim + latent_dim,
            critic_dim=critic_dim,
            action_dim=action_dim,
            hidden_units=hidden_units,
            activation=activation,
            init_mode=init_mode,
            normalize_obs=normalize_obs,
            normalize_value=normalize_value,
        )
        self.init_kwargs: dict[str, Any] = self_kwargs
        self.base_actor_dim: int = int(base_actor_dim)
        self.hist_dim: int = int(hist_len * frame_dim)
        self.actor_dim = self.base_actor_dim + self.hist_dim + int(priv_dim)
        self.actor_rms = RunningMeanStd((self.actor_dim,))
        self.priv_encoder: nn.Sequential = nn.Sequential(
            nn.Linear(priv_dim, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, latent_dim),
        )
        self.history_encoder: HistoryEncoder = HistoryEncoder(hist_len, frame_dim, latent_dim)
        self.register_buffer("roa_lambda", torch.zeros(()))
        self.deploy: bool = False

    def actor_parameters(self) -> list[nn.Parameter]:
        return [
            *super().actor_parameters(),
            *list(self.priv_encoder.parameters()),
            *list(self.history_encoder.parameters()),
        ]

    def _split(
        self, actor_obs: torch.Tensor, clip_obs: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        clipped: torch.Tensor = (
            torch.clamp(actor_obs, -clip_obs, clip_obs) if clip_obs > 0.0 else actor_obs
        )
        normed: torch.Tensor = (
            self.actor_rms.normalize(clipped, clip=clip_obs) if self.normalize_obs else clipped
        )
        priv_dim: int = normed.shape[-1] - self.base_actor_dim - self.hist_dim
        return normed.split((self.base_actor_dim, self.hist_dim, priv_dim), dim=-1)

    def _actor_feat(self, actor_obs: torch.Tensor, clip_obs: float) -> torch.Tensor:
        base: torch.Tensor
        hist: torch.Tensor
        priv: torch.Tensor
        base, hist, priv = self._split(actor_obs, clip_obs)
        z: torch.Tensor = self.history_encoder(hist) if self.deploy else self.priv_encoder(priv)
        return self.actor_mlp(torch.cat([base, z], dim=-1))

    def _actor_params(
        self, actor_obs: torch.Tensor, *, clip_obs: float = 5.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mu: torch.Tensor = self.actor_mu(self._actor_feat(actor_obs, clip_obs))
        return mu, torch.exp(self.log_std).expand_as(mu)

    def evaluate(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        *,
        clip_obs: float = 5.0,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        feat: torch.Tensor = self._actor_feat(actor_obs, clip_obs)
        mu: torch.Tensor = self.actor_mu(feat)
        sigma: torch.Tensor = torch.exp(self.log_std).expand_as(mu)
        aux_val_norm: torch.Tensor = self.actor_value(feat).squeeze(-1)
        z: torch.Tensor = (actions - mu) / sigma
        log_prob: torch.Tensor = (-0.5 * z * z - self.log_std - _HALF_LOG_2PI).sum(dim=-1)
        entropy: torch.Tensor = (self.log_std + _HALF_LOG_2PI_E).sum().expand(mu.shape[0])
        clipped_c: torch.Tensor = (
            torch.clamp(critic_obs, -clip_obs, clip_obs) if clip_obs > 0.0 else critic_obs
        )
        normed_c: torch.Tensor = (
            self.critic_rms.normalize(clipped_c, clip=clip_obs) if self.normalize_obs else clipped_c
        )
        val_norm: torch.Tensor = self.critic_mlp(normed_c).squeeze(-1)
        return log_prob, entropy, val_norm, aux_val_norm, mu, sigma

    def auxiliary_loss(
        self, actor_obs: torch.Tensor, *, clip_obs: float = 5.0
    ) -> torch.Tensor:
        hist: torch.Tensor
        priv: torch.Tensor
        _, hist, priv = self._split(actor_obs, clip_obs)
        z_mu: torch.Tensor = self.priv_encoder(priv)
        z_phi: torch.Tensor = self.history_encoder(hist)
        pull: torch.Tensor = (z_mu - z_phi.detach()).pow(2).sum(-1).mean()
        imitate: torch.Tensor = (z_mu.detach() - z_phi).pow(2).sum(-1).mean()
        return self.roa_lambda * pull + imitate


# =============================================================================
# 3. Rollout Storage, GAE & Cross-GPU Async Chunk Packing
# =============================================================================


@dataclass
class RolloutBatch:
    """Flattened ``[T * B, ...]`` PPO training batch."""

    actor_obs: torch.Tensor
    critic_obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    mus: torch.Tensor
    sigmas: torch.Tensor
    policy_version: int = 0


def compute_gae_from_tensors(
    *,
    actor_obs: torch.Tensor,
    critic_obs: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    time_outs: torch.Tensor,
    values: torch.Tensor,
    last_values: torch.Tensor,
    mus: torch.Tensor,
    sigmas: torch.Tensor,
    gamma: float,
    tau: float,
    reward_scale: float,
    value_bootstrap: bool,
    policy_version: int = 0,
) -> RolloutBatch:
    """Compute GAE and flatten ``[T, B, ...]`` rollout tensors into a :class:`RolloutBatch`."""
    horizon: int = int(rewards.shape[0])
    num_envs: int = int(rewards.shape[1])

    if rewards.is_cuda and rewards.dtype == torch.float32 and rewards.is_contiguous():
        # Ensure Warp is initialized once when called standalone (e.g. unit tests).
        global _WARP_INITIALIZED
        if not _WARP_INITIALIZED:
            wp.init()
            _WARP_INITIALIZED = True
        advantages: torch.Tensor = torch.empty_like(rewards)
        returns: torch.Tensor = torch.empty_like(rewards)
        # Reinterpret bool masks as uint8 without copying (both are 1 byte per element).
        dones_uint8: torch.Tensor = (
            dones.contiguous().view(torch.uint8)
            if dones.dtype == torch.bool
            else dones.to(torch.uint8).contiguous()
        )
        time_outs_uint8: torch.Tensor = (
            time_outs.contiguous().view(torch.uint8)
            if time_outs.dtype == torch.bool
            else time_outs.to(torch.uint8).contiguous()
        )
        last_values_contig: torch.Tensor = last_values.to(torch.float32).contiguous()
        values_contig: torch.Tensor = values.to(torch.float32).contiguous()
        warp_stream: Any = wp.stream_from_torch(
            torch.cuda.current_stream(rewards.device)
        )
        wp.launch(
            _compute_gae_kernel,
            dim=num_envs,
            inputs=[
                wp.from_torch(rewards),
                wp.from_torch(dones_uint8),
                wp.from_torch(time_outs_uint8),
                wp.from_torch(values_contig),
                wp.from_torch(last_values_contig),
                wp.from_torch(advantages),
                wp.from_torch(returns),
                horizon,
                float(gamma),
                float(tau),
                float(reward_scale),
                1 if value_bootstrap else 0,
            ],
            device=str(rewards.device),
            stream=warp_stream,
        )
    else:
        shaped_rewards: torch.Tensor = rewards * float(reward_scale)
        if value_bootstrap:
            # Matches rl_games: auto-reset overwrites next_obs on time_out, so bootstrap with V(s_t).
            shaped_rewards = shaped_rewards + float(gamma) * values * time_outs.to(
                rewards.dtype
            )

        advantages = torch.zeros_like(rewards)
        last_gae: torch.Tensor = torch.zeros(
            num_envs, device=rewards.device, dtype=rewards.dtype
        )
        not_done: torch.Tensor = (~dones).to(rewards.dtype)

        for t in reversed(range(horizon)):
            next_val: torch.Tensor = last_values if t == horizon - 1 else values[t + 1]
            mask: torch.Tensor = not_done[t]
            delta: torch.Tensor = (
                shaped_rewards[t] + float(gamma) * next_val * mask - values[t]
            )
            last_gae = delta + float(gamma) * float(tau) * mask * last_gae
            advantages[t] = last_gae

        returns = advantages + values
    total: int = horizon * num_envs
    return RolloutBatch(
        actor_obs=actor_obs.reshape(total, -1),
        critic_obs=critic_obs.reshape(total, -1),
        actions=actions.reshape(total, -1),
        log_probs=log_probs.reshape(total),
        values=values.reshape(total),
        returns=returns.reshape(total),
        advantages=advantages.reshape(total),
        mus=mus.reshape(total, -1),
        sigmas=sigmas.reshape(total, -1),
        policy_version=int(policy_version),
    )


class RolloutBuffer:
    """Pre-allocated GPU buffer for ``[horizon, num_envs, ...]`` rollouts."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        actor_dim: int,
        critic_dim: int,
        action_dim: int,
        device: str | torch.device,
    ) -> None:
        self.horizon: int = int(horizon)
        self.num_envs: int = int(num_envs)
        self.device: torch.device = torch.device(device)

        self.actor_obs: torch.Tensor = torch.zeros(
            (horizon, num_envs, actor_dim), device=self.device, dtype=torch.float32
        )
        self.critic_obs: torch.Tensor = torch.zeros(
            (horizon, num_envs, critic_dim), device=self.device, dtype=torch.float32
        )
        self.actions: torch.Tensor = torch.zeros(
            (horizon, num_envs, action_dim), device=self.device, dtype=torch.float32
        )
        self.log_probs: torch.Tensor = torch.zeros(
            (horizon, num_envs), device=self.device, dtype=torch.float32
        )
        self.rewards: torch.Tensor = torch.zeros(
            (horizon, num_envs), device=self.device, dtype=torch.float32
        )
        self.dones: torch.Tensor = torch.zeros(
            (horizon, num_envs), device=self.device, dtype=torch.bool
        )
        self.time_outs: torch.Tensor = torch.zeros(
            (horizon, num_envs), device=self.device, dtype=torch.bool
        )
        self.values: torch.Tensor = torch.zeros(
            (horizon, num_envs), device=self.device, dtype=torch.float32
        )
        self.mus: torch.Tensor = torch.zeros(
            (horizon, num_envs, action_dim), device=self.device, dtype=torch.float32
        )
        self.sigmas: torch.Tensor = torch.zeros(
            (horizon, num_envs, action_dim), device=self.device, dtype=torch.float32
        )

    def add(
        self,
        step: int,
        *,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        time_outs: torch.Tensor,
        values: torch.Tensor,
        mus: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> None:
        """Record one control step across all parallel environments."""
        self.actor_obs[step].copy_(actor_obs)
        self.critic_obs[step].copy_(critic_obs)
        self.actions[step].copy_(actions)
        self.log_probs[step].copy_(log_probs)
        self.rewards[step].copy_(rewards)
        self.dones[step].copy_(dones)
        self.time_outs[step].copy_(time_outs)
        self.values[step].copy_(values)
        self.mus[step].copy_(mus)
        self.sigmas[step].copy_(sigmas)

    def compute_gae(
        self,
        last_values: torch.Tensor,
        *,
        gamma: float,
        tau: float,
        reward_scale: float,
        value_bootstrap: bool,
        policy_version: int = 0,
    ) -> RolloutBatch:
        """Compute GAE on the current buffer and return a flattened :class:`RolloutBatch`."""
        return compute_gae_from_tensors(
            actor_obs=self.actor_obs,
            critic_obs=self.critic_obs,
            actions=self.actions,
            log_probs=self.log_probs,
            rewards=self.rewards,
            dones=self.dones,
            time_outs=self.time_outs,
            values=self.values,
            last_values=last_values,
            mus=self.mus,
            sigmas=self.sigmas,
            gamma=gamma,
            tau=tau,
            reward_scale=reward_scale,
            value_bootstrap=value_bootstrap,
            policy_version=policy_version,
        )


def pack_raw_chunk_to_cpu(
    buf: RolloutBuffer,
    *,
    next_critic_obs: torch.Tensor,
    policy_version: int,
    ep_stats: dict[str, float],
) -> dict[str, Any]:
    """Copy raw rollout chunk to CPU for cross-GPU async queue transport (no P2P needed)."""
    return {
        "actor_obs": buf.actor_obs.detach().to("cpu"),
        "critic_obs": buf.critic_obs.detach().to("cpu"),
        "actions": buf.actions.detach().to("cpu"),
        "log_probs": buf.log_probs.detach().to("cpu"),
        "rewards": buf.rewards.detach().to("cpu"),
        "dones": buf.dones.detach().to("cpu"),
        "time_outs": buf.time_outs.detach().to("cpu"),
        "mus": buf.mus.detach().to("cpu"),
        "sigmas": buf.sigmas.detach().to("cpu"),
        "next_critic_obs": next_critic_obs.detach().to("cpu"),
        "policy_version": int(policy_version),
        "ep_stats": dict(ep_stats),
    }


def unpack_raw_chunk_to_device(
    chunk: dict[str, Any], device: str | torch.device
) -> dict[str, Any]:
    """Move a CPU raw rollout chunk onto the learner device."""
    dev: torch.device = torch.device(device)
    out: dict[str, Any] = {
        "policy_version": int(chunk["policy_version"]),
        "ep_stats": dict(chunk["ep_stats"]),
    }
    for key in (
        "actor_obs",
        "critic_obs",
        "actions",
        "log_probs",
        "rewards",
        "dones",
        "time_outs",
        "mus",
        "sigmas",
        "next_critic_obs",
    ):
        tensor: torch.Tensor = chunk[key]
        out[key] = tensor.to(dev, non_blocking=True)
    return out


# =============================================================================
# 4. PPO Loss, Adaptive KL Scheduler & Update Step
# =============================================================================


def update_adaptive_lr(
    optimizer: torch.optim.Optimizer,
    kl: float,
    kl_threshold: float,
    *,
    min_lr: float = 1e-6,
    max_lr: float = 1e-2,
) -> float:
    """Adjust optimizer learning rate based on analytic Gaussian KL (matches rl_games)."""
    cur_lr: float = float(optimizer.param_groups[0]["lr"])
    new_lr: float = cur_lr
    if kl > 2.0 * kl_threshold:
        new_lr = max(cur_lr / 1.5, min_lr)
    elif kl < 0.5 * kl_threshold:
        new_lr = min(cur_lr * 1.5, max_lr)
    if new_lr != cur_lr:
        for group in optimizer.param_groups:
            group["lr"] = new_lr
    return new_lr


def _all_reduce_grads(module: nn.Module) -> None:
    """Average gradients across DDP ranks (no-op if distributed is uninitialized)."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size: float = float(dist.get_world_size())
    for param in module.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)


def _normalize_advantages_ddp(adv: torch.Tensor, *, ddp: bool) -> torch.Tensor:
    """Standardize advantages locally or globally across DDP ranks."""
    if ddp and dist.is_available() and dist.is_initialized():
        local_n: torch.Tensor = torch.tensor(
            float(adv.numel()), device=adv.device, dtype=torch.float64
        )
        local_sum: torch.Tensor = adv.to(torch.float64).sum()
        local_sq: torch.Tensor = (adv.to(torch.float64) * adv.to(torch.float64)).sum()
        dist.all_reduce(local_n, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        mean64: torch.Tensor = local_sum / local_n
        var64: torch.Tensor = torch.clamp(local_sq / local_n - mean64 * mean64, min=0.0)
        mean: torch.Tensor = mean64.to(adv.dtype)
        std: torch.Tensor = torch.sqrt(var64.to(adv.dtype))
    else:
        mean = adv.mean()
        std = adv.std(unbiased=False)
    return (adv - mean) / (std + 1e-8)


def _value_loss(
    val_norm: torch.Tensor,
    old_val_norm: torch.Tensor,
    ret_norm: torch.Tensor,
    e_clip: float,
    clip_value: bool,
) -> torch.Tensor:
    """Compute clipped or unclipped MSE value loss matching rl_games default_critic_loss."""
    if clip_value:
        val_clipped: torch.Tensor = old_val_norm + torch.clamp(
            val_norm - old_val_norm, -e_clip, e_clip
        )
        v_unclipped: torch.Tensor = (val_norm - ret_norm) ** 2
        v_clipped: torch.Tensor = (val_clipped - ret_norm) ** 2
        return torch.maximum(v_unclipped, v_clipped).mean()
    return ((val_norm - ret_norm) ** 2).mean()


def ppo_update_step(
    model: AsymmetricActorCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    batch: RolloutBatch,
    cfg: PPOConfig,
    *,
    ddp: bool = False,
    policy_lag: int = 0,
) -> dict[str, float]:
    """Run ``mini_epochs`` of PPO updates on ``batch`` and return scalar diagnostics."""
    actor_obs_clipped: torch.Tensor = (
        torch.clamp(batch.actor_obs, -cfg.clip_obs, cfg.clip_obs)
        if cfg.clip_obs > 0.0
        else batch.actor_obs
    )
    critic_obs_clipped: torch.Tensor = (
        torch.clamp(batch.critic_obs, -cfg.clip_obs, cfg.clip_obs)
        if cfg.clip_obs > 0.0
        else batch.critic_obs
    )

    if cfg.normalize_obs:
        model.actor_rms.update(actor_obs_clipped, ddp=ddp)
        model.critic_rms.update(critic_obs_clipped, ddp=ddp)

    if cfg.normalize_value:
        model.value_rms.update(batch.values, ddp=ddp)
        norm_old_values: torch.Tensor = model.value_rms.normalize(
            batch.values, clip=5.0
        )
        model.value_rms.update(batch.returns, ddp=ddp)
        norm_returns: torch.Tensor = model.value_rms.normalize(
            batch.returns, clip=5.0
        )
    else:
        norm_returns = batch.returns
        norm_old_values = batch.values

    advantages: torch.Tensor = (
        _normalize_advantages_ddp(batch.advantages, ddp=ddp)
        if cfg.normalize_advantage
        else batch.advantages
    )

    total_samples: int = int(batch.actor_obs.shape[0])
    mb_size: int = min(int(cfg.minibatch_size), total_samples)
    device: torch.device = batch.actor_obs.device

    # Accumulate scalar diagnostics on GPU and sync only once per mini-epoch / update
    # instead of calling `.item()` on every minibatch.
    actor_loss_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
    adapt_loss_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
    critic_loss_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
    kl_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
    clip_frac_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
    max_is_ratio: torch.Tensor = torch.ones((), device=device, dtype=torch.float32)
    n_updates: int = 0
    use_amp_bf16: bool = bool(cfg.use_bf16 and actor_obs_clipped.is_cuda)
    eval_fn: Any = model.evaluate
    if cfg.compile_ppo and actor_obs_clipped.is_cuda:
        compiled_eval: Any = getattr(model, "_compiled_evaluate", None)
        if compiled_eval is None:
            compiled_eval = torch.compile(model.evaluate)
            setattr(model, "_compiled_evaluate", compiled_eval)
        eval_fn = compiled_eval

    actor_params: list[nn.Parameter] = model.actor_parameters()
    critic_params: list[nn.Parameter] = model.critic_parameters()

    cur_mus: torch.Tensor = batch.mus.clone()
    cur_sigmas: torch.Tensor = batch.sigmas.clone()

    fixed_order: torch.Tensor | None = None
    if not cfg.shuffle_minibatches:
        h_len: int = int(cfg.horizon_length)
        n_envs: int = int(cfg.num_envs)
        if h_len > 1 and h_len * n_envs == total_samples:
            fixed_order = (
                torch.arange(total_samples, device=device)
                .reshape(h_len, n_envs)
                .transpose(0, 1)
                .reshape(total_samples)
            )
        else:
            fixed_order = torch.arange(total_samples, device=device)

    for mini_ep in range(int(cfg.mini_epochs)):
        perm: torch.Tensor = (
            torch.randperm(total_samples, device=device)
            if fixed_order is None
            else fixed_order
        )
        mini_ep_kl_sum: torch.Tensor = torch.zeros((), device=device, dtype=torch.float32)
        mini_ep_batches: int = 0
        for start in range(0, total_samples, mb_size):
            end: int = min(start + mb_size, total_samples)
            if end - start < 2:
                continue
            idx: torch.Tensor = perm[start:end]

            mb_actor_obs: torch.Tensor = actor_obs_clipped[idx]
            mb_critic_obs: torch.Tensor = critic_obs_clipped[idx]
            mb_actions: torch.Tensor = batch.actions[idx]
            mb_old_lp: torch.Tensor = batch.log_probs[idx]
            mb_old_val_norm: torch.Tensor = norm_old_values[idx]
            mb_ret_norm: torch.Tensor = norm_returns[idx]
            mb_adv: torch.Tensor = advantages[idx]
            mb_old_mu: torch.Tensor = cur_mus[idx]
            mb_old_sigma: torch.Tensor = cur_sigmas[idx]

            new_lp: torch.Tensor
            entropy: torch.Tensor
            val_norm: torch.Tensor
            aux_val_norm: torch.Tensor
            mu: torch.Tensor
            sigma: torch.Tensor
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=use_amp_bf16
            ):
                new_lp, entropy, val_norm, aux_val_norm, mu, sigma = eval_fn(
                    mb_actor_obs, mb_critic_obs, mb_actions, clip_obs=cfg.clip_obs
                )

            # Cast autocast outputs back to FP32 before ratio/KL/loss math for stability.
            new_log_probs: torch.Tensor = new_lp.float()
            entropy_fp32: torch.Tensor = entropy.float()
            value_norm: torch.Tensor = val_norm.float()
            aux_value_norm: torch.Tensor = aux_val_norm.float()
            action_mean: torch.Tensor = mu.float()
            action_std: torch.Tensor = sigma.float()

            log_ratio: torch.Tensor = torch.clamp(new_log_probs - mb_old_lp, -20.0, 20.0)
            ratio: torch.Tensor = torch.exp(log_ratio)
            max_is_ratio = torch.maximum(max_is_ratio, ratio.detach().max())

            if policy_lag > 0 and cfg.is_ratio_clip > 0.0:
                raw_r: torch.Tensor = ratio.detach()
                is_weight: torch.Tensor = torch.clamp(
                    raw_r, max=float(cfg.is_ratio_clip)
                ) / raw_r.clamp(min=1e-8)
            else:
                is_weight = torch.ones_like(ratio)

            surr1: torch.Tensor = ratio * mb_adv * is_weight
            surr2: torch.Tensor = (
                torch.clamp(ratio, 1.0 - cfg.e_clip, 1.0 + cfg.e_clip)
                * mb_adv
                * is_weight
            )
            policy_loss: torch.Tensor = -torch.minimum(surr1, surr2).mean()

            soft_bound: float = 1.1
            mu_high: torch.Tensor = torch.clamp(action_mean - soft_bound, min=0.0)
            mu_low: torch.Tensor = torch.clamp(-action_mean - soft_bound, min=0.0)
            bounds_loss: torch.Tensor = (
                (mu_high * mu_high + mu_low * mu_low).sum(dim=-1).mean()
            )
            aux_term: torch.Tensor
            if cfg.use_aux_value:
                aux_c_loss: torch.Tensor = _value_loss(
                    aux_value_norm,
                    mb_old_val_norm,
                    mb_ret_norm,
                    cfg.e_clip,
                    cfg.clip_value,
                )
                aux_term = 0.5 * float(cfg.critic_coef) * aux_c_loss
            else:
                aux_term = torch.zeros((), device=device, dtype=policy_loss.dtype)
            adapt_loss: torch.Tensor = model.auxiliary_loss(
                mb_actor_obs, clip_obs=cfg.clip_obs
            ).float()
            actor_loss: torch.Tensor = (
                policy_loss
                + aux_term
                + adapt_loss
                + float(cfg.bounds_loss_coef) * bounds_loss
                - float(cfg.entropy_coef) * entropy_fp32.mean()
            )
            critic_loss: torch.Tensor = _value_loss(
                value_norm,
                mb_old_val_norm,
                mb_ret_norm,
                cfg.e_clip,
                cfg.clip_value,
            )

            total_loss: torch.Tensor = actor_loss + critic_loss
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            total_loss.backward()
            if ddp:
                _all_reduce_grads(model.actor_mlp)
                _all_reduce_grads(model.actor_mu)
                _all_reduce_grads(model.actor_value)
                if model.log_std.grad is not None and dist.is_initialized():
                    dist.all_reduce(model.log_std.grad, op=dist.ReduceOp.SUM)
                    model.log_std.grad.div_(float(dist.get_world_size()))
                _all_reduce_grads(model.critic_mlp)
            nn.utils.clip_grad_norm_(actor_params, float(cfg.grad_norm))
            nn.utils.clip_grad_norm_(critic_params, float(cfg.grad_norm))
            actor_opt.step()
            critic_opt.step()

            with torch.no_grad():
                c1: torch.Tensor = torch.log(mb_old_sigma / action_std + 1e-5)
                c2: torch.Tensor = (
                    action_std.pow(2) + (mb_old_mu - action_mean).pow(2)
                ) / (2.0 * (mb_old_sigma.pow(2) + 1e-5))
                kl_tensor: torch.Tensor = (c1 + c2 - 0.5).sum(dim=-1).mean()
                cur_mus[idx] = action_mean.detach()
                cur_sigmas[idx] = action_std.detach()
                clip_frac: torch.Tensor = (
                    ((ratio - 1.0).abs() > cfg.e_clip).to(torch.float32).mean()
                )
                actor_loss_sum.add_(actor_loss.detach())
                adapt_loss_sum.add_(adapt_loss.detach())
                critic_loss_sum.add_(critic_loss.detach())
                kl_sum.add_(kl_tensor)
                mini_ep_kl_sum.add_(kl_tensor)
                clip_frac_sum.add_(clip_frac)

            n_updates += 1
            mini_ep_batches += 1

        avg_mini_ep_kl: float = 0.0
        if mini_ep_batches > 0 and (
            cfg.adaptive_lr or cfg.target_kl_stop > 0.0 or ddp
        ):
            mini_ep_kl_val: float = float(mini_ep_kl_sum.item())
            if ddp and dist.is_initialized():
                kl_buf: torch.Tensor = torch.tensor(mini_ep_kl_val, device=device)
                dist.all_reduce(kl_buf, op=dist.ReduceOp.SUM)
                mini_ep_kl_val = float(kl_buf.item()) / float(dist.get_world_size())
            avg_mini_ep_kl = mini_ep_kl_val / float(mini_ep_batches)
        if cfg.adaptive_lr and mini_ep_batches > 0 and (policy_lag == 0 or mini_ep > 0):
            update_adaptive_lr(actor_opt, avg_mini_ep_kl, cfg.kl_threshold)
        if (
            cfg.target_kl_stop > 0.0
            and mini_ep_batches > 0
            and avg_mini_ep_kl > cfg.target_kl_stop
        ):
            break

    denom: float = float(max(n_updates, 1))
    stats_vec: torch.Tensor = torch.stack(
        [
            actor_loss_sum / denom,
            critic_loss_sum / denom,
            kl_sum / denom,
            clip_frac_sum / denom,
            max_is_ratio,
            torch.exp(model.log_std.detach()).mean(),
            adapt_loss_sum / denom,
        ]
    ).cpu()
    stats_list: list[float] = [float(v) for v in stats_vec.tolist()]
    return {
        "actor_loss": stats_list[0],
        "adapt_loss": stats_list[6],
        "critic_loss": stats_list[1],
        "approx_kl": stats_list[2],
        "lr": float(actor_opt.param_groups[0]["lr"]),
        "clip_frac": stats_list[3],
        "sigma_mean": stats_list[5],
        "policy_lag": float(policy_lag),
        "is_ratio_max": stats_list[4],
    }


# =============================================================================
# 5. Logging, Rollout Collection & Sync / DDP / Async Trainers
# =============================================================================


def _log_tb(
    writer: SummaryWriter | None,
    metrics: dict[str, float],
    step: int,
) -> None:
    if writer is None:
        return
    for key, val in metrics.items():
        writer.add_scalar(key, val, step)


class _EpisodeTracker:
    """Track rolling episode stats on GPU and transfer to CPU only in ``flush()``.

    Accumulating completed-episode sums on device eliminates 8 GPU->CPU sync
    stalls per epoch during rollout collection.
    """

    def __init__(
        self, num_envs: int, device: str | torch.device, window: int = 200
    ) -> None:
        dev: torch.device = torch.device(device)
        self._ep_ret: torch.Tensor = torch.zeros(
            num_envs, device=dev, dtype=torch.float32
        )
        self._ep_len: torch.Tensor = torch.zeros(
            num_envs, device=dev, dtype=torch.int32
        )
        self._done_count: torch.Tensor = torch.zeros((), device=dev, dtype=torch.int64)
        self._done_return_sum: torch.Tensor = torch.zeros(
            (), device=dev, dtype=torch.float32
        )
        self._done_length_sum: torch.Tensor = torch.zeros(
            (), device=dev, dtype=torch.float32
        )
        self._done_fall_sum: torch.Tensor = torch.zeros(
            (), device=dev, dtype=torch.float32
        )
        self._done_success_sum: torch.Tensor = torch.zeros(
            (), device=dev, dtype=torch.float32
        )
        self._ret_hist: deque[float] = deque(maxlen=window)
        self._len_hist: deque[float] = deque(maxlen=window)
        self._phases_hist: deque[float] = deque(maxlen=window)
        self._fall_hist: deque[float] = deque(maxlen=window)
        self._succ_hist: deque[float] = deque(maxlen=window)
        self._last_env: DirectEnv | None = None
        self.total_episodes: int = 0

    def update(
        self,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        env: DirectEnv,
    ) -> None:
        self._last_env = env
        self._ep_ret.add_(rewards)
        self._ep_len.add_(1)
        dones: torch.Tensor = terminated | truncated
        done_mask: torch.Tensor = dones.to(torch.float32)
        self._done_count.add_(dones.sum(dtype=torch.int64))
        self._done_return_sum.add_((self._ep_ret * done_mask).sum())
        self._done_length_sum.add_((self._ep_len.to(torch.float32) * done_mask).sum())
        eval_info: dict[str, Any] = env.extras.get("eval", {})
        fell_tensor: torch.Tensor | None = eval_info.get("objects_fell")
        fall_source: torch.Tensor = (
            fell_tensor.to(torch.float32)
            if fell_tensor is not None
            else terminated.to(torch.float32)
        )
        self._done_fall_sum.add_((fall_source * done_mask).sum())
        success_tensor: torch.Tensor | None = eval_info.get("success")
        if success_tensor is not None:
            self._done_success_sum.add_((success_tensor.to(torch.float32) * done_mask).sum())
        self._ep_ret.masked_fill_(dones, 0.0)
        self._ep_len.masked_fill_(dones, 0)

    def flush(self, env: DirectEnv | None = None) -> None:
        """Sync accumulated GPU episode stats once (call only at log boundaries)."""
        src_env: DirectEnv | None = env if env is not None else self._last_env
        synced_stats: torch.Tensor = torch.stack(
            [
                self._done_count.to(torch.float32),
                self._done_return_sum,
                self._done_length_sum,
                self._done_fall_sum,
                self._done_success_sum,
            ]
        ).cpu()
        vals: list[float] = [float(v) for v in synced_stats.tolist()]
        n_done: int = int(round(vals[0]))
        if n_done > 0:
            denom: float = float(n_done)
            self.total_episodes += n_done
            self._ret_hist.append(vals[1] / denom)
            self._len_hist.append(vals[2] / denom)
            self._fall_hist.append(vals[3] / denom)
            self._succ_hist.append(vals[4] / denom)
            swap_cycle: Any = (
                getattr(src_env, "_swap_cycle", None) if src_env is not None else None
            )
            if swap_cycle is not None:
                self._phases_hist.append(float(swap_cycle.ema_phases))
            else:
                self._phases_hist.append(
                    sum(self._succ_hist) / float(len(self._succ_hist))
                )
            self._done_count.zero_()
            self._done_return_sum.zero_()
            self._done_length_sum.zero_()
            self._done_fall_sum.zero_()
            self._done_success_sum.zero_()

    def summary(self, *, flush: bool = True) -> dict[str, float]:
        if flush:
            self.flush()
        if not self._ret_hist:
            return {
                "ep_return": 0.0,
                "ep_len": 0.0,
                "fall_rate": 0.0,
                "ema_phases": 0.0,
                "success_rate": 0.0,
            }
        n: float = float(len(self._ret_hist))
        return {
            "ep_return": sum(self._ret_hist) / n,
            "ep_len": sum(self._len_hist) / n,
            "fall_rate": sum(self._fall_hist) / n,
            "ema_phases": self._phases_hist[-1],
            "success_rate": sum(self._succ_hist) / n,
        }


def _task_dims(cfg: PPOConfig) -> tuple[int, int, int]:
    if cfg.task == "push_cube":
        return 31, 37, 7
    return 187, 201, 20


def _build_model_from_cfg(
    actor_dim: int,
    critic_dim: int,
    action_dim: int,
    cfg: PPOConfig,
    device: str,
) -> AsymmetricActorCritic:
    return AsymmetricActorCritic(
        actor_dim=actor_dim,
        critic_dim=critic_dim,
        action_dim=action_dim,
        hidden_units=cfg.hidden_units,
        activation=cfg.activation,
        init_mode=cfg.init_mode,
        normalize_obs=cfg.normalize_obs,
        normalize_value=cfg.normalize_value,
    ).to(device)


def _apply_adr_overrides_to_cfgs(cfgs: list[Any], cfg: PPOConfig) -> dict[str, Any]:
    """Apply optional uniform ADR schedule overrides onto env config objects."""
    adr_overrides: dict[str, Any] = {}
    env_cfg: Any
    if cfg.adr_advance_phases is not None:
        val_adv: float = float(cfg.adr_advance_phases)
        for env_cfg in cfgs:
            env_cfg.adr_advance_phases = val_adv
        adr_overrides["adr_advance_phases"] = val_adv
    if cfg.adr_retreat_phases is not None:
        val_ret: float = float(cfg.adr_retreat_phases)
        for env_cfg in cfgs:
            env_cfg.adr_retreat_phases = val_ret
        adr_overrides["adr_retreat_phases"] = val_ret
    if cfg.adr_min_gate_level is not None:
        val_gate: int = int(cfg.adr_min_gate_level)
        for env_cfg in cfgs:
            env_cfg.adr_min_gate_level = val_gate
        adr_overrides["adr_min_gate_level"] = val_gate
    if cfg.adr_update_interval_steps is not None:
        val_int: int = int(cfg.adr_update_interval_steps)
        for env_cfg in cfgs:
            env_cfg.adr_update_interval_steps = val_int
        adr_overrides["adr_update_interval_steps"] = val_int
    return adr_overrides


def _apply_adr_overrides(envs: list[Any], cfg: PPOConfig) -> None:
    """Apply optional uniform ADR schedule overrides to every env instance."""
    adr_overrides: dict[str, Any] = _apply_adr_overrides_to_cfgs(
        [e.cfg for e in envs], cfg
    )
    if adr_overrides:
        print(f"[DirectPPO] ADR override: {adr_overrides}", flush=True)


def _build_env_and_model(
    cfg: PPOConfig,
    *,
    device: str,
    seed: int,
) -> tuple[DirectEnv, AsymmetricActorCritic]:
    env: DirectEnv
    if cfg.pairs:
        if cfg.mode != "sync":
            raise ValueError("Multi-pair ROA training supports --mode sync only")
        os.environ["RAT_REST_POSE"] = cfg.rest_pose
        multi: MultiPairEnv = MultiPairEnv(
            cfg.pairs, num_envs=cfg.num_envs, device=device, seed=seed, hist_len=cfg.roa_hist_len
        )
        _apply_adr_overrides(multi.envs, cfg)
        print(f"[DirectPPO] pairs={cfg.pairs} per_pair={multi.per_pair}", flush=True)
        model_roa: RoaActorCritic = RoaActorCritic(
            **multi.roa_layout,
            latent_dim=cfg.roa_latent_dim,
            critic_dim=multi.critic_dim,
            action_dim=int(multi.single_action_space.shape[0]),
            hidden_units=cfg.hidden_units,
            activation=cfg.activation,
            init_mode=cfg.init_mode,
            normalize_obs=cfg.normalize_obs,
            normalize_value=cfg.normalize_value,
        ).to(device)
        return multi, model_roa  # type: ignore[return-value]
    if cfg.task == "push_cube":
        env = make_push_cube_env(num_envs=cfg.num_envs, device=device, seed=seed)
    else:
        os.environ["RAT_REST_POSE"] = cfg.rest_pose
        print(
            f"[DirectPPO] task={cfg.task} object={cfg.object_pair or cfg.object_type} "
            f"rest_pose={cfg.rest_pose}",
            flush=True,
        )
        env = make_direct_env(
            object_type=cfg.object_type,
            object_pair=cfg.object_pair,
            num_envs=cfg.num_envs,
            device=device,
            seed=seed,
            play=False,
        )
        _apply_adr_overrides([env], cfg)
    actor_dim: int = int(env.single_observation_space.spaces["actor"].shape[0])
    critic_dim: int = int(env.single_observation_space.spaces["critic"].shape[0])
    action_dim: int = int(env.single_action_space.shape[0])
    model: AsymmetricActorCritic = _build_model_from_cfg(
        actor_dim, critic_dim, action_dim, cfg, device
    )
    return env, model


def _build_optimizers(
    model: AsymmetricActorCritic, cfg: PPOConfig
) -> tuple[torch.optim.Adam, torch.optim.Adam]:
    actor_params: list[torch.nn.Parameter] = model.actor_parameters()
    critic_params: list[torch.nn.Parameter] = model.critic_parameters()
    use_fused: bool = bool(model.log_std.is_cuda)
    actor_opt: torch.optim.Adam = torch.optim.Adam(
        actor_params, lr=cfg.lr, eps=1e-8, fused=use_fused
    )
    critic_opt: torch.optim.Adam = torch.optim.Adam(
        critic_params, lr=cfg.lr, eps=1e-8, fused=use_fused
    )
    return actor_opt, critic_opt


def _save_checkpoint(
    out_dir: Path,
    epoch: int,
    model: AsymmetricActorCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    env: DirectEnv | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path: Path = out_dir / f"ckpt_ep_{epoch}.pt"
    payload: dict[str, Any] = {
        "epoch": epoch,
        "model": model.state_dict(),
        "actor_opt": actor_opt.state_dict(),
        "critic_opt": critic_opt.state_dict(),
    }
    if isinstance(env, MultiPairEnv):
        payload["env_state"] = [_env_state(sub) for sub in env.envs]
        payload["pairs"] = env.pairs
        payload["roa_layout"] = model.init_kwargs
    elif env is not None:
        payload["env_state"] = _env_state(env)
    torch.save(payload, ckpt_path)


def _env_state(env: DirectEnv) -> dict[str, Any]:
    cycle: Any = getattr(env, "_swap_cycle", None)
    return {
        "curriculum_level": int(getattr(cycle, "curriculum_level", 0)),
        "ema_phases": float(getattr(cycle, "ema_phases", 0.0)),
        "init_rand_level": float(getattr(env, "_init_rand_level", 0.0)),
        "baoding_adr_level": float(getattr(env, "_baoding_adr_level", 0.0)),
    }


def _restore_env_state(env: DirectEnv, env_state: dict[str, Any]) -> None:
    cycle: Any = getattr(env, "_swap_cycle", None)
    if cycle is not None:
        cycle.curriculum_level = int(env_state["curriculum_level"])
        cycle.ema_phases = float(env_state["ema_phases"])
    if hasattr(env, "_init_rand_level"):
        setattr(env, "_init_rand_level", float(env_state["init_rand_level"]))
    if hasattr(env, "_baoding_adr_level"):
        setattr(env, "_baoding_adr_level", float(env_state["baoding_adr_level"]))


def _load_checkpoint(
    ckpt_path: str,
    model: AsymmetricActorCritic,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    env: DirectEnv,
    device: str | torch.device,
) -> int:
    """Restore model, optimizers, and optional curriculum/ADR state from ``ckpt_path``."""
    ckpt: dict[str, Any] = torch.load(
        ckpt_path, map_location=device, weights_only=False
    )
    model.load_state_dict(ckpt["model"])
    actor_opt.load_state_dict(ckpt["actor_opt"])
    critic_opt.load_state_dict(ckpt["critic_opt"])
    env_state: dict[str, Any] | list[dict[str, Any]] | None = ckpt.get("env_state")
    if isinstance(env, MultiPairEnv):
        if tuple(ckpt["pairs"]) != env.pairs:
            raise ValueError(f"Checkpoint pairs {ckpt['pairs']} != {env.pairs}")
        sub: DirectEnv
        state: dict[str, Any]
        for sub, state in zip(env.envs, env_state):
            _restore_env_state(sub, state)
    elif env_state is not None:
        _restore_env_state(env, env_state)
    return int(ckpt["epoch"])


def _init_wandb(cfg: PPOConfig, *, total_envs: int) -> Any:
    if not cfg.wandb:
        return None
    import wandb

    os.environ["WANDB_BASE_URL"] = cfg.wandb_base_url
    label: str = cfg.task if cfg.task == "push_cube" else cfg.object_type
    run: Any = wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        group=f"DirectPPO/{cfg.mode}/{label}",
        name=f"{cfg.mode}_{label}_n{total_envs}_s{cfg.seed}",
        config={
            "task": cfg.task,
            "mode": cfg.mode,
            "object_type": cfg.object_type,
            "object_pair": cfg.object_pair,
            "num_envs_total": total_envs,
            "horizon_length": cfg.horizon_length,
            "minibatch_size": cfg.minibatch_size,
            "max_lag": cfg.max_lag,
        },
    )
    return run


def _format_task_metric(cfg: PPOConfig, ep_stats: dict[str, float]) -> str:
    if cfg.task == "push_cube":
        return f"succ={ep_stats.get('success_rate', 0.0):.2f}"
    return f"fall={ep_stats.get('fall_rate', 0.0):.2f}"


def _collect_rollout(
    env: DirectEnv,
    model: AsymmetricActorCritic,
    buf: RolloutBuffer,
    tracker: _EpisodeTracker,
    obs: dict[str, torch.Tensor],
    cfg: PPOConfig,
    *,
    async_actor_only: bool = False,
    dummy_values: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Run ``cfg.horizon_length`` environment steps and fill ``buf``."""
    for step in range(cfg.horizon_length):
        actor_obs: torch.Tensor = obs["actor"]
        critic_obs: torch.Tensor = obs["critic"]
        buf.actor_obs[step].copy_(actor_obs)
        buf.critic_obs[step].copy_(critic_obs)
        actions: torch.Tensor
        log_probs: torch.Tensor
        values: torch.Tensor
        mus: torch.Tensor
        sigmas: torch.Tensor
        if async_actor_only:
            actions, log_probs, mus, sigmas = model.act_only(
                actor_obs, clip_obs=cfg.clip_obs
            )
            assert dummy_values is not None
            values = dummy_values
        else:
            actions, log_probs, values, mus, sigmas = model.act(
                actor_obs, critic_obs, clip_obs=cfg.clip_obs
            )
        next_obs: dict[str, torch.Tensor]
        rewards: torch.Tensor
        terminated: torch.Tensor
        truncated: torch.Tensor
        next_obs, rewards, terminated, truncated, _ = env.step(
            torch.clamp(actions, -1.0, 1.0)
        )
        buf.actions[step].copy_(actions)
        buf.log_probs[step].copy_(log_probs)
        buf.rewards[step].copy_(rewards)
        buf.dones[step].copy_(terminated | truncated)
        buf.time_outs[step].copy_(truncated)
        buf.values[step].copy_(values)
        buf.mus[step].copy_(mus)
        buf.sigmas[step].copy_(sigmas)
        tracker.update(rewards, terminated, truncated, env)
        obs = next_obs
    return obs


def train_sync(cfg: PPOConfig) -> dict[str, float]:
    """Single-GPU synchronous PPO on a DirectEnv task."""
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)
    env: DirectEnv
    model: AsymmetricActorCritic
    env, model = _build_env_and_model(cfg, device=cfg.device, seed=cfg.seed)
    actor_opt: torch.optim.Adam
    critic_opt: torch.optim.Adam
    actor_opt, critic_opt = _build_optimizers(model, cfg)

    start_epoch: int = 1
    if cfg.resume is not None:
        resumed_epoch: int = _load_checkpoint(
            cfg.resume, model, actor_opt, critic_opt, env, cfg.device
        )
        cycle: Any = getattr(env, "_swap_cycle", None)
        if cfg.resume_curriculum_level is not None and cycle is not None:
            cycle.curriculum_level = int(cfg.resume_curriculum_level)
        if cfg.resume_init_rand_level is not None and hasattr(env, "_init_rand_level"):
            setattr(env, "_init_rand_level", float(cfg.resume_init_rand_level))
        if cfg.resume_adr_level is not None and hasattr(env, "_baoding_adr_level"):
            setattr(env, "_baoding_adr_level", float(cfg.resume_adr_level))
        restored_cur: int = int(getattr(cycle, "curriculum_level", 0))
        restored_init: float = float(getattr(env, "_init_rand_level", 0.0))
        restored_adr: float = float(getattr(env, "_baoding_adr_level", 0.0))
        if hasattr(env, "set_delay_range"):
            max_delay_sub: int = int(max(0, getattr(env, "_max_delay_substeps", 0)))
            hi_delay_sub: int = int(round(max_delay_sub * restored_adr))
            env.set_delay_range(0, hi_delay_sub, resample=False)
        start_epoch = resumed_epoch + 1
        print(
            f"[sync resume] loaded {cfg.resume} (epoch={resumed_epoch}, "
            f"cur={restored_cur}, init={restored_init:.2f}, adr={restored_adr:.2f}) "
            f"-> starting at epoch {start_epoch}/{cfg.max_epochs}",
            flush=True,
        )

    buf: RolloutBuffer = RolloutBuffer(
        horizon=cfg.horizon_length,
        num_envs=cfg.num_envs,
        actor_dim=model.actor_dim,
        critic_dim=model.critic_dim,
        action_dim=model.action_dim,
        device=cfg.device,
    )
    tracker: _EpisodeTracker = _EpisodeTracker(cfg.num_envs, cfg.device)
    out_dir: Path = Path(cfg.out_dir) / "sync"
    wb_run: Any = _init_wandb(cfg, total_envs=cfg.num_envs)
    writer: SummaryWriter = SummaryWriter(log_dir=str(out_dir / "tb"))

    obs: dict[str, torch.Tensor]
    obs, _ = env.reset(seed=cfg.seed)

    rollout_ms_acc: float = 0.0
    update_ms_acc: float = 0.0
    total_ms_acc: float = 0.0
    measured_epochs: int = 0
    last_metrics: dict[str, float] = {}
    steps_per_epoch: int = cfg.num_envs * cfg.horizon_length

    # Drain CUDA timing events only on log boundaries so epochs run back-to-back
    # without per-epoch host-blocking torch.cuda.synchronize() stalls.
    pending_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = []
    use_cuda_events: bool = torch.device(cfg.device).type == "cuda"

    try:
        for epoch in range(start_epoch, cfg.max_epochs + 1):
            epoch_start_event: torch.cuda.Event | None = None
            rollout_end_event: torch.cuda.Event | None = None
            epoch_end_event: torch.cuda.Event | None = None
            cpu_epoch_start: float = 0.0
            cpu_rollout_end: float = 0.0
            cpu_epoch_end: float = 0.0
            if use_cuda_events:
                epoch_start_event = torch.cuda.Event(enable_timing=True)
                rollout_end_event = torch.cuda.Event(enable_timing=True)
                epoch_end_event = torch.cuda.Event(enable_timing=True)
                epoch_start_event.record()
            else:
                cpu_epoch_start = time.perf_counter()

            if isinstance(model, RoaActorCritic):
                ramp: int = max(cfg.roa_lambda_end_epoch - cfg.roa_lambda_start_epoch, 1)
                model.roa_lambda.fill_(
                    min(max((epoch - cfg.roa_lambda_start_epoch) / ramp, 0.0), 1.0)
                )
            obs = _collect_rollout(env, model, buf, tracker, obs, cfg)
            last_values: torch.Tensor = model.value(
                obs["critic"], clip_obs=cfg.clip_obs
            )
            if use_cuda_events and rollout_end_event is not None:
                rollout_end_event.record()
            else:
                cpu_rollout_end = time.perf_counter()

            batch: RolloutBatch = buf.compute_gae(
                last_values,
                gamma=cfg.gamma,
                tau=cfg.tau,
                reward_scale=cfg.reward_scale,
                value_bootstrap=cfg.value_bootstrap,
                policy_version=epoch - 1,
            )
            upd_stats: dict[str, float] = ppo_update_step(
                model, actor_opt, critic_opt, batch, cfg, ddp=False, policy_lag=0
            )
            if (
                use_cuda_events
                and epoch_start_event is not None
                and rollout_end_event is not None
                and epoch_end_event is not None
            ):
                epoch_end_event.record()
                pending_events.append(
                    (epoch, epoch_start_event, rollout_end_event, epoch_end_event)
                )
            else:
                cpu_epoch_end = time.perf_counter()
                cpu_roll_ms: float = (cpu_rollout_end - cpu_epoch_start) * 1000.0
                cpu_upd_ms: float = (cpu_epoch_end - cpu_rollout_end) * 1000.0
                cpu_tot_ms: float = (cpu_epoch_end - cpu_epoch_start) * 1000.0
                if epoch >= start_epoch + 2 or cfg.max_epochs <= start_epoch + 2:
                    rollout_ms_acc += cpu_roll_ms
                    update_ms_acc += cpu_upd_ms
                    total_ms_acc += cpu_tot_ms
                    measured_epochs += 1

            should_log: bool = (
                epoch % cfg.log_interval == 0
                or epoch == cfg.max_epochs
                or epoch < start_epoch + 3
            )
            if should_log and use_cuda_events and pending_events:
                pending_events[-1][3].synchronize()
                win_roll: float = 0.0
                win_upd: float = 0.0
                win_tot: float = 0.0
                win_n: int = len(pending_events)
                for logged_epoch, start_event, roll_event, end_event in pending_events:
                    ep_roll_ms: float = float(start_event.elapsed_time(roll_event))
                    ep_upd_ms: float = float(roll_event.elapsed_time(end_event))
                    ep_tot_ms: float = float(start_event.elapsed_time(end_event))
                    win_roll += ep_roll_ms
                    win_upd += ep_upd_ms
                    win_tot += ep_tot_ms
                    if (
                        logged_epoch >= start_epoch + 2
                        or cfg.max_epochs <= start_epoch + 2
                    ):
                        rollout_ms_acc += ep_roll_ms
                        update_ms_acc += ep_upd_ms
                        total_ms_acc += ep_tot_ms
                        measured_epochs += 1
                pending_events.clear()
                roll_ms: float = win_roll / float(win_n)
                upd_ms: float = win_upd / float(win_n)
                tot_ms: float = win_tot / float(win_n)
            elif not use_cuda_events:
                roll_ms = (cpu_rollout_end - cpu_epoch_start) * 1000.0
                upd_ms = (cpu_epoch_end - cpu_rollout_end) * 1000.0
                tot_ms = (cpu_epoch_end - cpu_epoch_start) * 1000.0
            else:
                roll_ms = 0.0
                upd_ms = 0.0
                tot_ms = 0.0

            if epoch % cfg.log_interval == 0 or epoch == cfg.max_epochs:
                ep_stats: dict[str, float] = tracker.summary(flush=True)
                fps: float = steps_per_epoch / max(tot_ms / 1000.0, 1e-9)
                last_metrics = {
                    **upd_stats,
                    **ep_stats,
                    "fps": fps,
                    "rollout_ms": roll_ms,
                    "update_ms": upd_ms,
                    "total_ms": tot_ms,
                    "curriculum_level": float(
                        getattr(
                            getattr(env, "_swap_cycle", None), "curriculum_level", 0.0
                        )
                    ),
                    "init_rand_level": float(getattr(env, "_init_rand_level", 0.0)),
                    "adr_level": float(getattr(env, "_baoding_adr_level", 0.0)),
                }
                metric_str: str = (
                    _format_task_metric(cfg, ep_stats)
                    if cfg.task == "push_cube"
                    else (
                        f"ph={ep_stats['ema_phases']:.2f} "
                        f"cur={last_metrics['curriculum_level']:.0f} "
                        f"init={last_metrics['init_rand_level']:.2f} "
                        f"adr={last_metrics['adr_level']:.2f} "
                        f"fall={ep_stats['fall_rate']:.2f}"
                    )
                )
                if isinstance(env, MultiPairEnv):
                    last_metrics.update(env.pair_metrics())
                    last_metrics["roa_lambda"] = float(model.roa_lambda)
                    metric_str += (
                        f" lam={last_metrics['roa_lambda']:.2f}"
                        f" adapt={upd_stats['adapt_loss']:.4f} | pairs "
                        + " ".join(
                            f"{p}:ph={last_metrics[f'pair/{p}/ema_phases']:.2f}"
                            f"/cur={last_metrics[f'pair/{p}/curriculum_level']:.0f}"
                            for p in env.pairs
                        )
                    )
                print(
                    f"[sync ep {epoch:4d}/{cfg.max_epochs}] "
                    f"fps={fps:,.0f} (roll={roll_ms:.1f}ms upd={upd_ms:.1f}ms) "
                    f"ret={ep_stats['ep_return']:.2f} len={ep_stats['ep_len']:.1f} "
                    f"{metric_str} kl={upd_stats['approx_kl']:.4f} "
                    f"lr={upd_stats['lr']:.2e} sig={upd_stats['sigma_mean']:.3f}",
                    flush=True,
                )
                _log_tb(writer, last_metrics, epoch * steps_per_epoch)
                if wb_run is not None:
                    wb_run.log(last_metrics, step=epoch * steps_per_epoch)
            if cfg.save_interval > 0 and epoch % cfg.save_interval == 0:
                _save_checkpoint(out_dir, epoch, model, actor_opt, critic_opt, env=env)
    finally:
        env.close()
        writer.close()
        if wb_run is not None:
            wb_run.finish()

    n_meas: float = float(max(measured_epochs, 1))
    avg_tot_ms: float = total_ms_acc / n_meas
    last_metrics["avg_fps"] = steps_per_epoch / max(avg_tot_ms / 1000.0, 1e-9)
    last_metrics["avg_rollout_ms"] = rollout_ms_acc / n_meas
    last_metrics["avg_update_ms"] = update_ms_acc / n_meas
    last_metrics["avg_total_ms"] = avg_tot_ms
    return last_metrics


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        addr: tuple[str, int] = sock.getsockname()
        return int(addr[1])


def _ddp_worker(
    rank: int,
    world_size: int,
    port: int,
    cfg: PPOConfig,
    result_queue: Any,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    dev_str: str = f"cuda:{rank}"
    torch.manual_seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)
    env: DirectEnv
    model: AsymmetricActorCritic
    env, model = _build_env_and_model(cfg, device=dev_str, seed=cfg.seed + rank)

    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    for buf_t in model.buffers():
        dist.broadcast(buf_t.data, src=0)

    actor_opt: torch.optim.Adam
    critic_opt: torch.optim.Adam
    actor_opt, critic_opt = _build_optimizers(model, cfg)

    buf: RolloutBuffer = RolloutBuffer(
        horizon=cfg.horizon_length,
        num_envs=cfg.num_envs,
        actor_dim=model.actor_dim,
        critic_dim=model.critic_dim,
        action_dim=model.action_dim,
        device=dev_str,
    )
    tracker: _EpisodeTracker = _EpisodeTracker(cfg.num_envs, dev_str)
    out_dir: Path = Path(cfg.out_dir) / "ddp"
    wb_run: Any = (
        _init_wandb(cfg, total_envs=cfg.num_envs * world_size) if rank == 0 else None
    )
    writer: SummaryWriter | None = (
        SummaryWriter(log_dir=str(out_dir / "tb")) if rank == 0 else None
    )

    obs: dict[str, torch.Tensor]
    obs, _ = env.reset(seed=cfg.seed + rank)
    total_steps_per_epoch: int = cfg.num_envs * world_size * cfg.horizon_length

    rollout_ms_acc: float = 0.0
    update_ms_acc: float = 0.0
    total_ms_acc: float = 0.0
    measured_epochs: int = 0
    last_metrics: dict[str, float] = {}

    try:
        for epoch in range(1, cfg.max_epochs + 1):
            torch.cuda.synchronize(dev_str)
            t0: float = time.perf_counter()

            obs = _collect_rollout(env, model, buf, tracker, obs, cfg)
            last_values: torch.Tensor = model.value(
                obs["critic"], clip_obs=cfg.clip_obs
            )
            torch.cuda.synchronize(dev_str)
            t_roll: float = time.perf_counter()

            batch: RolloutBatch = buf.compute_gae(
                last_values,
                gamma=cfg.gamma,
                tau=cfg.tau,
                reward_scale=cfg.reward_scale,
                value_bootstrap=cfg.value_bootstrap,
                policy_version=epoch - 1,
            )
            upd_stats: dict[str, float] = ppo_update_step(
                model, actor_opt, critic_opt, batch, cfg, ddp=True, policy_lag=0
            )
            torch.cuda.synchronize(dev_str)
            t1: float = time.perf_counter()

            roll_ms: float = (t_roll - t0) * 1000.0
            upd_ms: float = (t1 - t_roll) * 1000.0
            tot_ms: float = (t1 - t0) * 1000.0
            if epoch > 2 or cfg.max_epochs <= 3:
                rollout_ms_acc += roll_ms
                update_ms_acc += upd_ms
                total_ms_acc += tot_ms
                measured_epochs += 1

            if rank == 0:
                ep_stats: dict[str, float] = tracker.summary()
                fps: float = total_steps_per_epoch / max(tot_ms / 1000.0, 1e-9)
                last_metrics = {
                    **upd_stats,
                    **ep_stats,
                    "fps": fps,
                    "rollout_ms": roll_ms,
                    "update_ms": upd_ms,
                    "total_ms": tot_ms,
                    "curriculum_level": float(
                        getattr(
                            getattr(env, "_swap_cycle", None), "curriculum_level", 0.0
                        )
                    ),
                }
                if epoch % cfg.log_interval == 0 or epoch == cfg.max_epochs:
                    metric_str: str = _format_task_metric(cfg, ep_stats)
                    print(
                        f"[ddp ep {epoch:4d}/{cfg.max_epochs}] "
                        f"fps={fps:,.0f} (roll={roll_ms:.1f}ms upd={upd_ms:.1f}ms) "
                        f"ret={ep_stats['ep_return']:.2f} len={ep_stats['ep_len']:.1f} "
                        f"{metric_str} kl={upd_stats['approx_kl']:.4f} lr={upd_stats['lr']:.2e}",
                        flush=True,
                    )
                    _log_tb(writer, last_metrics, epoch * total_steps_per_epoch)
                    if wb_run is not None:
                        wb_run.log(last_metrics, step=epoch * total_steps_per_epoch)
                if cfg.save_interval > 0 and epoch % cfg.save_interval == 0:
                    _save_checkpoint(out_dir, epoch, model, actor_opt, critic_opt)
    finally:
        env.close()
        if writer is not None:
            writer.close()
        if wb_run is not None:
            wb_run.finish()
        dist.destroy_process_group()

    if rank == 0:
        n_meas: float = float(max(measured_epochs, 1))
        avg_tot_ms: float = total_ms_acc / n_meas
        last_metrics["avg_fps"] = total_steps_per_epoch / max(avg_tot_ms / 1000.0, 1e-9)
        last_metrics["avg_rollout_ms"] = rollout_ms_acc / n_meas
        last_metrics["avg_update_ms"] = update_ms_acc / n_meas
        last_metrics["avg_total_ms"] = avg_tot_ms
        result_queue.put(last_metrics)


def train_ddp(cfg: PPOConfig) -> dict[str, float]:
    """2-GPU synchronous DDP PPO across cuda:0 and cuda:1."""
    world_size: int = 2
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"DDP mode requires {world_size} GPUs, found {torch.cuda.device_count()}"
        )
    port: int = _find_free_port()
    ctx: mp.SpawnContext = mp.get_context("spawn")  # type: ignore[assignment]
    result_queue: Any = ctx.Queue()
    mp.spawn(
        _ddp_worker,
        args=(world_size, port, cfg, result_queue),
        nprocs=world_size,
        join=True,
    )
    return dict(result_queue.get())


def _async_rollout_worker(
    cfg: PPOConfig,
    rollout_queue: Any,
    weight_queue: Any,
    learner_version: Any,
    stop_event: Any,
) -> None:
    """Dedicated Rollout Worker (runs on cfg.device, no gradients)."""
    dev_idx: int = int(cfg.device.split(":")[-1]) if ":" in cfg.device else 0
    torch.cuda.set_device(dev_idx)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)

    env: DirectEnv
    actor_copy: AsymmetricActorCritic
    env, actor_copy = _build_env_and_model(cfg, device=cfg.device, seed=cfg.seed)

    while not stop_event.is_set():
        try:
            init_ver: int
            init_payload: dict[str, torch.Tensor]
            init_ver, init_payload = weight_queue.get(timeout=0.5)
            actor_copy.load_actor_payload(init_payload)
            rollout_version: int = init_ver
            break
        except queue.Empty:
            continue
    else:
        env.close()
        return

    buf: RolloutBuffer = RolloutBuffer(
        horizon=cfg.horizon_length,
        num_envs=cfg.num_envs,
        actor_dim=actor_copy.actor_dim,
        critic_dim=actor_copy.critic_dim,
        action_dim=actor_copy.action_dim,
        device=cfg.device,
    )
    tracker: _EpisodeTracker = _EpisodeTracker(cfg.num_envs, cfg.device)
    obs: dict[str, torch.Tensor]
    obs, _ = env.reset(seed=cfg.seed)

    dummy_values: torch.Tensor = torch.zeros(
        cfg.num_envs, device=cfg.device, dtype=torch.float32
    )

    try:
        while not stop_event.is_set():
            while not stop_event.is_set():
                try:
                    new_ver: int
                    new_payload: dict[str, torch.Tensor]
                    if int(learner_version.value) > rollout_version:
                        new_ver, new_payload = weight_queue.get(timeout=0.05)
                    else:
                        new_ver, new_payload = weight_queue.get_nowait()
                    if new_ver > rollout_version:
                        actor_copy.load_actor_payload(new_payload)
                        rollout_version = new_ver
                except (queue.Empty, OSError, EOFError):
                    if (int(learner_version.value) - rollout_version) < cfg.max_lag:
                        break

            if stop_event.is_set():
                break

            obs = _collect_rollout(
                env,
                actor_copy,
                buf,
                tracker,
                obs,
                cfg,
                async_actor_only=True,
                dummy_values=dummy_values,
            )

            chunk: dict[str, Any] = pack_raw_chunk_to_cpu(
                buf,
                next_critic_obs=obs["critic"],
                policy_version=rollout_version,
                ep_stats=tracker.summary(),
            )
            while not stop_event.is_set():
                try:
                    rollout_queue.put(chunk, timeout=0.2)
                    break
                except queue.Full:
                    continue
    finally:
        rollout_queue.cancel_join_thread()
        weight_queue.cancel_join_thread()
        env.close()


def _async_learner_worker(
    cfg: PPOConfig,
    rollout_queue: Any,
    weight_queue: Any,
    learner_version: Any,
    stop_event: Any,
    result_queue: Any,
) -> None:
    """Dedicated Learner Worker (runs on cfg.learner_device, computes GAE + PPO)."""
    dev_idx: int = (
        int(cfg.learner_device.split(":")[-1]) if ":" in cfg.learner_device else 1
    )
    torch.cuda.set_device(dev_idx)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)

    a_dim: int
    c_dim: int
    act_dim: int
    a_dim, c_dim, act_dim = _task_dims(cfg)
    model: AsymmetricActorCritic = _build_model_from_cfg(
        a_dim, c_dim, act_dim, cfg, cfg.learner_device
    )
    actor_opt: torch.optim.Adam
    critic_opt: torch.optim.Adam
    actor_opt, critic_opt = _build_optimizers(model, cfg)

    weight_queue.put((0, model.export_actor_payload()))

    out_dir: Path = Path(cfg.out_dir) / "async"
    wb_run: Any = _init_wandb(cfg, total_envs=cfg.num_envs)
    writer: SummaryWriter = SummaryWriter(log_dir=str(out_dir / "tb"))
    steps_per_epoch: int = cfg.num_envs * cfg.horizon_length

    t_bench_start: float | None = None
    bench_epochs: int = 0
    lag_acc: float = 0.0
    learner_ms_acc: float = 0.0
    wait_ms_acc: float = 0.0
    last_metrics: dict[str, float] = {}

    try:
        for epoch in range(1, cfg.max_epochs + 1):
            t_wait0: float = time.perf_counter()
            raw_chunk: dict[str, Any] = rollout_queue.get()
            t_wait1: float = time.perf_counter()

            if epoch == 3 or (cfg.max_epochs <= 3 and epoch == 1):
                t_bench_start = t_wait1

            gpu_chunk: dict[str, Any] = unpack_raw_chunk_to_device(
                raw_chunk, cfg.learner_device
            )
            chunk_ver: int = int(gpu_chunk["policy_version"])
            cur_ver: int = int(learner_version.value)
            lag: int = max(0, cur_ver - chunk_ver)

            critic_obs: torch.Tensor = gpu_chunk["critic_obs"]
            t_len: int = int(critic_obs.shape[0])
            b_len: int = int(critic_obs.shape[1])
            values: torch.Tensor = model.value(
                critic_obs.reshape(t_len * b_len, -1), clip_obs=cfg.clip_obs
            ).reshape(t_len, b_len)
            last_values: torch.Tensor = model.value(
                gpu_chunk["next_critic_obs"], clip_obs=cfg.clip_obs
            )

            batch: RolloutBatch = compute_gae_from_tensors(
                actor_obs=gpu_chunk["actor_obs"],
                critic_obs=critic_obs,
                actions=gpu_chunk["actions"],
                log_probs=gpu_chunk["log_probs"],
                rewards=gpu_chunk["rewards"],
                dones=gpu_chunk["dones"],
                time_outs=gpu_chunk["time_outs"],
                values=values,
                last_values=last_values,
                mus=gpu_chunk["mus"],
                sigmas=gpu_chunk["sigmas"],
                gamma=cfg.gamma,
                tau=cfg.tau,
                reward_scale=cfg.reward_scale,
                value_bootstrap=cfg.value_bootstrap,
                policy_version=chunk_ver,
            )

            upd_stats: dict[str, float] = ppo_update_step(
                model,
                actor_opt,
                critic_opt,
                batch,
                cfg,
                ddp=False,
                policy_lag=lag,
            )
            torch.cuda.synchronize(cfg.learner_device)
            t_upd_end: float = time.perf_counter()

            new_ver: int = cur_ver + 1
            payload: dict[str, torch.Tensor] = model.export_actor_payload()
            while True:
                try:
                    weight_queue.get_nowait()
                except (queue.Empty, OSError, EOFError):
                    break
            weight_queue.put((new_ver, payload))
            learner_version.value = new_ver

            wait_ms: float = (t_wait1 - t_wait0) * 1000.0
            learn_ms: float = (t_upd_end - t_wait1) * 1000.0
            if epoch > 2 or cfg.max_epochs <= 3:
                wait_ms_acc += wait_ms
                learner_ms_acc += learn_ms
                lag_acc += float(lag)
                bench_epochs += 1

            ep_stats: dict[str, float] = gpu_chunk["ep_stats"]
            elapsed_bench: float = (
                max(t_upd_end - t_bench_start, 1e-9)
                if t_bench_start is not None
                else max(t_upd_end - t_wait0, 1e-9)
            )
            agg_fps: float = (
                (max(bench_epochs, 1) * steps_per_epoch) / elapsed_bench
                if t_bench_start is not None
                else steps_per_epoch / max((wait_ms + learn_ms) / 1000.0, 1e-9)
            )
            last_metrics = {
                **upd_stats,
                **ep_stats,
                "fps": agg_fps,
                "wait_ms": wait_ms,
                "learner_ms": learn_ms,
            }
            if epoch % cfg.log_interval == 0 or epoch == cfg.max_epochs:
                metric_str: str = _format_task_metric(cfg, ep_stats)
                print(
                    f"[async ep {epoch:4d}/{cfg.max_epochs}] "
                    f"fps={agg_fps:,.0f} (wait={wait_ms:.1f}ms learn={learn_ms:.1f}ms lag={lag}) "
                    f"ret={ep_stats['ep_return']:.2f} len={ep_stats['ep_len']:.1f} "
                    f"{metric_str} kl={upd_stats['approx_kl']:.4f} lr={upd_stats['lr']:.2e}",
                    flush=True,
                )
                _log_tb(writer, last_metrics, epoch * steps_per_epoch)
                if wb_run is not None:
                    wb_run.log(last_metrics, step=epoch * steps_per_epoch)
            if cfg.save_interval > 0 and epoch % cfg.save_interval == 0:
                _save_checkpoint(out_dir, epoch, model, actor_opt, critic_opt)
    finally:
        stop_event.set()
        writer.close()
        rollout_queue.cancel_join_thread()
        weight_queue.cancel_join_thread()
        while True:
            try:
                rollout_queue.get_nowait()
            except (queue.Empty, OSError, EOFError):
                break
        if wb_run is not None:
            wb_run.finish()

    n_b: float = float(max(bench_epochs, 1))
    last_metrics["avg_fps"] = last_metrics.get("fps", 0.0)
    last_metrics["avg_wait_ms"] = wait_ms_acc / n_b
    last_metrics["avg_learner_ms"] = learner_ms_acc / n_b
    last_metrics["avg_policy_lag"] = lag_acc / n_b
    result_queue.put(last_metrics)


def train_async(cfg: PPOConfig) -> dict[str, float]:
    """RLinf-style Decoupled Async PPO (Rollout on cfg.device, Learner on cfg.learner_device)."""
    if torch.cuda.device_count() < 2 and cfg.device != cfg.learner_device:
        raise RuntimeError(
            f"Async mode configured with {cfg.device} + {cfg.learner_device}, "
            f"found {torch.cuda.device_count()} GPUs"
        )
    ctx: Any = mp.get_context("spawn")
    rollout_queue: Any = ctx.Queue(maxsize=max(1, int(cfg.queue_size)))
    weight_queue: Any = ctx.Queue(maxsize=4)
    learner_version: Any = ctx.Value("i", 0)
    stop_event: Any = ctx.Event()
    result_queue: Any = ctx.Queue()

    learner_proc: Any = ctx.Process(
        target=_async_learner_worker,
        args=(
            cfg,
            rollout_queue,
            weight_queue,
            learner_version,
            stop_event,
            result_queue,
        ),
    )
    rollout_proc: Any = ctx.Process(
        target=_async_rollout_worker,
        args=(
            cfg,
            rollout_queue,
            weight_queue,
            learner_version,
            stop_event,
        ),
    )
    learner_proc.start()
    rollout_proc.start()
    try:
        learner_proc.join()
        stop_event.set()
        rollout_proc.join(timeout=10.0)
        if rollout_proc.is_alive():
            rollout_proc.terminate()
            rollout_proc.join()
    finally:
        if learner_proc.is_alive():
            learner_proc.terminate()
        if rollout_proc.is_alive():
            rollout_proc.terminate()

    if learner_proc.exitcode != 0:
        raise RuntimeError(f"Async learner exited with code {learner_proc.exitcode}")
    return dict(result_queue.get())


@torch.no_grad()
def _sync_actor_in_vram(
    dst: AsymmetricActorCritic, src: AsymmetricActorCritic
) -> None:
    """Copy actor weights and running obs stats directly inside GPU VRAM."""
    for p_dst, p_src in zip(dst.actor_mlp.parameters(), src.actor_mlp.parameters()):
        p_dst.copy_(p_src)
    for p_dst, p_src in zip(dst.actor_mu.parameters(), src.actor_mu.parameters()):
        p_dst.copy_(p_src)
    dst.log_std.copy_(src.log_std)
    for b_dst, b_src in zip(dst.actor_rms.buffers(), src.actor_rms.buffers()):
        b_dst.copy_(b_src)


def train_single_gpu_async(cfg: PPOConfig) -> dict[str, float]:
    """Experimental single-GPU double-buffered 2-stream async PPO (lag=1).

    Note: on RTX 4090 with 8192 envs and fast reset/ADR, mjwarp already keeps
    SM utilization at ~87-90%, so overlapping PPO updates yields minimal gain at
    adr=1.0 while lag=1 staleness hurts adaptive-LR stability. Prefer `sync`.
    """
    dev: torch.device = torch.device(cfg.device)
    if dev.type != "cuda":
        raise RuntimeError(f"single_gpu_async requires a CUDA device, got {cfg.device}")
    torch.cuda.set_device(dev)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)

    # Both streams must be explicit non-default streams so legacy stream 0 does
    # not implicitly serialize CUDA kernels; wp.ScopedStream keeps mjwarp CUDA
    # graph launches ordered with PyTorch ops on rollout_stream.
    wp.init()
    rollout_stream: torch.cuda.Stream = torch.cuda.Stream(device=dev)
    update_stream: torch.cuda.Stream = torch.cuda.Stream(device=dev)
    wp_rollout_stream: Any = wp.stream_from_torch(rollout_stream)

    env: DirectEnv
    model: AsymmetricActorCritic
    with torch.cuda.stream(rollout_stream), wp.ScopedStream(wp_rollout_stream):
        env, model = _build_env_and_model(cfg, device=cfg.device, seed=cfg.seed)
        rollout_actor: AsymmetricActorCritic = _build_model_from_cfg(
            model.actor_dim, model.critic_dim, model.action_dim, cfg, cfg.device
        )
        _sync_actor_in_vram(rollout_actor, model)
        obs: dict[str, torch.Tensor]
        obs, _ = env.reset(seed=cfg.seed)

    actor_opt: torch.optim.Adam
    critic_opt: torch.optim.Adam
    actor_opt, critic_opt = _build_optimizers(model, cfg)

    bufs: list[RolloutBuffer] = [
        RolloutBuffer(
            horizon=cfg.horizon_length,
            num_envs=cfg.num_envs,
            actor_dim=model.actor_dim,
            critic_dim=model.critic_dim,
            action_dim=model.action_dim,
            device=cfg.device,
        ),
        RolloutBuffer(
            horizon=cfg.horizon_length,
            num_envs=cfg.num_envs,
            actor_dim=model.actor_dim,
            critic_dim=model.critic_dim,
            action_dim=model.action_dim,
            device=cfg.device,
        ),
    ]
    next_critic_bufs: list[torch.Tensor] = [
        torch.zeros((cfg.num_envs, model.critic_dim), device=dev, dtype=torch.float32),
        torch.zeros((cfg.num_envs, model.critic_dim), device=dev, dtype=torch.float32),
    ]
    dummy_values: torch.Tensor = torch.zeros(
        cfg.num_envs, device=dev, dtype=torch.float32
    )
    tracker: _EpisodeTracker = _EpisodeTracker(cfg.num_envs, dev)
    out_dir: Path = Path(cfg.out_dir) / "single_gpu_async"
    wb_run: Any = _init_wandb(cfg, total_envs=cfg.num_envs)
    writer: SummaryWriter = SummaryWriter(log_dir=str(out_dir / "tb"))

    steps_per_epoch: int = cfg.num_envs * cfg.horizon_length
    roll_done_ev: list[torch.cuda.Event] = [
        torch.cuda.Event(enable_timing=False),
        torch.cuda.Event(enable_timing=False),
    ]
    upd_done_ev: torch.cuda.Event = torch.cuda.Event(enable_timing=False)
    copy_done_ev: torch.cuda.Event = torch.cuda.Event(enable_timing=False)

    def _run_update(
        slot: int, version_idx: int, lag: int
    ) -> tuple[dict[str, float], float]:
        update_start_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        update_end_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(update_stream):
            update_stream.wait_event(roll_done_ev[slot])
            update_start_event.record(update_stream)
            buf_slot: RolloutBuffer = bufs[slot]
            horizon: int = buf_slot.horizon
            num_envs: int = buf_slot.num_envs
            values: torch.Tensor = model.value(
                buf_slot.critic_obs.reshape(horizon * num_envs, -1),
                clip_obs=cfg.clip_obs,
            ).reshape(horizon, num_envs)
            last_values: torch.Tensor = model.value(
                next_critic_bufs[slot], clip_obs=cfg.clip_obs
            )
            batch: RolloutBatch = compute_gae_from_tensors(
                actor_obs=buf_slot.actor_obs,
                critic_obs=buf_slot.critic_obs,
                actions=buf_slot.actions,
                log_probs=buf_slot.log_probs,
                rewards=buf_slot.rewards,
                dones=buf_slot.dones,
                time_outs=buf_slot.time_outs,
                values=values,
                last_values=last_values,
                mus=buf_slot.mus,
                sigmas=buf_slot.sigmas,
                gamma=cfg.gamma,
                tau=cfg.tau,
                reward_scale=cfg.reward_scale,
                value_bootstrap=cfg.value_bootstrap,
                policy_version=version_idx,
            )
            stats: dict[str, float] = ppo_update_step(
                model,
                actor_opt,
                critic_opt,
                batch,
                cfg,
                ddp=False,
                policy_lag=lag,
            )
            update_end_event.record(update_stream)
            upd_done_ev.record(update_stream)
        update_end_event.synchronize()
        return stats, float(update_start_event.elapsed_time(update_end_event))

    rollout_ms_acc: float = 0.0
    update_ms_acc: float = 0.0
    total_ms_acc: float = 0.0
    measured_epochs: int = 0
    last_metrics: dict[str, float] = {}
    t_bench_start: float | None = None
    upd_stats: dict[str, float] = {}

    try:
        # Epoch 1 initial rollout into slot 0 (policy v0, lag=0).
        rollout_stream.synchronize()
        init_rollout_start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        init_rollout_end: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(rollout_stream), wp.ScopedStream(wp_rollout_stream):
            init_rollout_start.record(rollout_stream)
            obs = _collect_rollout(
                env,
                rollout_actor,
                bufs[0],
                tracker,
                obs,
                cfg,
                async_actor_only=True,
                dummy_values=dummy_values,
            )
            next_critic_bufs[0].copy_(obs["critic"])
            init_rollout_end.record(rollout_stream)
            roll_done_ev[0].record(rollout_stream)
        rollout_stream.synchronize()
        prev_roll_ms: float = float(init_rollout_start.elapsed_time(init_rollout_end))

        for epoch in range(2, cfg.max_epochs + 1):
            cur_slot: int = (epoch - 1) % 2
            prev_slot: int = (epoch - 2) % 2
            t_ep0: float = time.perf_counter()
            if epoch == 3 or (cfg.max_epochs <= 3 and epoch == 2):
                t_bench_start = t_ep0

            # 1) Queue rollout on rollout_stream FIRST so physics runs concurrently with update_stream.
            rollout_start_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
            rollout_end_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(rollout_stream), wp.ScopedStream(wp_rollout_stream):
                rollout_start_event.record(rollout_stream)
                obs = _collect_rollout(
                    env,
                    rollout_actor,
                    bufs[cur_slot],
                    tracker,
                    obs,
                    cfg,
                    async_actor_only=True,
                    dummy_values=dummy_values,
                )
                next_critic_bufs[cur_slot].copy_(obs["critic"])
                rollout_end_event.record(rollout_stream)
                roll_done_ev[cur_slot].record(rollout_stream)

            # 2) Run PPO update on prev_slot on update_stream while GPU executes rollout_stream.
            lag: int = 0 if epoch == 2 else 1
            upd_ms: float
            upd_stats, upd_ms = _run_update(prev_slot, epoch - 2, lag)

            # 3) Barrier: wait for both streams before copying model -> rollout_actor in-VRAM.
            rollout_stream.wait_event(upd_done_ev)
            with torch.cuda.stream(rollout_stream):
                _sync_actor_in_vram(rollout_actor, model)
                copy_done_ev.record(rollout_stream)
            update_stream.wait_event(copy_done_ev)
            rollout_stream.synchronize()
            t_ep1: float = time.perf_counter()

            roll_ms: float = float(rollout_start_event.elapsed_time(rollout_end_event))
            tot_ms: float = (t_ep1 - t_ep0) * 1000.0
            if epoch > 2 or cfg.max_epochs <= 3:
                rollout_ms_acc += roll_ms
                update_ms_acc += upd_ms
                total_ms_acc += tot_ms
                measured_epochs += 1

            completed_ep: int = epoch - 1
            if completed_ep % cfg.log_interval == 0:
                ep_stats: dict[str, float] = tracker.summary(flush=True)
                fps: float = steps_per_epoch / max(tot_ms / 1000.0, 1e-9)
                last_metrics = {
                    **upd_stats,
                    **ep_stats,
                    "fps": fps,
                    "rollout_ms": roll_ms,
                    "update_ms": upd_ms,
                    "total_ms": tot_ms,
                    "curriculum_level": float(
                        getattr(
                            getattr(env, "_swap_cycle", None), "curriculum_level", 0.0
                        )
                    ),
                    "init_rand_level": float(getattr(env, "_init_rand_level", 0.0)),
                    "adr_level": float(getattr(env, "_baoding_adr_level", 0.0)),
                }
                metric_str: str = (
                    _format_task_metric(cfg, ep_stats)
                    if cfg.task == "push_cube"
                    else (
                        f"ph={ep_stats['ema_phases']:.2f} "
                        f"cur={last_metrics['curriculum_level']:.0f} "
                        f"init={last_metrics['init_rand_level']:.2f} "
                        f"adr={last_metrics['adr_level']:.2f} "
                        f"fall={ep_stats['fall_rate']:.2f}"
                    )
                )
                print(
                    f"[1gpu_async ep {completed_ep:4d}/{cfg.max_epochs}] "
                    f"fps={fps:,.0f} (roll={roll_ms:.1f}ms upd={upd_ms:.1f}ms wall={tot_ms:.1f}ms lag={lag}) "
                    f"ret={ep_stats['ep_return']:.2f} len={ep_stats['ep_len']:.1f} "
                    f"{metric_str} kl={upd_stats['approx_kl']:.4f} "
                    f"lr={upd_stats['lr']:.2e} sig={upd_stats['sigma_mean']:.3f}",
                    flush=True,
                )
                _log_tb(writer, last_metrics, completed_ep * steps_per_epoch)
                if wb_run is not None:
                    wb_run.log(last_metrics, step=completed_ep * steps_per_epoch)
            if cfg.save_interval > 0 and completed_ep % cfg.save_interval == 0:
                _save_checkpoint(out_dir, completed_ep, model, actor_opt, critic_opt)

        # Final update on the last collected buffer.
        last_slot: int = (cfg.max_epochs - 1) % 2
        last_lag: int = 0 if cfg.max_epochs == 1 else 1
        last_upd_ms: float
        upd_stats, last_upd_ms = _run_update(last_slot, cfg.max_epochs - 1, last_lag)
        update_stream.synchronize()
        ep_stats = tracker.summary(flush=True)
        n_meas: float = float(max(measured_epochs, 1))
        avg_tot_ms: float = (
            total_ms_acc / n_meas
            if measured_epochs > 0
            else prev_roll_ms + last_upd_ms
        )
        avg_fps: float = (
            (measured_epochs * steps_per_epoch)
            / max(time.perf_counter() - t_bench_start, 1e-9)
            if t_bench_start is not None and measured_epochs > 0
            else steps_per_epoch / max(avg_tot_ms / 1000.0, 1e-9)
        )
        last_metrics = {
            **upd_stats,
            **ep_stats,
            "fps": avg_fps,
            "avg_fps": steps_per_epoch / max(avg_tot_ms / 1000.0, 1e-9),
            "avg_rollout_ms": rollout_ms_acc / n_meas if measured_epochs > 0 else prev_roll_ms,
            "avg_update_ms": update_ms_acc / n_meas if measured_epochs > 0 else last_upd_ms,
            "avg_total_ms": avg_tot_ms,
            "curriculum_level": float(
                getattr(getattr(env, "_swap_cycle", None), "curriculum_level", 0.0)
            ),
            "init_rand_level": float(getattr(env, "_init_rand_level", 0.0)),
            "adr_level": float(getattr(env, "_baoding_adr_level", 0.0)),
        }
        print(
            f"[1gpu_async ep {cfg.max_epochs:4d}/{cfg.max_epochs}] "
            f"avg_fps={last_metrics['avg_fps']:,.0f} "
            f"(roll={last_metrics['avg_rollout_ms']:.1f}ms "
            f"upd={last_metrics['avg_update_ms']:.1f}ms "
            f"wall={last_metrics['avg_total_ms']:.1f}ms) "
            f"ret={ep_stats['ep_return']:.2f} len={ep_stats['ep_len']:.1f} "
            f"ph={ep_stats['ema_phases']:.2f} cur={last_metrics['curriculum_level']:.0f} "
            f"init={last_metrics['init_rand_level']:.2f} adr={last_metrics['adr_level']:.2f} "
            f"kl={upd_stats['approx_kl']:.4f} lr={upd_stats['lr']:.2e} "
            f"sig={upd_stats['sigma_mean']:.3f}",
            flush=True,
        )
        _log_tb(writer, last_metrics, cfg.max_epochs * steps_per_epoch)
        if cfg.save_interval > 0 and cfg.max_epochs % cfg.save_interval == 0:
            _save_checkpoint(out_dir, cfg.max_epochs, model, actor_opt, critic_opt)
    finally:
        rollout_stream.synchronize()
        update_stream.synchronize()
        env.close()
        writer.close()
        if wb_run is not None:
            wb_run.finish()
    return last_metrics


def run_ppo(cfg: PPOConfig) -> dict[str, float]:
    """Dispatch training to ``sync``, ``ddp``, ``async``, or ``single_gpu_async`` mode."""
    if cfg.task == "rotate_pair":
        # Multi-pair envs share one env recipe (checked in MultiPairEnv); hash the first.
        object_type: str
        object_pair: tuple[str, str] | None
        object_type, object_pair = (
            parse_pair(cfg.pairs[0]) if cfg.pairs else (cfg.object_type, cfg.object_pair)
        )
        direct_env_cfg: Any = make_rotate_pair_direct_cfg(
            object_type=object_type,
            object_pair=object_pair,
            num_envs=cfg.num_envs,
            play=False,
            seed=cfg.seed,
        )
        _apply_adr_overrides_to_cfgs([direct_env_cfg], cfg)
        payload: dict[str, Any] = recipe_payload(cfg, direct_env_cfg)
        if cfg.resume is not None:
            # Checkpoints live in <run>/<mode>/ckpt_ep_*.pt.
            stamp_recipe(Path(cfg.resume).parents[1], payload, create=False)
        digest: str = stamp_recipe(Path(cfg.out_dir), payload)
        print(f"[DirectPPO] recipe={digest}", flush=True)
    if cfg.mode == "sync":
        return train_sync(cfg)
    if cfg.mode == "ddp":
        return train_ddp(cfg)
    if cfg.mode == "async":
        return train_async(cfg)
    if cfg.mode == "single_gpu_async":
        return train_single_gpu_async(cfg)
    raise ValueError(f"Unsupported PPO mode: {cfg.mode!r}")


# =============================================================================
# 6. CLI Entrypoint (python src/rotate_any_things/rl/ppo.py or python -m ...)
# =============================================================================


def main() -> None:
    """Parse CLI config via tyro and run PPO training."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cfg: PPOConfig = tyro.cli(PPOConfig)
    summary: dict[str, float] = run_ppo(cfg)
    print(f"[PPO done | mode={cfg.mode}] summary={summary}", flush=True)


if __name__ == "__main__":
    main()
