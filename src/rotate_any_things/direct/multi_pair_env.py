"""Several object pairs trained by one policy: one unchanged serial env per pair, batched.

Each pair keeps its own ``RotatePairDirectEnv`` (same recipe as serial training, its own
curriculum/ADR state), with an equal share of the environments. Observations are extended
for single-stage Regularized Online Adaptation (Fu et al., CoRL 2022):

    actor  = [base actor obs (187) | proprio history (hist_len x 62) | object descriptor (8)]
    critic = [base critic obs (201) | object descriptor (8)]

The history is built only from the newest frame of the base actor observation, so a policy
can rebuild it at evaluation time from the 187-dim observation alone.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.direct.rotate_pair_env import (
    RotatePairDirectEnv,
    RotatePairDirectEnvCfg,
    make_rotate_pair_direct_cfg,
)
from rotate_any_things.recipe import recipe_hash, recipe_payload

BASE_ACTOR_DIM: int = 187
BASE_CRITIC_DIM: int = 201
DESCRIPTOR_DIM: int = 8
# Newest frame of the base actor obs: joints [48:72], object poses [108:126], action [166:186].
FRAME_SLICES: tuple[slice, ...] = (slice(48, 72), slice(108, 126), slice(166, 186))
FRAME_DIM: int = 62
BAODING_MASS: float = 0.14


def parse_pair(spec: str) -> tuple[str, tuple[str, str] | None]:
    """``baoding`` -> baoding balls, ``cube`` -> (cube, cube), ``cylinder+cube`` -> mixed."""
    if spec == "baoding":
        return "baoding", None
    names: list[str] = spec.split("+")
    if len(names) == 1:
        return spec, (spec, spec)
    if len(names) != 2:
        raise ValueError(f"Pair spec must be 'a' or 'a+b', got {spec!r}")
    return spec, (names[0], names[1])


def history_frame(actor_obs: torch.Tensor) -> torch.Tensor:
    return torch.cat([actor_obs[:, s] for s in FRAME_SLICES], dim=-1)


def object_descriptor(env: RotatePairDirectEnv) -> torch.Tensor:
    """Scaled half extents of both objects and their masses, normalized by the baoding ball."""
    extents: tuple[tuple[float, ...], ...]
    if env.cfg.pair_extents is not None:
        extents = env.cfg.pair_extents
    elif env.cfg.object_type == "baoding":
        extents = ((BAODING_BALL_RADIUS,) * 3,) * 2
    else:
        raise ValueError(f"No geometry descriptor for object_type={env.cfg.object_type!r}")
    masses: list[float] = [
        float(env.sim.mj_model.body_mass[obj.indexing.root_body_id])
        for obj in (env._obj1, env._obj2)
    ]
    values: list[float] = [v / BAODING_BALL_RADIUS for ext in extents for v in ext] + [
        m / BAODING_MASS for m in masses
    ]
    return torch.tensor(values, device=env.device, dtype=torch.float32)


class MultiPairEnv:
    """Batch ``len(pairs)`` serial pair envs into one ``num_envs`` env for a single policy."""

    def __init__(
        self,
        pairs: tuple[str, ...],
        *,
        num_envs: int,
        device: str,
        seed: int | None,
        hist_len: int,
        play: bool = False,
    ) -> None:
        if num_envs % len(pairs) != 0:
            raise ValueError(
                f"num_envs={num_envs} must split evenly over {len(pairs)} pairs "
                "(every pair gets the same number of environments)"
            )
        per_pair: int = num_envs // len(pairs)
        cfgs: list[RotatePairDirectEnvCfg] = []
        spec: str
        for spec in pairs:
            object_type: str
            object_pair: tuple[str, str] | None
            object_type, object_pair = parse_pair(spec)
            cfgs.append(
                make_rotate_pair_direct_cfg(
                    object_type=object_type,
                    object_pair=object_pair,
                    num_envs=per_pair,
                    play=play,
                    seed=seed,
                )
            )
        recipes: set[str] = {recipe_hash(recipe_payload({}, cfg)) for cfg in cfgs}
        if len(recipes) != 1:
            raise ValueError(f"Pairs {pairs} do not share one env recipe: {recipes}")

        self.pairs: tuple[str, ...] = tuple(pairs)
        self.envs: list[RotatePairDirectEnv] = [
            RotatePairDirectEnv(cfg=cfg, device=device) for cfg in cfgs
        ]
        self.num_envs: int = num_envs
        self.per_pair: int = per_pair
        self.device: str = device
        self.hist_len: int = hist_len
        self.cfg: RotatePairDirectEnvCfg = cfgs[0]
        self.step_dt: float = self.envs[0].step_dt
        self.single_action_space: Any = self.envs[0].single_action_space
        self.descriptor: torch.Tensor = torch.cat(
            [object_descriptor(env).expand(per_pair, DESCRIPTOR_DIM) for env in self.envs]
        )
        self.actor_dim: int = BASE_ACTOR_DIM + hist_len * FRAME_DIM + DESCRIPTOR_DIM
        self.critic_dim: int = BASE_CRITIC_DIM + DESCRIPTOR_DIM
        self.single_observation_space: SimpleNamespace = SimpleNamespace(
            spaces={
                "actor": SimpleNamespace(shape=(self.actor_dim,)),
                "critic": SimpleNamespace(shape=(self.critic_dim,)),
            }
        )
        self.roa_layout: dict[str, int] = {
            "base_actor_dim": BASE_ACTOR_DIM,
            "hist_len": hist_len,
            "frame_dim": FRAME_DIM,
            "priv_dim": DESCRIPTOR_DIM,
        }
        self._history: torch.Tensor = torch.zeros(
            (num_envs, hist_len, FRAME_DIM), device=device, dtype=torch.float32
        )
        self.extras: dict[str, Any] = {}

    def _observe(
        self, parts: list[dict[str, torch.Tensor]], fresh: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        actor: torch.Tensor = torch.cat([p["actor"] for p in parts])
        critic: torch.Tensor = torch.cat([p["critic"] for p in parts])
        frame: torch.Tensor = history_frame(actor)
        self._history = torch.cat([self._history[:, 1:], frame[:, None]], dim=1)
        self._history[fresh] = frame[fresh, None].expand(-1, self.hist_len, -1)
        return {
            "actor": torch.cat([actor, self._history.flatten(1), self.descriptor], dim=-1),
            "critic": torch.cat([critic, self.descriptor], dim=-1),
        }

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        parts: list[dict[str, torch.Tensor]] = [env.reset(seed=seed)[0] for env in self.envs]
        fresh: torch.Tensor = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        return self._observe(parts, fresh), self.extras

    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        outs: list[tuple[Any, ...]] = [
            env.step(chunk) for env, chunk in zip(self.envs, actions.split(self.per_pair))
        ]
        reward: torch.Tensor = torch.cat([o[1] for o in outs])
        terminated: torch.Tensor = torch.cat([o[2] for o in outs])
        truncated: torch.Tensor = torch.cat([o[3] for o in outs])
        self.extras = {
            "eval": {"objects_fell": torch.cat([o[4]["eval"]["objects_fell"] for o in outs])}
        }
        obs: dict[str, torch.Tensor] = self._observe([o[0] for o in outs], terminated | truncated)
        return obs, reward, terminated, truncated, self.extras

    @property
    def _swap_cycle(self) -> SimpleNamespace:
        cycles: list[Any] = [env._swap_cycle for env in self.envs]
        return SimpleNamespace(
            ema_phases=sum(float(c.ema_phases) for c in cycles) / len(cycles),
            curriculum_level=sum(float(c.curriculum_level) for c in cycles) / len(cycles),
        )

    @property
    def _init_rand_level(self) -> float:
        return sum(float(env._init_rand_level) for env in self.envs) / len(self.envs)

    @property
    def _baoding_adr_level(self) -> float:
        return sum(float(env._baoding_adr_level) for env in self.envs) / len(self.envs)

    def pair_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        spec: str
        env: RotatePairDirectEnv
        for spec, env in zip(self.pairs, self.envs):
            out[f"pair/{spec}/ema_phases"] = float(env._swap_cycle.ema_phases)
            out[f"pair/{spec}/curriculum_level"] = float(env._swap_cycle.curriculum_level)
            out[f"pair/{spec}/init_rand_level"] = float(env._init_rand_level)
            out[f"pair/{spec}/adr_level"] = float(env._baoding_adr_level)
        return out

    def close(self) -> None:
        env: RotatePairDirectEnv
        for env in self.envs:
            env.close()
