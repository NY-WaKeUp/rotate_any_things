"""Build a RotateAnyThings env — the only place that knows how.

Every probe script in ``/tmp`` (23 of them at the time of writing) re-derives this bootstrap
by hand, and every one of them re-learns the same facts the hard way. Import this module
instead of copying the block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover - types only, keeps `import warp` out of the import path
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg

# Registered by ``import rotate_any_things`` (see ``tasks/rotate_multi/__init__.py``). Listing
# them here means a typo fails with the valid set instead of a KeyError from deep inside mjlab.
TASKS: Final[tuple[str, ...]] = (
    "RotateAnyThings-ShadowHand-Baoding-v0",
    "RotateAnyThings-ShadowHand-CylinderPair-v0",
    "RotateAnyThings-ShadowHand-CubePair-v0",
    "RotateAnyThings-ShadowHand-BottlePair-v0",
    "RotateAnyThings-ShadowHand-CylCubePair-v0",
    "RotateAnyThings-ShadowHand-StrawberryPair-v0",
    "RotateAnyThings-ShadowHand-PearPair-v0",
    "RotateAnyThings-ShadowHand-PyramidPair-v0",
    "RotateAnyThings-ShadowHand-PairCustom-v0",
)

DEFAULT_TASK: Final[str] = TASKS[0]
# Training owns ``cuda:0``; diagnostics belong on ``cuda:1`` (see README "开发探针").
DEFAULT_DEVICE: Final[str] = "cuda:0"


class UnknownTaskError(ValueError):
    """Raised for a task id that this project never registered."""


def check_task(task: str) -> str:
    """Return ``task`` unchanged, or raise :class:`UnknownTaskError` listing the valid ids."""
    if task not in TASKS:
        raise UnknownTaskError(
            "未知任务 %r；可用：%s" % (task, ", ".join(TASKS))
        )
    return task


def env_cfg_for(task: str, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Load the task's env config without building anything.

    Use this when you need to inspect the config (reward terms, dims, ``num_envs``) before
    paying for a build. mjlab is imported inside the function so that pure-function users
    (and their tests) never pull in ``warp``.
    """
    check_task(task)
    from mjlab.tasks.registry import load_env_cfg

    return load_env_cfg(task, play=play)


def make_env(
    task: str = DEFAULT_TASK,
    num_envs: int = 1,
    device: str = DEFAULT_DEVICE,
    seed: int | None = None,
    play: bool = False,
) -> ManagerBasedRlEnv:
    """Build a ready-to-step env for ``task``.

    那个引导段原本要手写四行（`import rotate_any_things`、`load_env_cfg`、
    `cfg.scene.num_envs=`、`ManagerBasedRlEnv(...)`），这里一次做完。以下事实是踩坑换来的，
    不要再重新发现一遍：

    1. **`gym.make` 不可用。** mjlab 的 env 不是 Gym API 环境；必须先 ``import
       rotate_any_things`` 触发 ``register_mjlab_task``，再 ``load_env_cfg`` +
       ``ManagerBasedRlEnv(cfg=..., device=...)``。
    2. **`env.step(actions)` 返回 5 元组**（``obs, rewards, terminated, truncated, extras``），
       不是 4 元组。
    3. **per-term 奖励值只在 ``env.reward_manager._step_reward``**（``[B, n_terms]``），术语名在
       ``env.reward_manager.active_terms``。那里的值已经是 ``compute()`` 输出的
       ``value * weight * scale``；本任务的 ``scale_rewards_by_dt=False``，不要再按 dt 折算。
    4. **`find_joints("RFJ3")` 要通配前缀**（``".*RFJ3"``），否则匹配不到。
    5. **`import mujoco`/`warp` 有宿主级崩溃概率**（约 1/3，SIGSEGV 139 或 warp codegen 异常），
       与本项目代码无关。探针请包一层重试，别把它当成代码 bug 去 debug。
    6. **`make_env` 只负责"造"，不 reset。** 直接 `env.step()` 会跑在未初始化的状态上：物体还在
       XML 默认位姿（掌心盒外），于是第一步就吃满 `fall_penalty` 并 terminated —— 这不是训练问题，
       是漏了 `env.reset()`（返回 `(obs, extras)` 两元组，414 行的 wrapper 里也是这么用的）。

    Args:
        task: one of :data:`TASKS`.
        num_envs: number of parallel envs to build.
        device: torch device string, e.g. ``"cuda:0"`` or ``"cpu"``.
        seed: optional; when given, seeds torch before the build so reset sampling is repeatable.
        play: build the play variant of the cfg (no randomisation/curriculum for eval).

    Returns:
        A ``ManagerBasedRlEnv``; it carries its own ``cfg``, so callers that do not need the
        config in advance never have to unpack a tuple. It is **not** reset — call
        ``env.reset()`` (returns ``(obs, extras)``) before stepping.
    """
    check_task(task)
    cfg = env_cfg_for(task, play=play)
    cfg.scene.num_envs = num_envs
    if seed is not None:
        import torch

        torch.manual_seed(seed)
    from mjlab.envs import ManagerBasedRlEnv

    return ManagerBasedRlEnv(cfg=cfg, device=device)
