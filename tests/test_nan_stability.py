"""验证 NaN 稳定性护栏：注入了 NaN 的 env 会被 nan_term 终止，观测不会再带 NaN。

配置检查始终跑；运行时检查需要在 GPU 上建 env，用 RAT_SKIP_ENV=1 可跳过
（宿主级 warp 崩溃会偶发，外面套重试）。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TASKS = (
    "RotateAnyThings-ShadowHand-Baoding-v0",
    "RotateAnyThings-ShadowHand-CylinderPair-v0",
)

DEVICE = os.environ.get("RAT_TEST_DEVICE", "cuda:1")
ENVS = 8
BAD_ENVS = (0, 2)


def check_config() -> int:
    import rotate_any_things  # noqa: F401
    from mjlab.envs.mdp import terminations as mdp_term
    from mjlab.tasks.registry import load_env_cfg

    n = 0
    for task in TASKS:
        cfg = load_env_cfg(task, play=False)
        assert "nan_term" in cfg.terminations, f"{task}: 缺 nan_term"
        assert cfg.terminations["nan_term"].func is mdp_term.nan_detection, (
            f"{task}: nan_term 指向的不是 mdp.nan_detection"
        )
        for group, gcfg in cfg.observations.items():
            assert gcfg.nan_policy == "sanitize", f"{task}/{group}: nan_policy={gcfg.nan_policy}"
        n += 2 + len(cfg.observations)
    print(f"config: {n} checks ok over {len(TASKS)} tasks")
    return n


def check_runtime() -> int:
    import torch

    import rotate_any_things  # noqa: F401
    from mjlab.envs.mdp import terminations as mdp_term
    from rotate_any_things.envs import make_env

    env = make_env(TASKS[0], num_envs=ENVS, device=DEVICE, seed=7)
    env.reset()

    data = env.sim.data
    bad = torch.tensor(BAD_ENVS, device=DEVICE)
    data.qpos[bad, 0] = float("nan")

    mask = mdp_term.nan_detection(env)
    found = torch.nonzero(mask).flatten().tolist()
    assert found == list(BAD_ENVS), f"nan_detection 命中 {found}，期望 {list(BAD_ENVS)}"

    act = torch.zeros(ENVS, 20, device=DEVICE)
    out = env.step(act)
    obs = out[0]
    obs_groups = obs.values() if isinstance(obs, dict) else [obs]
    assert all(torch.isfinite(o).all() for o in obs_groups), (
        "step 后观测仍含 NaN/Inf（nan_policy 没生效）"
    )
    assert torch.isfinite(data.qpos[bad]).all(), "被终止的 env 没有被 reset 回有限状态"

    mask_after = mdp_term.nan_detection(env)
    assert not mask_after.any(), "reset 之后仍检测到 NaN"
    print(f"runtime: injected {len(BAD_ENVS)} envs -> terminated+reset, obs finite, mask cleared")
    return 1


def main() -> int:
    checks = check_config()
    if os.environ.get("RAT_SKIP_ENV") != "1":
        checks += check_runtime()
    print(f"all {checks} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
