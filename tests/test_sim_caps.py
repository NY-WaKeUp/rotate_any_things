"""Sim buffer caps: config sanity for every task + a runtime headroom guard.

Plain python, no pytest:  ``python tests/test_sim_caps.py``
Runtime part needs a GPU (default ``cuda:1``, override with ``RAT_TEST_DEVICE``); ``RAT_SKIP_ENV=1``
runs the config checks only. A SIGSEGV from the host-level warp flake kills the process outright,
so it cannot be caught here -- rerun, or let the supervisor's retry handle it.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rotate_any_things  # noqa: E402,F401  (registers the tasks)
from rotate_any_things.envs import TASKS, env_cfg_for, make_env  # noqa: E402

NCONMAX = 120
NJMAX = 256
# nefc 必须明显低于上限：超过它就说明策略把接触堆上去了，该抬高 njmax。
HEADROOM = 0.75
ENVS = 256
STEPS = 120

checks = 0


def check(ok: bool, msg: str) -> None:
    global checks
    checks += 1
    if not ok:
        raise AssertionError(msg)


for task in TASKS:
    for play in (False, True):
        cfg = env_cfg_for(task, play=play)
        check(cfg.sim.nconmax == NCONMAX, f"{task} play={play}: nconmax={cfg.sim.nconmax} != {NCONMAX}")
        check(cfg.sim.njmax == NJMAX, f"{task} play={play}: njmax={cfg.sim.njmax} != {NJMAX}")

print(f"config: {checks} checks ok over {len(TASKS)} tasks")

if os.environ.get("RAT_SKIP_ENV") == "1":
    print(f"all {checks} checks passed (env part skipped)")
    raise SystemExit(0)

import torch  # noqa: E402

device = os.environ.get("RAT_TEST_DEVICE", "cuda:1")
last = None
for attempt in range(1, 4):
    try:
        env = make_env(num_envs=ENVS, device=device, seed=0)
        env.reset()
        torch.manual_seed(1)
        act = torch.randn(ENVS, env.action_manager.total_action_dim, device=device) * 0.6
        peak = 0
        for _ in range(STEPS):
            env.step(act)
            peak = max(peak, int(env.sim.data.nefc.max().item()))
        break
    except Exception as exc:  # host-level warp flake (TypeError/SystemError at codegen)
        last = exc
        print(f"attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:100]}")
        env = None
else:
    raise SystemExit(f"env build kept failing: {last}")

check(
    peak < HEADROOM * NJMAX,
    f"nefc peak {peak} >= {HEADROOM} x njmax {NJMAX}: buffer headroom too thin, raise njmax",
)
print(f"runtime: nefc peak {peak} / njmax {NJMAX} = {peak / NJMAX:.2f}x")
print(f"all {checks} checks passed")
