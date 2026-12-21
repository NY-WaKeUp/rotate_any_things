"""Pure-function tests for ``src/rotate_any_things/envs.py``.

Deliberately does NOT build an env: ``import mujoco``/``warp`` has a host-level crash
probability (~1/3) that has nothing to do with this code, so a build in a test suite would be
a randomly-red light. The build is covered by an actual ``rotate-probe`` smoke run instead.

Loads the module from its file path so that the test does not go through
``rotate_any_things/__init__.py`` — that package import registers tasks and therefore pulls in
mjlab on purpose; one test below asserts the module *itself* stays lazy.
"""

import importlib.util
import inspect
import sys

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "src" / "rotate_any_things" / "envs.py"
    spec = importlib.util.spec_from_file_location("rat_envs_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses/typing in the module resolve via sys.modules
    spec.loader.exec_module(mod)
    return mod


envs = _load()
FAILED = []


def check(name, ok, detail=None):
    if ok:
        print("ok   " + name)
    else:
        print("FAIL " + name + ("" if detail is None else "  ->  " + repr(detail)))
        FAILED.append(name)


# ---- the task list is the registry's public face
check("TASKS has 9 ids", len(envs.TASKS) == 9, envs.TASKS)
check("TASKS ids unique", len(set(envs.TASKS)) == len(envs.TASKS), envs.TASKS)
check("TASKS ids all -v0", all(t.endswith("-v0") for t in envs.TASKS), envs.TASKS)
check("DEFAULT_TASK is in TASKS", envs.DEFAULT_TASK in envs.TASKS, envs.DEFAULT_TASK)
check("DEFAULT_DEVICE is cuda:0 (training owns it)",
      envs.DEFAULT_DEVICE == "cuda:0", envs.DEFAULT_DEVICE)

# ---- check_task: identity on hit, self-explanatory error on miss
for t in envs.TASKS:
    check("check_task passes %s" % t, envs.check_task(t) == t)

try:
    envs.check_task("RotateAnyThings-ShadowHand-Typo-v0")
except envs.UnknownTaskError as e:
    msg = str(e)
    check("unknown task raises UnknownTaskError", True)
    check("error is a ValueError", isinstance(e, ValueError), type(e))
    check("error names the bad id", "Typo-v0" in msg, msg)
    check("error lists every valid id", all(t in msg for t in envs.TASKS), msg)
else:
    check("unknown task raises UnknownTaskError", False, "no exception")

try:
    envs.check_task(envs.DEFAULT_TASK.upper())
except envs.UnknownTaskError:
    check("task ids are case-sensitive (no silent normalisation)", True)
else:
    check("task ids are case-sensitive (no silent normalisation)", False)

# ---- signature defaults: the factory is the interface, so its defaults are the contract
sig = inspect.signature(envs.make_env)
defaults = {k: v.default for k, v in sig.parameters.items()}
check("make_env(task) default is DEFAULT_TASK",
      defaults.get("task") == envs.DEFAULT_TASK, defaults.get("task"))
check("make_env(num_envs) default 1", defaults.get("num_envs") == 1, defaults.get("num_envs"))
check("make_env(device) default is DEFAULT_DEVICE",
      defaults.get("device") == envs.DEFAULT_DEVICE, defaults.get("device"))
check("make_env(seed) default None", defaults.get("seed") is None, defaults.get("seed"))
check("make_env(play) default False", defaults.get("play") is False, defaults.get("play"))
check("make_env documents the 6 pitfalls",
      all(k in (envs.make_env.__doc__ or "")
          for k in ("gym.make", "5 元组", "_step_reward", ".*RFJ3", "SIGSEGV", "env.reset()")),
      envs.make_env.__doc__)

check("env_cfg_for(play) default False",
      inspect.signature(envs.env_cfg_for).parameters["play"].default is False)

# ---- laziness: importing this module must not pull in the physics stack
heavy = [m for m in ("mjlab", "mujoco", "mujoco_warp", "warp") if m in sys.modules]
check("module import stays lazy (no mjlab/mujoco/warp)", not heavy, heavy)

if FAILED:
    print("\n%d FAILED: %s" % (len(FAILED), FAILED))
    raise SystemExit(1)
print("\nall envs tests passed")
