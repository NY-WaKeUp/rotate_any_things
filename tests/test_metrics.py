"""Fast tests for ``mdp/metrics.py`` (torch only -- no mjlab/warp).

Covers the training metrics added for diagnostics:
- phase metrics read the single source of truth (``CycleSwapHoldReward`` /
  ``CycleRewardState``), not a re-derivation;
- ``PhasesCompletedWindow`` counts completions inside a trailing window, keeps the
  window per env, and clears it on reset;
- fall-cause metrics use the *termination term's* box parameters (so diagnostics and
  the hard termination describe the same box) and report per-condition flags.

Run: .venv/bin/python tests/test_metrics.py
"""

import importlib.util
import sys
import types
from pathlib import Path

import torch

MD = Path(__file__).resolve().parent.parent / "src/rotate_any_things/tasks/rotate_multi/mdp"
if not MD.is_dir():  # running from a scratch copy of the script
    MD = Path(__file__).resolve().parent

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print("ok   %s" % name)
    else:
        print("FAIL %s %s" % (name, detail))
        FAILS.append(name)


# ---- load the mdp modules without importing the packages (they pull in mjlab/warp)
for name in (
    "rotate_any_things",
    "rotate_any_things.tasks",
    "rotate_any_things.tasks.rotate_multi",
    "rotate_any_things.tasks.rotate_multi.mdp",
):
    mod = types.ModuleType(name)
    mod.__path__ = []
    sys.modules[name] = mod


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, MD / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PREFIX = "rotate_any_things.tasks.rotate_multi.mdp"
load(PREFIX + ".ball_pair", "ball_pair.py")
load(PREFIX + ".utils", "utils.py")
pkg_root = next((p for p in (MD, *MD.parents) if (p / "constants.py").is_file()), None)
if pkg_root is not None:
    load_at("rotate_any_things.constants", pkg_root / "constants.py")
wb = load(PREFIX + ".workspace_box", "workspace_box.py")
cc = load(PREFIX + ".cycle_compensation", "cycle_compensation.py")
rw = load(PREFIX + ".rewards", "rewards.py")
mt = load(PREFIX + ".metrics", "metrics.py")


class TermCfg:
    def __init__(self, params):
        self.params = params


class RewardManager:
    def __init__(self, func):
        self._func = func

    def get_term_cfg(self, name):
        assert name == "swap_cycle", name
        return types.SimpleNamespace(func=self._func)


class TerminationManager:
    def __init__(self, params, flags=None):
        self._params = params
        self._flags = flags or {}

    def get_term_cfg(self, name):
        assert name == "objects_fell", name
        return TermCfg(self._params)

    def get_term(self, name):
        return self._flags[name]


class Data:
    def __init__(self, p):
        self.root_link_pos_w = p


class Ent:
    def __init__(self, p):
        self.data = Data(p)


class Scene(dict):
    def __init__(self):
        super().__init__()
        self.env_origins = torch.zeros(1, 3)


class FakeEnv:
    def __init__(self, max_episode_length=600):
        self.num_envs = 1
        self.device = torch.device("cpu")
        self.scene = Scene()
        self.episode_length_buf = torch.zeros(1, dtype=torch.int32)
        self.common_step_counter = 0
        self.max_episode_length = max_episode_length
        self.termination_manager = TerminationManager(
            {"object_names": ("object_1", "object_2")},
            {"time_out": torch.zeros(1, dtype=torch.bool),
             "nan_term": torch.zeros(1, dtype=torch.bool)},
        )

    def set_objects(self, p1, p2):
        self.scene["object_1"] = Ent(p1.reshape(1, 3))
        self.scene["object_2"] = Ent(p2.reshape(1, 3))

    def step_counter(self):
        self.common_step_counter += 1


def obj(x, y=-0.37, z=0.42):
    return torch.tensor([x, y, z], dtype=torch.float32)


def make():
    env = FakeEnv()
    env.set_objects(obj(0.02), obj(-0.02))
    reward = rw.CycleSwapHoldReward(None, env)
    reward.reset(None)
    env.reward_manager = RewardManager(reward)
    env.step_counter()
    reward(env)  # capture v_ref / init_center
    return reward, env


# ---- 1. phase metrics read the reward term's books
reward, env = make()
check("phase_index is 0 after reset", float(mt.phase_index(env)[0]) == 0.0)
check("phases_completed is 0 after reset", float(mt.phases_completed(env)[0]) == 0.0)
check("phase_progress is 0 on the reference pose",
      float(mt.phase_progress(env)[0]) == 0.0)
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # completed swapped pose
    env.step_counter()
    reward(env)
check("phases_completed counts the completed phase",
      float(mt.phases_completed(env)[0]) == 1.0, float(mt.phases_completed(env)[0]))
check("phase_index advanced to 1", float(mt.phase_index(env)[0]) == 1.0)

# ---- 2. moving window: one completion stays visible for window_steps steps, then expires
reward, env = make()
window = mt.PhasesCompletedWindow(TermCfg({"window_steps": 10}), env)
window.reset(None)
counts = []
for _ in range(20):
    env.set_objects(obj(-0.015), obj(0.025))  # constant completed pose: one completion
    env.step_counter()
    reward(env)
    counts.append(float(window(env)[0]))
check("window rises to 1 at the completion step",
      counts[:5] == [0.0] * 4 + [1.0], counts[:6])
check("window holds the completion for window_steps",
      all(v == 1.0 for v in counts[4:14]), counts)
check("window expires exactly window_steps after the completion",
      all(v == 0.0 for v in counts[14:]), counts)

# ---- 3. reset clears the window and the per-env delta baseline
reward.reset(None)  # reward manager resets before the metrics manager does
window.reset(torch.tensor([0]))
env.set_objects(obj(0.02), obj(-0.02))
env.step_counter()
reward(env)  # fresh episode: captures v_ref, completes nothing
check("reset clears the window", float(window(env)[0]) == 0.0)

# ---- 4. a second completion in the same window counts twice (1 per step)
reward, env = make()
window = mt.PhasesCompletedWindow(TermCfg({"window_steps": 20}), env)
window.reset(None)
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))
    env.step_counter()
    reward(env)
    window(env)
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))
    env.step_counter()
    reward(env)
    last = float(window(env)[0])
check("a second completion in the window counts 2", last == 2.0, last)

# ---- 5. fall-cause metrics use the termination term's box and report each condition
# The box is evaluated in the PALM frame: x = palm width, y = palm normal,
# z = fingertip direction. With no robot in the scene the palm frame degenerates to the
# env frame, so these fixtures are just palm-frame coordinates.
reward, env = make()
# In the palm frame the rest pose is x≈0 (palm width), y≈-0.03 (one radius below the
# palm face), z≈0.08 (toward the fingertips).
env.set_objects(obj(0.0, y=-0.03, z=0.08), obj(0.056, y=-0.03, z=0.08))
wb.task_frame_state(env).armed[:] = True
env.step_counter()
check("in-box: no fall flags", float(mt.fall_any(env)[0]) == 0.0)

# The task frame captures the centre on first use (the "in-box" pose above, y = -0.03),
# so the bounds are offsets from that centre: spin_pos = -(y - y0).
Y0 = -0.03
D = wb.DEFAULTS

# dropping: ball pushed past spin_lo
drop_y = Y0 + (-D.spin_lo) + 1e-3
env.set_objects(obj(0.0, y=drop_y, z=0.0), obj(0.0, y=drop_y, z=0.0))
env.step_counter()
check("dropping violation sets fall_any and fall_spin_low",
      float(mt.fall_any(env)[0]) == 1.0 and float(mt.fall_spin_low(env)[0]) == 1.0)
check("dropping violation does not set the other flags",
      float(mt.fall_spin_high(env)[0]) == 0.0 and float(mt.fall_pair_dist(env)[0]) == 0.0
      and float(mt.fall_z_diff(env)[0]) == 0.0)

# lifted off the palm: ball pushed past spin_hi (smaller y, farther from the palm)
lift_y = Y0 - D.spin_hi - 1e-3
env.set_objects(obj(0.0, y=lift_y, z=0.0), obj(0.0, y=lift_y, z=0.0))
env.step_counter()
check("lifted-off violation sets fall_spin_high only", float(mt.fall_spin_high(env)[0]) == 1.0
      and float(mt.fall_spin_low(env)[0]) == 0.0)

env.set_objects(obj(0.0, y=Y0, z=0.0), obj(0.09, y=Y0, z=0.0))  # 9 cm apart
env.step_counter()
check("pair-distance violation sets fall_pair_dist", float(mt.fall_pair_dist(env)[0]) == 1.0)

env.set_objects(
    obj(0.0, y=Y0, z=0.0),
    obj(0.0, y=Y0 - D.max_axial_separation - 1e-3, z=0.0),
)
env.step_counter()
check("axial-separation violation sets fall_z_diff", float(mt.fall_z_diff(env)[0]) == 1.0)

# The box comes from the termination term, not from DEFAULTS: move the ball just past the
# default bound but keep it inside a widened one.
env.termination_manager = TerminationManager(
    {"object_names": ("object_1", "object_2"),
     "box": wb.WorkspaceBox(spin_lo=-1.0, spin_hi=1.0)},
    {"time_out": torch.zeros(1, dtype=torch.bool),
     "nan_term": torch.zeros(1, dtype=torch.bool)},
)
env.set_objects(obj(0.0, y=lift_y, z=0.0), obj(0.0, y=lift_y, z=0.0))
env.step_counter()
check("fall metrics follow the termination term's box, not DEFAULTS",
      float(mt.fall_spin_high(env)[0]) == 0.0)

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all metrics tests passed")