"""Fast tests for ``mdp/rewards.py`` reward terms (torch only -- no mjlab/warp).

Covers the reward-surface decisions:
- ``CenterPosErrorPenalty`` uses the palm-plane (xy) norm, baseline ``pos_errorxy``
  (x-only was a port bug);
- ``CycleSwapHoldReward`` has the mid/center hard gate: swap only counts while the pair
  center xy stays within ``center_tolerance`` (a circle radius) of its episode-start value;
- the swap gate itself is an angular tolerance in radians
  (``swap_angle_tolerance``), independent of the pair separation, measured about the
  per-step palm normal;
- hold completion pays the phase bonus, not a second copy of the hold ticks;
- every completion pays equal present value (``phase_bonus * gamma ** -(S_k - d1)``,
  ), the cap defaults to ``gamma ** -max_episode_length``, and the same state is
  published to the critic observation.

Run: .venv/bin/python tests/test_reward_terms.py
"""

import importlib.util
import math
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


# ---- load rewards.py without importing the packages (they pull in mjlab/warp)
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
load(PREFIX + ".workspace_box", "workspace_box.py")
cc = load(PREFIX + ".cycle_compensation", "cycle_compensation.py")
rw = load(PREFIX + ".rewards", "rewards.py")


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
        # Real ManagerBasedRlEnv increments this before the reward/obs managers run.
        self.episode_length_buf = torch.zeros(1, dtype=torch.int32)
        self.max_episode_length = max_episode_length
        # ManagerBasedRlEnv sets these before the reward manager runs each step.
        self.reset_terminated = torch.zeros(1, dtype=torch.bool)
        self.reset_time_outs = torch.zeros(1, dtype=torch.bool)

    def set_objects(self, p1, p2):
        self.scene["object_1"] = Ent(p1.reshape(1, 3))
        self.scene["object_2"] = Ent(p2.reshape(1, 3))


def obj(x, y=-0.37, z=0.42):
    return torch.tensor([x, y, z], dtype=torch.float32)


def make():
    """Fresh reward + env; one call at the un-swapped pose captures both references."""
    env = FakeEnv()
    env.set_objects(obj(0.02), obj(-0.02))
    reward = rw.CycleSwapHoldReward(None, env)
    reward.reset(None)
    env.episode_length_buf += 1
    reward(env)  # v_ref = (+0.04, 0, 0), init_center_x = 0
    return reward, env


# ---- 1. the gate is the target-vector distance, not a mid circle
# v_ref = +x, v_target = -x; the pair must reach -x within target_distance_tolerance.
reward, env = make()
env.set_objects(obj(-0.02), obj(0.02))  # exactly v = -0.04 x, i.e. on target
outs = []
for _ in range(5):
    outs.append(float(reward(env)[0]))
check("hold ticks pay 5 each", outs[:4] == [5.0] * 4, outs)
check("completion pays the phase bonus, not the streak again", outs[4] == 250.0, outs)
check("phase total is 20 (hold) + 250 (bonus)", abs(sum(outs) - 270.0) < 1e-6, sum(outs))
check("completion clears the streak", int(reward.hold_count[0]) == 0)

# ---- 2. a pair stretched open at the right angle is rejected (target distance too large)
reward, env = make()
outs = []
for _ in range(6):
    env.set_objects(obj(-0.035), obj(0.035))  # angle = pi, but |v| = 0.07 -> 0.03 m off target
    outs.append(float(reward(env)[0]))
check("stretched pair is rejected by the target distance", outs == [0.0] * 6, outs)
check("target distance is the chord to v_target",
      abs(float(reward.target_distance[0]) - 0.03) < 1e-5, float(reward.target_distance[0]))
check("stretched pair never starts the hold streak", int(reward.hold_count[0]) == 0)

# ---- 3. a pair that slid away but kept its length is accepted (no mid-circle gate)
reward, env = make()
outs = []
for _ in range(5):
    # both balls shifted +2 cm in x: midpoint moves, but the pair vector is still -0.04 x
    env.set_objects(obj(0.0), obj(0.04))
    outs.append(float(reward(env)[0]))
check("pair vector on target completes even if the pair slid", outs[-1] == 250.0, outs)

# ---- 4. breaking the hold mid-streak charges the whole streak back
reward, env = make()
for _ in range(4):
    env.set_objects(obj(-0.02), obj(0.02))
    reward(env)
env.set_objects(obj(0.02), obj(-0.02))  # back to the phase reference -> gate fails
claw = float(reward(env)[0])
check("leaving the target charges back the pending 20", claw == -20.0, claw)
check("clawback resets the streak", int(reward.hold_count[0]) == 0)
check("clawback clears pending", float(reward.pending[0]) == 0.0)

# ---- 5. reset re-arms v_ref at the new pose
reward, env = make()
env.set_objects(obj(0.02), obj(-0.02))
reward.reset(None)
env.set_objects(obj(0.05), obj(0.01))  # new reference: v_ref = -0.04 x
reward(env)
outs = []
for _ in range(5):
    env.set_objects(obj(0.01), obj(0.05))  # v = +0.04 x = -v_ref
    outs.append(float(reward(env)[0]))
check("reset re-arms v_ref to the new pose", outs[-1] == 250.0, outs)

# ---- 5b. a second phase is paid too (discount-compensated), not just phase 1
reward, env = make()
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # swapped about center 0
    reward(env)
outs = []
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # swapped back about center -0.005
    outs.append(float(reward(env)[0]))
check("second phase completes and pays a bonus", outs[-1] > 200.0, outs)
# equal duration -> equal PV: bonus = 250 * 0.99 ** -(S_2 - d1) = 250 * 0.99 ** -5
check("second-phase bonus is the equal-PV milestone", 200.0 < outs[-1] < 300.0, outs[-1])
# first hold tick of phase 2 is at t = 7, d1 = 6 -> 5 * 0.99 ** -(7 - 6)
check("phase-2 hold tick uses the milestone reference",
      abs(outs[0] - 5.0 * 0.99 ** -1) < 1e-4, outs[0])

# ---- 5c. after a phase completes, the *same* pose pays nothing (v_ref re-arms to it)
reward, env = make()
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # phase 1 completes
    reward(env)
idle = []
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # keep holding the completed pose
    idle.append(float(reward(env)[0]))
check("post-phase hold of the same pose pays nothing", idle == [0.0] * 5, idle)
osc = []
for dx in (0.005, -0.005, 0.005, -0.005, 0.005):
    env.set_objects(obj(-0.015 + dx), obj(0.025 + dx))  # wobble around the reference
    osc.append(float(reward(env)[0]))
check("wobbling around the reference pays nothing", all(v == 0.0 for v in osc), osc)
back = []
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # the opposite pose is phase 2's target
    back.append(float(reward(env)[0]))
check("the opposite pose is phase 2's target and pays", back[-1] > 200.0, back)

# ---- 6. CenterPosErrorPenalty: palm-plane xy norm, not |dx|
env = FakeEnv()
env.set_objects(obj(0.02), obj(-0.02))
center_err = rw.CenterPosErrorPenalty(None, env)
center_err.reset(None)
check("center penalty is 0 at init", float(center_err(env)) == 0.0)
# shift the pair by +3 cm x and +4 cm y -> xy norm 5 cm (x-only would report 3 cm)
env.set_objects(obj(0.05, y=-0.33), obj(0.01, y=-0.33))
pen = float(center_err(env)[0])
check("center penalty uses the xy norm", abs(pen - 0.05) < 1e-6, pen)
check("center penalty is not x-only", abs(pen - 0.03) > 1e-3, pen)
center_err.reset(None)
env.set_objects(obj(0.05, y=-0.33), obj(0.01, y=-0.33))
check("center penalty re-arms on reset", float(center_err(env)[0]) == 0.0)

# ---- 7. the compensation cap defaults to the horizon, not a fixed 8
reward, env = make()
expect_cap = 0.99 ** -600
check("cap defaults to gamma**-max_episode_length",
      abs(reward.state.max_scale - expect_cap) < 0.01, reward.state.max_scale)
check("scale starts at 1", float(reward.state.scale[0]) == 1.0)

# ---- 8. an explicit cap clamps the payout instead of accumulating past it
reward, env = make()
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # phase 1 completes with dur = 5
    reward(env, max_phase_scale=1.02)
outs = []
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # phase 2
    outs.append(float(reward(env, max_phase_scale=1.02)[0]))
# phase 2 completes at S_2 = 11, d1 = 6, so the factor is min(0.99**-5, cap) = 1.02.
expect = 250.0 * 1.02
check("explicit cap clamps the next bonus", abs(outs[-1] - expect) < 1e-4, outs[-1])
check("scale saturates at the cap", abs(float(reward.state.scale[0]) - 1.02) < 1e-6,
      float(reward.state.scale[0]))

# ---- 9. the critic observation reads the same state and stays in [0, 1]
reward, env = make()
env.episode_length_buf += 5
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # phase 1 completes at t = 6
    reward(env)
obs = cc.cycle_compensation_obs(env)
check("cycle obs is [B, 2]", tuple(obs.shape) == (1, 2), tuple(obs.shape))
check("cycle obs elapsed fraction", abs(float(obs[0, 0]) - 6.0 / 600.0) < 1e-6,
      float(obs[0, 0]))
# phase 1 is the anchor: S_1 - d1 = 0, so the published factor is still 1.
check("cycle obs log-scale fraction after phase 1", float(obs[0, 1]) == 0.0,
      float(obs[0, 1]))
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # phase 2 completes at t = 11
    reward(env)
    env.episode_length_buf += 1
obs = cc.cycle_compensation_obs(env)
check("cycle obs elapsed fraction after phase 2", abs(float(obs[0, 0]) - 11.0 / 600.0) < 1e-6,
      float(obs[0, 0]))
# S_2 - d1 = 5 steps, so log(scale)/log(cap) = 5/600.
check("cycle obs log-scale fraction after phase 2", abs(float(obs[0, 1]) - 5.0 / 600.0) < 1e-5,
      float(obs[0, 1]))
reward.reset(None)
obs = cc.cycle_compensation_obs(env)
check("cycle obs scale re-arms on reset", float(obs[0, 1]) == 0.0, float(obs[0, 1]))

# ---- 10. unequal phase durations: every completion has the same present value
reward, env = make()
for _ in range(3):
    env.set_objects(obj(0.02), obj(-0.02))  # idle before phase 1: d1 = 1 + 3 + 5 = 9
    reward(env)
for _ in range(5):
    env.set_objects(obj(-0.015), obj(0.025))  # phase 1 completes
    reward(env)
d1 = int(reward.dur1[0])
s1 = int(reward.step_cnt[0])
for _ in range(8):
    env.set_objects(obj(-0.015), obj(0.025))  # idle on the phase-1 pose (now un-swapped)
    reward(env)
outs = []
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # phase 2 completes: d2 = 8 + 5 = 13
    outs.append(float(reward(env)[0]))
s2 = int(reward.step_cnt[0])
g = 0.99
check("phase durations differ", d1 != s2 - s1, (d1, s2 - s1))
check("unequal phases have equal PV", abs(outs[-1] * g**s2 - 250.0 * g**s1) < 1e-3,
      (outs[-1] * g**s2, 250.0 * g**s1))

# ---- 11. phase_progress: angle from the current phase reference (ring gate source)
reward, env = make()  # v_ref = +x
env.set_objects(obj(0.0, y=-0.35), obj(0.0, y=-0.39))  # v = +y
reward(env)
check("phase_progress is pi/2 at perpendicular",
      abs(float(reward.phase_progress[0]) - math.pi / 2) < 1e-3,
      float(reward.phase_progress[0]))
env.set_objects(obj(-0.02), obj(0.02))  # v = -x, the phase target
reward(env)
check("phase_progress is pi at the phase target",
      abs(float(reward.phase_progress[0]) - math.pi) < 1e-3,
      float(reward.phase_progress[0]))

# ---- 12. ring_little_open only pays inside each phase's [pi/2, pi] window
class FakeRM:
    def __init__(self, cycle):
        self._cycle = cycle
    def get_term_cfg(self, name):
        return types.SimpleNamespace(func=self._cycle)


class FakeRobot:
    def __init__(self, q):
        self.data = types.SimpleNamespace(joint_pos=q)
    def find_joints(self, patterns):
        if any("RFJ" in p for p in patterns):
            return [0, 1, 2], ["robot0:RFJ2", "robot0:RFJ1", "robot0:RFJ0"]
        return [3, 4], ["robot0:LFJ2", "robot0:LFJ1"]


class CycleStub:
    def __init__(self, n):
        self.phase_progress = torch.zeros(n)
        self.phase_num = torch.zeros(n, dtype=torch.int32)
        self.phase_idx = torch.zeros(n, dtype=torch.int32)
        self.state = types.SimpleNamespace(reset_flag=torch.zeros(n, dtype=torch.bool))

    @property
    def directed_progress(self):
        # The spin term reads the direction-locked progress. This stub keeps it
        # equal to phase_progress; locking is exercised by the real CycleSwapHoldReward.
        return self.phase_progress


env = FakeEnv()
env.scene["robot"] = FakeRobot(torch.zeros((1, 5)))
cycle = CycleStub(1)
env.reward_manager = FakeRM(cycle)

# ---- 13. spin_angle = per-step phase_progress increment (only the increase)
spin = rw.SpinAngleReward(None, env)
spin.reset(None)
cycle.phase_progress[0] = 0.0
check("spin pays 0 at the phase start", float(spin(env)[0]) == 0.0)
cycle.phase_progress[0] = math.pi / 4
check("spin pays the progress increment", abs(float(spin(env)[0]) - math.pi / 4) < 1e-5,
      float(spin(env)[0]))
check("spin does not pay the same progress twice", float(spin(env)[0]) == 0.0)
cycle.phase_progress[0] = math.pi / 2
check("spin pays the next increment", abs(float(spin(env)[0]) - math.pi / 4) < 1e-5,
      float(spin(env)[0]))
cycle.phase_progress[0] = 3 * math.pi / 4
check("spin pays the last increment", abs(float(spin(env)[0]) - math.pi / 4) < 1e-5,
      float(spin(env)[0]))
# Retreating pays nothing (user requirement: no negative reward for going backwards).
cycle.phase_progress[0] = math.pi / 4
check("a retreat pays nothing", float(spin(env)[0]) == 0.0, float(spin(env)[0]))
cycle.phase_progress[0] = 0.0
check("a full retreat pays nothing", float(spin(env)[0]) == 0.0, float(spin(env)[0]))
# Oscillating 0 -> pi/2 -> 0 twice pays only the first climb: the peak is remembered,
# so the second climb adds nothing. This is what closes the oscillation exploit.
spin.reset(None)
cycle.phase_progress[0] = 0.0
spin(env)  # establish the 0 baseline
total = 0.0
for _ in range(2):
    cycle.phase_progress[0] = math.pi / 2
    total += float(spin(env)[0])
    cycle.phase_progress[0] = 0.0
    total += float(spin(env)[0])
check("oscillation pays only the first climb", abs(total - math.pi / 2) < 1e-5, total)
# The completion step still reports ~pi (swap_cycle computes phase_progress before it
# re-arms v_ref), so its final increment is paid; the baseline then rebases at 0 and the
# next step starts from the new phase's 0 instead of charging back the whole half-turn.
# swap_cycle runs first and computes phase_progress before re-arming v_ref, so on the
# completion step spin sees ~pi *and* an incremented phase_num. It pays only the final
# increment and rebases the baseline at 0 -- the whole phase pays exactly pi, no more.
cycle.phase_progress[0] = 3.0
spin(env)  # baseline = 3.0
cycle.phase_progress[0] = math.pi
cycle.phase_num[0] = 1  # completed this step
last = float(spin(env)[0])
check("completion step pays only its final increment", abs(last - (math.pi - 3.0)) < 1e-5, last)
check("completion rebases the baseline at 0", float(spin.prev_progress[0]) == 0.0,
      float(spin.prev_progress[0]))
cycle.phase_progress[0] = 0.0  # new phase, v_ref re-armed
check("new phase starts from 0 (no charge-back)", float(spin(env)[0]) == 0.0,
      float(spin(env)[0]))
# A whole phase pays exactly pi, however it is paced.
spin.reset(None)
cycle.phase_progress[0] = 0.0
spin(env)
total = 0.0
for frac in (0.2, 0.5, 0.55, 0.9, 1.0):
    cycle.phase_progress[0] = math.pi * frac
    total += float(spin(env)[0])
check("one phase pays exactly pi", abs(total - math.pi) < 1e-5, total)
# Clockwise rotation (negative progress) pays nothing: direction is fixed CCW around spin axis.
spin.reset(None)
cycle.phase_progress[0] = 0.0
spin(env)  # peak = 0
cycle.phase_progress[0] = -math.pi / 2
check("clockwise rotation pays nothing",
      float(spin(env)[0]) == 0.0, float(spin(env)[0]))
spin.reset(None)
cycle.phase_progress[0] = 0.0
check("spin reset clears the previous progress", float(spin(env)[0]) == 0.0)

# ---- 13. phase progress is measured about the per-step palm normal
class FakePalmRobot:
    def __init__(self, quat):
        self.data = types.SimpleNamespace(
            body_link_pos_w=torch.tensor([[[0.0, -0.37, 0.42]]]),
            body_link_quat_w=quat.reshape(1, 1, 4),
        )

    def find_bodies(self, patterns):
        return [0], ["robot0:palm"]


def make_with_palm(quat):
    env = FakeEnv()
    env.scene["robot"] = FakePalmRobot(quat)
    env.set_objects(obj(0.02), obj(-0.02))
    reward = rw.CycleSwapHoldReward(None, env)
    reward.reset(None)
    reward(env)  # v_ref = +x
    return reward, env


th = math.radians(-105.0)  # palm tilted 15 deg from vertical
quat = torch.tensor([math.cos(th / 2), math.sin(th / 2), 0.0, 0.0])
n = torch.tensor([0.0, -math.cos(th), -math.sin(th)])  # R_x(th) @ (0, -1, 0)
x = torch.tensor([1.0, 0.0, 0.0])
a = 0.7
v1 = x * math.cos(a) + torch.cross(n.unsqueeze(0), x.unsqueeze(0), dim=-1)[0] * math.sin(a)
reward, env = make_with_palm(quat)
env.set_objects(
    obj(0.02 * float(v1[0]), -0.37 + 0.02 * float(v1[1]), 0.42 + 0.02 * float(v1[2])),
    obj(-0.02 * float(v1[0]), -0.37 - 0.02 * float(v1[1]), 0.42 - 0.02 * float(v1[2])),
)
reward(env)
check("phase progress uses the palm normal", abs(float(reward.phase_progress[0]) - a) < 1e-5,
      float(reward.phase_progress[0]))
z_proj = math.atan2(float(torch.cross(x, v1, dim=-1) @ torch.tensor([0.0, 0.0, 1.0])), math.cos(a))
check("env-z projection would differ", abs(z_proj - a) > 1e-3, (z_proj, a))
# the swap gate accepts the target in either direction (abs(progress) >= pi - tol)
a2 = math.pi - 0.05
v2 = x * math.cos(a2) + torch.cross(n.unsqueeze(0), x.unsqueeze(0), dim=-1)[0] * math.sin(a2)
env.set_objects(
    obj(0.02 * float(v2[0]), -0.37 + 0.02 * float(v2[1]), 0.42 + 0.02 * float(v2[2])),
    obj(-0.02 * float(v2[0]), -0.37 - 0.02 * float(v2[1]), 0.42 - 0.02 * float(v2[2])),
)
out = float(reward(env)[0])
check("swap gate uses abs of the palm-axis progress", out > 0.0, out)

# ---- 14. swap gate is an angular tolerance (rad), independent of pair length
for eps, should_swap in ((0.05, True), (0.12, False)):
    reward, env = make()  # v_ref = +x, target = -x
    dx = -0.02 * math.cos(eps)
    dy = 0.02 * math.sin(eps)
    env.set_objects(obj(dx, -0.37 + dy), obj(-dx, -0.37 - dy))  # angle eps from target
    out = float(reward(env)[0])
    check(f"swap gate {eps:.2f} rad", (out > 0) == should_swap, out)
# Same angle, 50x longer pair: the target-distance gate is deliberately length-dependent --
# a pair stretched to 2 m is 1.96 m away from a 4 cm target, so it must NOT complete.
reward, env = make()
sep: float = 2.0
eps = 0.08
dx = -sep / 2 * math.cos(eps)
dy = sep / 2 * math.sin(eps)
env.set_objects(obj(dx, -0.37 + dy), obj(-dx, -0.37 - dy))
check("stretched pair is rejected by the target distance",
      float(reward(env)[0]) == 0.0, float(reward(env)[0]))
# Same angle, reference length (4 cm): target distance = 2*0.02*sin(eps/2) = 1.6 mm, well
# inside 10 mm, so it completes. This is the pair the cycle is defined on.
reward, env = make()
eps_ok = 0.04  # inside swap_angle_tolerance = 0.05 rad
sep = 0.04
dx = -sep / 2 * math.cos(eps_ok)
dy = sep / 2 * math.sin(eps_ok)
env.set_objects(obj(dx, -0.37 + dy), obj(-dx, -0.37 - dy))
out = float(reward(env)[0])
check("reference-length pair at 0.04 rad completes", out > 0.0, out)

# ---- 15. phase observation: discrete 0/1 flag for the current cycle phase
reward, env = make()
obs = cc.phase(env)  # the obs manager sizes it before the reward manager exists
check("phase obs is [B, 1]", tuple(obs.shape) == (1, 1), tuple(obs.shape))
check("phase obs starts in phase 0", float(obs[0, 0]) == 0.0, obs[0, 0])
for _ in range(4):
    env.set_objects(obj(-0.015), obj(0.025))  # phase 1 in progress, not yet complete
    reward(env)
check("phase obs stays 0 during phase 0", float(cc.phase(env)[0, 0]) == 0.0)
env.set_objects(obj(-0.015), obj(0.025))
reward(env)  # phase 1 completes -> index becomes 1
check("phase obs flips to 1 after phase 1", float(cc.phase(env)[0, 0]) == 1.0,
      cc.phase(env)[0, 0])
for _ in range(5):
    env.set_objects(obj(0.015), obj(-0.025))  # phase 2 completes -> period resets
    reward(env)
check("phase obs returns to 0 after a full period", float(cc.phase(env)[0, 0]) == 0.0,
      cc.phase(env)[0, 0])
reward.reset(None)
check("phase obs re-arms on reset", float(cc.phase(env)[0, 0]) == 0.0)

# ---- 16. continuation reward pays only on a new peak (no oscillation farming)
spin.reset(None)
cycle.phase_progress[0] = 0.0
cycle.phase_num[0] = 0
spin(env)
cycle.phase_idx[0] = 1  # second half of the period: continuation multiplier applies
kw = dict(continuation_reward_per_rad=10.0)
cycle.phase_progress[0] = math.pi / 2
first = float(spin(env, **kw)[0])
check("continuation pays the base delta plus the peak bonus",
      abs(first - (math.pi / 2 + 10.0 * math.pi / 2)) < 1e-5, first)
cycle.phase_progress[0] = 0.0
back = float(spin(env, **kw)[0])
check("a retreat pays nothing, continuation included", back == 0.0, back)
cycle.phase_progress[0] = math.pi / 2
again = float(spin(env, **kw)[0])
check("returning to an old peak pays nothing", again == 0.0, again)
# The peak bonus is paid once per phase; extra swings only move the base delta around.
total = first + back + again
check("continuation is paid once per peak, not per swing",
      abs(total - (math.pi / 2 + 10.0 * math.pi / 2)) < 1e-5, total)
# A new higher peak pays only the newly achieved angle.
cycle.phase_progress[0] = math.pi
higher = float(spin(env, **kw)[0])
check("a new higher peak pays only the new angle",
      abs(higher - (math.pi / 2 + 10.0 * math.pi / 2)) < 1e-5, higher)

# ---- 17. an episode reset must not pay the post-reset first increment
# swap_cycle.reset marks v_ref as NaN; the next call re-captures it and phase_progress is 0.
spin.reset(None)
cycle.phase_progress[0] = 0.0
cycle.phase_num[0] = 0
cycle.state.reset_flag[0] = True
spin(env)
check("post-reset step pays nothing", float(spin(env)[0]) == 0.0, float(spin(env)[0]))
check("post-reset rebases the baseline", float(spin.prev_progress[0]) == 0.0,
      float(spin.prev_progress[0]))
cycle.state.reset_flag[0] = False  # the cycle is live again
cycle.phase_progress[0] = math.pi / 2
paid = float(spin(env)[0])
check("rotation after the reset pays normally", abs(paid - math.pi / 2) < 1e-5, paid)
# A full episode's worth of zero-motion must not pay anything: with progress pinned at 0
# and no completion, every step is a 0 increment.
spin.reset(None)
cycle.phase_progress[0] = 0.0
total = 0.0
for _ in range(20):
    total += float(spin(env)[0])
check("standing still pays nothing", abs(total) < 1e-6, total)

# ---- 18. the terminal step pays nothing (termination runs before swap_cycle, so its
# phase_progress is stale relative to prev_progress; paying it gave free reward per fall)
spin.reset(None)
cycle.phase_progress[0] = math.pi / 2
spin(env)
cycle.phase_progress[0] = 0.0
env.reset_terminated[0] = True
check("terminal step pays nothing", float(spin(env)[0]) == 0.0, float(spin(env)[0]))
env.reset_terminated[0] = False
check("the baseline still rebases after a terminal step",
      float(spin.prev_progress[0]) == 0.0, float(spin.prev_progress[0]))

# ---- 19. the phase direction is fixed CCW, so wobbling cannot reach pi
env = FakeEnv()
env.set_objects(obj(0.02), obj(-0.02))
reward = rw.CycleSwapHoldReward(None, env)
reward.reset(None)
env.episode_length_buf += 1
reward(env)  # captures v_ref
for _ in range(20):
    env.set_objects(obj(0.02 * math.cos(0.5), -0.37 + 0.02 * math.sin(0.5)),
                    obj(-0.02 * math.cos(0.5), -0.37 - 0.02 * math.sin(0.5)))
    reward(env)
    env.set_objects(obj(0.02 * math.cos(-0.4), -0.37 + 0.02 * math.sin(-0.4)),
                    obj(-0.02 * math.cos(-0.4), -0.37 - 0.02 * math.sin(-0.4)))
    reward(env)
check("wobbling never completes a phase", int(reward.phase_num[0]) == 0, int(reward.phase_num[0]))
check("directed progress tracks CCW phase_progress, not |progress|",
      abs(float(reward.directed_progress[0]) - float(reward.phase_progress[0])) < 1e-5,
      (float(reward.directed_progress[0]), float(reward.phase_progress[0])))
check("directed progress stays far from pi", abs(float(reward.directed_progress[0])) < math.pi / 2,
      float(reward.directed_progress[0]))

# ---- 20. direction is fixed counter-clockwise around the spin axis (no clockwise completion)
env = FakeEnv()
env.set_objects(obj(0.02), obj(-0.02))
reward = rw.CycleSwapHoldReward(None, env)
reward.reset(None)
env.episode_length_buf += 1
reward(env)  # captures v_ref
# Rotating clockwise to the opposite pose (-pi + 0.02) must NOT complete the phase
cw_ang: float = -(math.pi - 0.02)
for _ in range(6):
    env.set_objects(obj(0.02 * math.cos(cw_ang), -0.37 + 0.02 * math.sin(cw_ang)),
                    obj(-0.02 * math.cos(cw_ang), -0.37 - 0.02 * math.sin(cw_ang)))
    out_cw: float = float(reward(env)[0])
    check("clockwise rotation pays no hold/phase reward", out_cw == 0.0, out_cw)
check("clockwise rotation has negative directed_progress", float(reward.directed_progress[0]) < 0.0,
      float(reward.directed_progress[0]))
check("clockwise rotation never completes a phase", int(reward.phase_num[0]) == 0, int(reward.phase_num[0]))
# Rotating counter-clockwise to the opposite pose (+pi - 0.02) DOES complete the phase
ccw_ang: float = math.pi - 0.02
for _ in range(5):
    env.set_objects(obj(0.02 * math.cos(ccw_ang), -0.37 + 0.02 * math.sin(ccw_ang)),
                    obj(-0.02 * math.cos(ccw_ang), -0.37 - 0.02 * math.sin(ccw_ang)))
    reward(env)
check("counter-clockwise rotation completes the phase", int(reward.phase_num[0]) == 1, int(reward.phase_num[0]))

# ---- 22. Adaptive gate curriculum starts wide and narrows stage-by-stage to the strict gate
cur_env = FakeEnv()
cur_env.set_objects(obj(0.02), obj(-0.02))
cur_rw = rw.CycleSwapHoldReward(None, cur_env)
cur_rw.reset(None)
cur_kw = dict(
    use_curriculum=True,
    swap_angle_tolerance=0.05,
    target_distance_tolerance=0.01,
    init_swap_angle_tolerance=0.25,
    init_target_distance_tolerance=0.022,
    curriculum_stages=5,
    curriculum_advance_phases=0.8,
    curriculum_min_steps=5,
)
cur_rw(cur_env, **cur_kw)  # captures v_ref at level 0
check("curriculum starts at level 0", cur_rw.curriculum_level == 0, cur_rw.curriculum_level)
check("level 0 uses wide angle tolerance 0.25",
      abs(cur_rw.current_angle_tolerance - 0.25) < 1e-6, cur_rw.current_angle_tolerance)
# Pose with 0.15 rad error (~6 mm target chord): rejected by strict 0.05 rad, accepted by level 0 (0.25 rad)
ang_wide: float = math.pi - 0.15
for _ in range(5):
    cur_env.set_objects(
        obj(0.02 * math.cos(ang_wide), -0.37 + 0.02 * math.sin(ang_wide)),
        obj(-0.02 * math.cos(ang_wide), -0.37 - 0.02 * math.sin(ang_wide)),
    )
    cur_rw(cur_env, **cur_kw)
check("wide gate completes phase 1 at 0.15 rad error", int(cur_rw.phase_num[0]) == 1, int(cur_rw.phase_num[0]))
# Next call sees stage_steps >= 5 and phase_num >= 0.8 -> advances to level 1 (0.20 rad)
cur_rw(cur_env, **cur_kw)
check("conquering level 0 advances curriculum to level 1", cur_rw.curriculum_level == 1, cur_rw.curriculum_level)
check("level 1 narrows angle tolerance to 0.20",
      abs(cur_rw.current_angle_tolerance - 0.20) < 1e-6, cur_rw.current_angle_tolerance)

# ---- 24. VirtualTactileDistanceReward rewards proximity to nearest ball inside hand
class FakeVTDEnv(FakeEnv):
    def __init__(self):
        super().__init__()
        # 2 links (proximal at y=0, middle at y=0 -> midpoint at (0,0,0), palmar normal = -y)
        self.scene["robot"] = types.SimpleNamespace(
            find_bodies=lambda pat: ([0], ["prox"]) if "prox" in pat else ([1], ["mid"]),
            data=types.SimpleNamespace(
                body_link_pos_w=torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
                body_link_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
            ),
        )


vtd_env = FakeVTDEnv()
vtd = rw.VirtualTactileDistanceReward(None, vtd_env)
vtd_kw = dict(link_pairs=((".*prox", ".*mid"),), ball_radius=0.02625)
# Ball inside hand (y = -0.02625 -> surface_gap = 0, palmar side) -> max reward 1.0
vtd_env.set_objects(obj(0.0, -0.02625, 0.0), obj(0.0, -0.20, 0.0))
check("virtual point pays 1.0 when nearest ball touches palmar side",
      abs(float(vtd(vtd_env, **vtd_kw)[0]) - 1.0) < 1e-6, float(vtd(vtd_env, **vtd_kw)[0]))
# Ball behind finger (y = +0.02625, dorsal side) -> 0.0 reward
vtd_env.set_objects(obj(0.0, 0.02625, 0.0), obj(0.0, 0.05, 0.0))
check("virtual point pays 0.0 when balls are behind the finger",
      float(vtd(vtd_env, **vtd_kw)[0]) == 0.0, float(vtd(vtd_env, **vtd_kw)[0]))

# ---- 25. corridor_weight throttles Phase-1 continuation reward when drifting/stretching out
cor_env: FakeEnv = FakeEnv()
cor_env.set_objects(obj(0.02), obj(-0.02))
cor_cycle = rw.CycleSwapHoldReward(None, cor_env)
cor_cycle.reset(None)
cor_env.reward_manager = FakeRM(cor_cycle)
cor_spin = rw.SpinAngleReward(None, cor_env)
cor_spin.reset(None)
cor_cycle(cor_env)
cor_spin(cor_env)
check("corridor_weight is 1.0 at centered rest pose",
      abs(float(cor_cycle.corridor_weight[0]) - 1.0) < 1e-6, float(cor_cycle.corridor_weight[0]))
# Drift midpoint by +3 cm (> center_drift_tolerance=0.022) during Phase 1 -> corridor_weight = 0.0
cor_cycle.phase_idx[0] = 1
cor_env.set_objects(obj(0.03, y=-0.33), obj(0.03, y=-0.37))  # midpoint shifted, rotated 90 deg
cor_cycle(cor_env)
paid_drifted: float = float(cor_spin(cor_env, continuation_reward_per_rad=10.0)[0])
check("corridor_weight drops to 0.0 when center_drift exceeds tolerance",
      float(cor_cycle.corridor_weight[0]) == 0.0, float(cor_cycle.corridor_weight[0]))
check("out-of-corridor Phase-1 rotation pays only base angle delta (no continuation bonus)",
      abs(paid_drifted - (math.pi / 2)) < 1e-4, paid_drifted)
# corridor_center_tol caps center_w inside the 26.25mm cliff even when center_drift_tolerance=0.030
cor_cap_env: FakeEnv = FakeEnv()
cor_cap_env.set_objects(obj(0.02), obj(-0.02))
cor_cap_cycle = rw.CycleSwapHoldReward(None, cor_cap_env)
cor_cap_cycle.reset(None)
cor_cap_cycle(cor_cap_env, center_drift_tolerance=0.030, corridor_center_tol=0.022)
cor_cap_env.set_objects(obj(0.024, y=-0.33), obj(0.024, y=-0.37))  # 24mm drift > 22mm cap (< 30mm gate)
cor_cap_cycle(cor_cap_env, center_drift_tolerance=0.030, corridor_center_tol=0.022)
check("corridor_center_tol zeros corridor_weight at 24mm even with 30mm gate",
      float(cor_cap_cycle.corridor_weight[0]) == 0.0, float(cor_cap_cycle.corridor_weight[0]))

# ---- 26. phase0_reward_per_rad boosts in-corridor Phase-0 spin and blocks out-of-corridor / terminated steps
p0_env: FakeEnv = FakeEnv()
p0_env.set_objects(obj(0.02), obj(-0.02))
p0_cycle = rw.CycleSwapHoldReward(None, p0_env)
p0_cycle.reset(None)
p0_env.reward_manager = FakeRM(p0_cycle)
p0_spin = rw.SpinAngleReward(None, p0_env)
p0_spin.reset(None)
p0_cycle(p0_env)
p0_spin(p0_env, phase0_reward_per_rad=20.0 / math.pi)
# In-corridor CCW 90 deg rotation in Phase 0 -> pays (pi/2) * (1 + 20/pi)
p0_env.set_objects(obj(0.0, y=-0.35), obj(0.0, y=-0.39))
p0_cycle(p0_env)
paid_p0_ok: float = float(p0_spin(p0_env, phase0_reward_per_rad=20.0 / math.pi)[0])
expected_p0_ok: float = (math.pi / 2.0) * (1.0 + 20.0 / math.pi)
check("in-corridor Phase-0 rotation pays base + phase0_reward_per_rad",
      abs(paid_p0_ok - expected_p0_ok) < 1e-4, (paid_p0_ok, expected_p0_ok))
# Out-of-corridor Phase-0 rotation (center shifted +4 cm) -> corridor_weight == 0, no phase0 bonus
p0_env2: FakeEnv = FakeEnv()
p0_env2.set_objects(obj(0.02), obj(-0.02))
p0_cycle2 = rw.CycleSwapHoldReward(None, p0_env2)
p0_cycle2.reset(None)
p0_env2.reward_manager = FakeRM(p0_cycle2)
p0_spin2 = rw.SpinAngleReward(None, p0_env2)
p0_spin2.reset(None)
p0_cycle2(p0_env2)
p0_spin2(p0_env2, phase0_reward_per_rad=20.0 / math.pi)
p0_env2.set_objects(obj(0.04, y=-0.35), obj(0.04, y=-0.39))
p0_cycle2(p0_env2)
paid_p0_out: float = float(p0_spin2(p0_env2, phase0_reward_per_rad=20.0 / math.pi)[0])
check("out-of-corridor Phase-0 rotation pays base delta only (no phase0 bonus)",
      abs(paid_p0_out - (math.pi / 2.0)) < 1e-4, paid_p0_out)
# Terminated step pays 0 even when progress jumps
p0_env2.reset_terminated[0] = True
p0_env2.set_objects(obj(-0.02), obj(0.02))
p0_cycle2(p0_env2)
paid_p0_term: float = float(p0_spin2(p0_env2, phase0_reward_per_rad=20.0 / math.pi)[0])
check("terminated step pays 0 for phase0_reward_per_rad", paid_p0_term == 0.0, paid_p0_term)

# ---- 27. Built-in pi-wrap unwrapping eliminates 181-deg atan2 deadlock while rejecting CW
wrap_env: FakeEnv = FakeEnv()
wrap_env.set_objects(obj(0.02), obj(-0.02))
wrap_cycle = rw.CycleSwapHoldReward(None, wrap_env)
wrap_cycle.reset(None)
wrap_cycle(wrap_env, swap_angle_tolerance=0.1, target_distance_tolerance=0.01)
# First pass through +pi/2 (CCW) so reached_half=True
wrap_env.set_objects(obj(0.0, y=-0.35), obj(0.0, y=-0.39))
wrap_cycle(wrap_env, swap_angle_tolerance=0.1, target_distance_tolerance=0.01)
# Overshoot +pi by 0.04 rad (182.3 deg -> atan2 wraps to -3.1016 rad!)
over_ang: float = math.pi + 0.04
for _ in range(5):
    wrap_env.set_objects(
        obj(0.02 * math.cos(over_ang), -0.37 + 0.02 * math.sin(over_ang)),
        obj(-0.02 * math.cos(over_ang), -0.37 - 0.02 * math.sin(over_ang)),
    )
    wrap_cycle(wrap_env, swap_angle_tolerance=0.1, target_distance_tolerance=0.01)
check("pi-wrap unwrapping completes phase even when overshooting +pi by 0.04 rad",
      int(wrap_cycle.phase_num[0]) == 1, int(wrap_cycle.phase_num[0]))
# Clockwise approach (-pi + 0.02 without reaching +pi/2) must STILL be rejected!
wrap_env_cw: FakeEnv = FakeEnv()
wrap_env_cw.set_objects(obj(0.02), obj(-0.02))
wrap_cycle_cw = rw.CycleSwapHoldReward(None, wrap_env_cw)
wrap_cycle_cw.reset(None)
wrap_cycle_cw(wrap_env_cw, swap_angle_tolerance=0.1, target_distance_tolerance=0.01)
for _ in range(6):
    cw_over: float = -(math.pi - 0.02)
    wrap_env_cw.set_objects(
        obj(0.02 * math.cos(cw_over), -0.37 + 0.02 * math.sin(cw_over)),
        obj(-0.02 * math.cos(cw_over), -0.37 - 0.02 * math.sin(cw_over)),
    )
    wrap_cycle_cw(wrap_env_cw, swap_angle_tolerance=0.1, target_distance_tolerance=0.01)
check("pi-wrap unwrapping still rejects clockwise rotation",
      int(wrap_cycle_cw.phase_num[0]) == 0, int(wrap_cycle_cw.phase_num[0]))

# ---- 22. SpinAngleReward(continue_all_phases=True) & PhaseStallPenalty ----
spin_mt = rw.SpinAngleReward(None, env)
spin_mt._cycle = cycle
spin_mt.reset(None)
cycle.phase_num[0] = 2
cycle.phase_idx[0] = 0
cycle.phase_progress[0] = 0.0
spin_mt(env, phase0_reward_per_rad=10.0, continuation_reward_per_rad=50.0, continue_all_phases=True)
cycle.phase_progress[0] = 0.2
r_p2_cont: float = float(
    spin_mt(env, phase0_reward_per_rad=10.0, continuation_reward_per_rad=50.0, continue_all_phases=True)[0]
)
# Expected: 0.2 * (1 + 50.0) = 10.2 (uses continuation_reward_per_rad on phase_num==2, not phase0)
check("spin continue_all_phases pays continuation rate on phase_num=2 (phase_idx=0)",
      abs(r_p2_cont - 10.2) < 1e-4, r_p2_cont)

stall = rw.PhaseStallPenalty(None, env)
stall._cycle = cycle
stall.reset(None)
env.step_dt = 0.05
cycle.phase_num[0] = 1
cycle.hold_count = torch.zeros(1, dtype=torch.int32)
cycle.phase_progress[0] = 0.0
stall(env, grace_time_s=0.15, min_progress_rad=0.05)  # rebase prev_phase_num=1
# grace_time_s=0.15 -> grace_steps=3
s1: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
s2: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
s3: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
check("stall penalty is 0 during grace period", s1 == 0.0 and s2 == 0.0 and s3 == 0.0, (s1, s2, s3))
# Holding in-gate pauses stall counter
cycle.hold_count[0] = 2
s_hold: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
check("stall penalty pauses during hold_count > 0", s_hold == 0.0, s_hold)
# Next non-hold stalled step exceeds grace_steps=3 -> fires 1.0
cycle.hold_count[0] = 0
s4: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
check("stall penalty fires after grace period", s4 == 1.0, s4)
# Advancing progress resets stall counter to 0
cycle.phase_progress[0] = 0.1
s_adv: float = float(stall(env, grace_time_s=0.15, min_progress_rad=0.05)[0])
check("stall penalty resets on directed_progress advance", s_adv == 0.0, s_adv)

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all reward term tests passed")
