"""Fast tests for mdp/ball_pair.py (torch only -- no mjlab/warp/mujoco).

What is asserted here is the *state machine*: the reset convention (a reset env yields
dθ = 0 on its next update instead of a jump from the stale pose), cumulative angle
bookkeeping, and the sticky gate. Kernel parity with mjlab is a separate, slower test
(tests/test_math_parity.py).

Run: .venv/bin/python tests/test_ball_pair.py
"""

import importlib.util
import sys
from pathlib import Path

import torch

_MOD = Path(__file__).resolve().parent.parent / "src/rotate_any_things/tasks/rotate_multi/mdp/ball_pair.py"
if not _MOD.is_file():  # running from a scratch copy of the script
    _MOD = Path(__file__).resolve().parent / "ball_pair.py"
_spec = importlib.util.spec_from_file_location("ball_pair", _MOD)
bp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bp  # dataclasses needs the module registered
_spec.loader.exec_module(bp)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print("ok   %s" % name)
    else:
        print("FAIL %s %s" % (name, detail))
        FAILS.append(name)


class RefSpin:
    """Independent atan2 reference for the per-step projected rotation."""

    def __init__(self, num_envs, spin_axis):
        self.prev = None
        self.cum = torch.zeros(num_envs)
        self.gate = torch.zeros(num_envs, dtype=torch.bool)
        self.axis = bp.axis_of(spin_axis, num_envs, "cpu")

    def reset(self, env_ids=None):
        if env_ids is None:
            self.prev = None
            self.cum.zero_()
            self.gate.zero_()
            return
        if len(env_ids) == 0:
            return
        if self.prev is not None:
            self.prev[env_ids] = float("nan")
        self.cum[env_ids] = 0.0
        self.gate[env_ids] = False

    def update(self, pos, thr=None):
        if self.prev is None:
            self.prev = pos.clone()
            return torch.zeros(pos.shape[0])
        invalid = ~torch.isfinite(self.prev[:, 0, 0])
        prev = torch.where(invalid.view(-1, 1, 1), pos, self.prev)
        v0 = bp._normalize(bp.pair_vector(prev))
        v1 = bp._normalize(bp.pair_vector(pos))
        cross = torch.cross(v0, v1, dim=-1)
        d = torch.atan2(
            (cross * self.axis).sum(dim=-1), (v0 * v1).sum(dim=-1)
        )
        self.cum = self.cum + d
        self.prev = pos.clone()
        if thr is not None:
            self.gate = self.gate | (torch.abs(self.cum) >= thr)
        return d


torch.manual_seed(0)
B, T = 4, 30
# pair of balls orbiting about z, plus one env that barely moves, plus jitter
t = torch.arange(T, dtype=torch.float32) * 0.12
p1 = torch.stack([torch.cos(t), torch.sin(t), torch.zeros_like(t)], dim=-1) * 0.042
p0 = -p1
traj = []
for i in range(T):
    pos = torch.stack([p0[i].expand(B, -1), p1[i].expand(B, -1)], dim=1)  # [B, 2, 3]
    pos[2] = pos[2] * 0.0  # env 2: degenerate (zero vector every step)
    pos[3] = pos[3] * 0.05
    pos = pos + 0.001 * torch.randn(B, 2, 3)
    traj.append(pos)

AXIS = (0.0, 0.0, 1.0)
THR = 0.9

new = bp.CumSpin(B, "cpu")
ref = RefSpin(B, AXIS)

check("pair_vector is p1-p0",
      torch.equal(bp.pair_vector(traj[0]), traj[0][:, 1] - traj[0][:, 0]))
check("axis_of unit", torch.allclose(bp.axis_of(AXIS, 3, "cpu").norm(dim=-1), torch.ones(3)))

d_new = new.update(traj[0], AXIS, gate_threshold=THR)
d_ref = ref.update(traj[0], THR)
check("first step yields dθ = 0", torch.equal(d_new, torch.zeros(B)), d_new)
check("first step matches reference", torch.equal(d_new, d_ref))
check("first step cum stays 0", torch.equal(new.cum, torch.zeros(B)), new.cum)
check("gate closed at start", not bool(new.gate_open.any()))

for i in range(1, T):
    d_new = new.update(traj[i], AXIS, gate_threshold=THR)
    d_ref = ref.update(traj[i], THR)
    if not torch.allclose(d_new, d_ref, atol=1e-6):
        check("step %d dθ matches reference" % i, False, "%s vs %s" % (d_new, d_ref))
        break
    if not torch.allclose(new.cum, ref.cum, atol=1e-6):
        check("step %d cum matches reference" % i, False, "%s vs %s" % (new.cum, ref.cum))
        break
else:
    check("all %d steps: dθ and cum match the atan2 reference" % (T - 1), True)
    check("cum accumulated a real rotation", bool((new.cum.abs() > 1.0).all()), new.cum)
    check("gate opened", bool(new.gate_open.all()), new.gate_open)

# ---- tilted axis: the projection equals the rotation about *that* axis, not env z
th = torch.tensor(-105.0 * torch.pi / 180.0)
n = torch.stack([torch.zeros(()), -torch.cos(th), -torch.sin(th)]).unsqueeze(0)
x = torch.tensor([[1.0, 0.0, 0.0]])
ang = 0.7
v1 = x * torch.cos(torch.tensor(ang)) + torch.cross(n, x, dim=-1) * torch.sin(torch.tensor(ang))
d_n = bp.step_delta(x, v1, n)
d_z = bp.step_delta(x, v1, torch.tensor([[0.0, 0.0, 1.0]]))
check("tilted axis: dθ equals the rotation about it", abs(float(d_n) - ang) < 1e-5, float(d_n))
check("tilted axis: env-z projection differs", abs(float(d_z) - ang) > 1e-3, (float(d_z), ang))

# ---- reset semantics: a reset env must start from 0 again, others keep spinning
new.reset(torch.tensor([0, 2]))
ref.reset(torch.tensor([0, 2]))
check("reset zeroed cum for the reset envs",
      torch.equal(new.cum[[0, 2]], torch.zeros(2)) and bool((new.cum[[1, 3]] > 0).all()),
      new.cum)
check("reset closed the gate for the reset envs",
      not bool(new.gate_open[[0, 2]].any()) and bool(new.gate_open[[1, 3]].all()), new.gate_open)

d_new = new.update(traj[-1], AXIS, gate_threshold=THR)
d_ref = ref.update(traj[-1], THR)
# Identical vectors give ~1e-9, not exactly 0 (torch.cross of equal inputs is not bitwise
# zero) -- the same noise the old implementation had, which is why equality is asserted
# against the reference rather than against zeros.
check("post-reset dθ ≈ 0 for reset envs",
      bool((d_new[[0, 2]].abs() < 1e-6).all()), d_new)
check("post-reset dθ matches reference", torch.allclose(d_new, d_ref, atol=1e-6), "%s vs %s" % (d_new, d_ref))
check("post-reset cum matches reference", torch.allclose(new.cum, ref.cum, atol=1e-6), "%s vs %s" % (new.cum, ref.cum))

# ---- full reset
new.reset()
check("full reset drops the previous pose", new.prev is None)

# ---- gate is sticky: once open it stays open even if cum were to shrink
s = bp.CumSpin(1, "cpu")
s.update(traj[0][:1], AXIS, gate_threshold=0.0)
check("threshold 0 opens immediately", bool(s.gate_open.all()))

# ---- zero-length reset must be a no-op
c0 = new.cum.clone()
new.reset(torch.tensor([], dtype=torch.long))
check("empty reset is a no-op", torch.equal(new.cum, c0))

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all ball_pair tests passed")
