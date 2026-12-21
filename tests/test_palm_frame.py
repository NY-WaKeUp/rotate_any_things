"""Tests for ``palm_frame_positions`` (torch only -- no mjlab/warp/mujoco).

The projection is `R(q)^T (p - palm_p)`; getting the conjugation backwards yields a
plausible-looking but wrong frame (it produced 0.15 m coordinates for balls sitting on the
palm face). These tests pin the direction of the rotation with synthetic quaternions whose
effect is known analytically.

Run: .venv/bin/python tests/test_palm_frame.py
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
MD = _ROOT / "src/rotate_any_things/tasks/rotate_multi/mdp"
if not MD.is_dir():
    MD = Path(__file__).resolve().parent

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        FAILS.append(name)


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


PREFIX = "rotate_any_things.tasks.rotate_multi.mdp"
load(PREFIX + ".utils", "utils.py")
pkg_root = next((p for p in (MD, *MD.parents) if (p / "constants.py").is_file()), None)
if pkg_root is not None:
    spec = importlib.util.spec_from_file_location(
        "rotate_any_things.constants", pkg_root / "constants.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rotate_any_things.constants"] = mod
    spec.loader.exec_module(mod)
wb = load(PREFIX + ".workspace_box", "workspace_box.py")


class _Data:
    """Robot-like data: body arrays carry a body axis, as in mjlab (``[B, n_bodies, 4]``)."""

    def __init__(self, pos, quat):
        self.body_link_pos_w = pos
        self.body_link_quat_w = quat
        # Object entities report [B, 3] (no body axis), as mjlab does for root_link_pos_w.
        self.root_link_pos_w = pos.reshape(pos.shape[0], 3)


class _Entity:
    def __init__(self, pos, quat=None):
        b = pos.shape[0]
        q = quat if quat is not None else torch.zeros(b, 4)
        q = q.reshape(b, 1, 4)  # one body
        self.data = _Data(pos.reshape(b, 1, 3), q)

    def find_bodies(self, patterns):
        return [0], ["robot0:palm"]


class _Scene(dict):
    def __init__(self, origins):
        super().__init__()
        self.env_origins = origins


class FakeEnv:
    """Minimal stand-in: palm pose + two objects, all in world coordinates."""

    def __init__(self, palm_pos, palm_quat, origins, obj_world):
        self.num_envs = palm_pos.shape[0]
        self.device = palm_pos.device
        self.scene = _Scene(origins)
        self.scene["robot"] = _Entity(palm_pos, palm_quat)
        for i, p in enumerate(obj_world):
            self.scene[f"object_{i + 1}"] = _Entity(p)


def quat_x(angle):
    return torch.tensor([math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0])


def quat_y(angle):
    return torch.tensor([math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0])


def quat_z(angle):
    return torch.tensor([math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])


# ---- identity rotation, palm at the env origin: the projection is a pure translation
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    origins=torch.zeros(1, 3),
    obj_world=[torch.tensor([[0.01, -0.04, 0.08]])],
)
out = wb.palm_frame_positions(env, ("object_1",))
check("identity rotation is a translation", torch.allclose(
    out, torch.tensor([[[0.01, -0.04, 0.08]]]), atol=1e-6), out)

# ---- palm rotated +90 deg about x: a point at +y in world is -z in the palm frame.
# R_x(90) maps palm y -> world z, so world +y came from palm -z... use a point on the
# palm's local +z axis: world (0, -1, 0) when the palm is rotated +90 about x.
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=quat_x(math.pi / 2).reshape(1, 4),
    origins=torch.zeros(1, 3),
    obj_world=[torch.tensor([[0.0, -1.0, 0.0]])],
)
out = wb.palm_frame_positions(env, ("object_1",))[0, 0]
check("R_x(90): world -y is palm +z", torch.allclose(
    out, torch.tensor([0.0, 0.0, 1.0]), atol=1e-6), out)

# ---- palm rotated +90 deg about y: R_y(90) sends palm +x to world -z, so world +z
# came from palm -x
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=quat_y(math.pi / 2).reshape(1, 4),
    origins=torch.zeros(1, 3),
    obj_world=[torch.tensor([[0.0, 0.0, 1.0]])],
)
out = wb.palm_frame_positions(env, ("object_1",))[0, 0]
check("R_y(90): world +z is palm -x", torch.allclose(
    out, torch.tensor([-1.0, 0.0, 0.0]), atol=1e-6), out)

# ---- palm rotated +90 deg about z: R_z(90) sends palm +y to world -x, so world +x
# came from palm -y
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=quat_z(math.pi / 2).reshape(1, 4),
    origins=torch.zeros(1, 3),
    obj_world=[torch.tensor([[1.0, 0.0, 0.0]])],
)
out = wb.palm_frame_positions(env, ("object_1",))[0, 0]
check("R_z(90): world +x is palm -y", torch.allclose(
    out, torch.tensor([0.0, -1.0, 0.0]), atol=1e-6), out)

# ---- the env origin is subtracted from the palm, not from the object twice.
# Two envs 1 m apart must produce identical palm-frame coordinates.
palm_q = quat_x(math.pi / 2).reshape(1, 4).repeat(2, 1)
env = FakeEnv(
    palm_pos=torch.tensor([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]]),
    palm_quat=palm_q,
    origins=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    obj_world=[
        torch.tensor([[0.01, -0.05, 0.52], [1.01, -0.05, 0.52]]),
        torch.tensor([[0.02, -0.06, 0.53], [1.02, -0.06, 0.53]]),
    ],
)
out = wb.palm_frame_positions(env, ("object_1", "object_2"))
check("both envs project identically", torch.allclose(out[0], out[1], atol=1e-6), out)

# ---- a ball resting on the palm face lands inside the box
R = wb.BAODING_BALL_RADIUS
rest = torch.tensor([[0.0, wb.PALM_FACE_LOCAL_Y - R - 0.001, 0.080]])
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    origins=torch.zeros(1, 3),
    obj_world=[rest, rest + torch.tensor([[0.056, 0.0, 0.0]])],
)
rep = wb.DEFAULTS.evaluate(wb.palm_frame_positions(env, ("object_1", "object_2")))
check("rest pose is inside the box", not bool(rep.any_out[0]), rep)

# ---- a ball lifted 10 cm off the palm face is outside (lifted off the hand)
lifted = rest.clone()
lifted[0, 1] += 0.15  # z_max sits ~13 cm above the rest pose
env = FakeEnv(
    palm_pos=torch.zeros(1, 3),
    palm_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    origins=torch.zeros(1, 3),
    obj_world=[lifted, rest],
)
rep = wb.DEFAULTS.evaluate(wb.palm_frame_positions(env, ("object_1", "object_2")))
# The pair tests measure the true 3D distance, so lifting one ball also
# registers a pair violation. What matters here is that the normal axis catches it.
check("lifted 15 cm trips the normal-axis bound", bool(rep.spin_high[0]), rep)

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all palm frame tests passed")
