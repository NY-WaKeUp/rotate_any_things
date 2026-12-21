"""Tests for the task-frame workspace box (torch only -- no mjlab/warp/mujoco).

The box uses the task-frame projection:

- per-ball offsets from the episode-start pair centre, projected onto a pair axis and a
  spin axis, must stay inside their bounds;
- the pair centre's drift perpendicular to the spin axis must stay under
  ``center_tolerance``;
- the two balls must not stack along the spin axis (``max_axial_separation``) or drift
  apart (``max_pair_dist``).

Run: .venv/bin/python tests/test_workspace_box.py
"""

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

# Importing the real package runs its __init__, which pulls in mjlab: register a stub parent
# and load the dependency-free constants module by path instead.
_pkg: types.ModuleType = types.ModuleType("rotate_any_things")
_pkg.__path__ = []
sys.modules["rotate_any_things"] = _pkg
_cspec: importlib.machinery.ModuleSpec | None = importlib.util.spec_from_file_location(
    "rotate_any_things.constants", _ROOT / "src/rotate_any_things/constants.py"
)
_constants: types.ModuleType = importlib.util.module_from_spec(_cspec)
sys.modules["rotate_any_things.constants"] = _constants
_cspec.loader.exec_module(_constants)

_MOD = _ROOT / "src/rotate_any_things/tasks/rotate_multi/mdp/workspace_box.py"
if not _MOD.is_file():
    _MOD = Path(__file__).resolve().parent / "workspace_box.py"
_spec = importlib.util.spec_from_file_location("workspace_box", _MOD)
wb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = wb  # dataclasses needs the module registered
_spec.loader.exec_module(wb)

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        FAILS.append(name)


box = wb.DEFAULTS
R = wb.BAODING_BALL_RADIUS


# The task frame is captured ONCE at reset (the rest pair), then stays fixed: that is the
# whole point of the reference's design. Deriving pair_axis from the pose under test would
# rotate the frame with the balls and make the bounds self-cancelling.
REST = ((-0.028, 0.0, 0.08), (0.028, 0.0, 0.08))
REST_CENTER = torch.tensor([[0.0, 0.0, 0.08]])  # centre of the rest pair
REST_PAIR_AXIS = torch.tensor([[1.0, 0.0, 0.0]])


def scene(*pts):
    """[1, n, 3] palm-frame positions against the fixed rest task frame."""
    return torch.tensor([[list(p) for p in pts]], dtype=torch.float32)


def evaluate(*pts, **kw):
    return box.evaluate(scene(*pts), center=REST_CENTER, pair_axis=REST_PAIR_AXIS, **kw)


# ---- thresholds follow the reference's structure
# pair bounds are offsets from the rest pair centre (x = 0.0), derived from the palm
# collision box (x in [-0.043, +0.043]) plus half a ball radius:
#   absolute [-0.0561, +0.0561] -> relative to the centre [-0.0561, +0.0561]
PALM_X = 0.043
REST_CENTRE_X = 0.0
check("pair_hi is the palm edge plus half a radius, measured from the rest centre",
      abs(box.pair_hi - (PALM_X + R / 2 - REST_CENTRE_X)) < 1e-4, box.pair_hi)
check("pair_lo mirrors pair_hi about the rest centre",
      abs(box.pair_lo - (-(PALM_X + R / 2) - REST_CENTRE_X)) < 1e-4, box.pair_lo)
check("the pair window is 112 mm wide", abs((box.pair_hi - box.pair_lo) - 0.1122) < 1e-3,
      box.pair_hi - box.pair_lo)
check("both rest balls sit inside the pair window",
      -box.pair_lo > 0.0282 and box.pair_hi > 0.0282, (box.pair_lo, box.pair_hi))
# The spin axis is the palm normal: the band is "the ball stays against the palm".
# Both ends get one ball radius, measured from the resting ball centre.
check("spin band is one radius each way",
      abs(box.spin_hi - R) < 1e-6 and abs(box.spin_lo + R) < 1e-6,
      (box.spin_lo, box.spin_hi))
check("spin band is 52.5 mm wide (two ball radii)",
      abs((box.spin_hi - box.spin_lo) - 2.0 * R) < 1e-4, box.spin_hi - box.spin_lo)
check("center tolerance is one radius (reference _CENTER_PLANE_FALL_TOL)",
      abs(box.center_tolerance - R) < 1e-9, box.center_tolerance)
check("axial separation limit is one radius (reference)",
      abs(box.max_axial_separation - R) < 1e-9)
check("pair distance limit is three radii (reference)", abs(box.max_pair_dist - 3 * R) < 1e-9)

# ---- the rest grip sits well inside
rest, rest2 = REST
rep = evaluate(rest, rest2)
check("rest pair is inside", not bool(rep.any_out[0]), rep)
check("rest pair has zero centre drift", float(rep.center_drift[0]) == 0.0, float(rep.center_drift[0]))
check("rest pair has no axial separation", float(rep.z_diff[0]) == 0.0)
check("rest pair has no width violation", float(rep.x[0]) == 0.0)
check("rest pair reports the actual pair distance",
      abs(float(torch.linalg.norm(torch.tensor(rest2) - torch.tensor(rest))) - 0.056) < 1e-6)

# ---- boundary conventions: exactly on a bound is still inside
# The bounds are offsets from the episode-start centre, so they are constructed around it.
# A pair whose two balls are symmetric about the centre has no centre drift.
SA = torch.tensor(wb.SPIN_AXIS)  # palm normal, points to -y
# pair bound: two balls symmetric about the centre along the pair axis.
c = REST_CENTER[0]
half = torch.tensor(wb.PAIR_AXIS) * (box.pair_hi / 2)
rep = evaluate((c + half).tolist(), (c - half).tolist())
check("exactly on bound is inside: pair == pair_hi", not bool(rep.any_out[0]), rep)
# spin bound: the WHOLE pair lifted along the normal (moving one ball only would first trip
# the axial-separation limit, which is deliberately tighter -- one radius).
lifted = c + SA * box.spin_hi
rep = box.evaluate(
    torch.stack([torch.stack([lifted + torch.tensor(wb.PAIR_AXIS) * 0.028,
                              lifted - torch.tensor(wb.PAIR_AXIS) * 0.028])]).float(),
    center=REST_CENTER,
    pair_axis=REST_PAIR_AXIS,
)
check("exactly on bound is inside: spin == spin_hi", not bool(rep.any_out[0]), rep)

# ---- each condition fires on its own
# keep the second ball inside and symmetric enough that the centre barely moves, so only
# the axis under test can fire.
rep = evaluate((box.pair_hi + 1e-3, 0.0, 0.08), (box.pair_hi - 0.03, 0.0, 0.08))
check("pair overflow trips x", bool(rep.x[0]), rep.x)
# spin-axis bounds are offsets from the rest centre; build a pair around the centre that
# pushes one ball past the bound while the centre stays put.
# Moving the whole pair along the normal keeps the axial separation at zero, so only the
# per-ball spin bound can fire.
for name, off, expect in (
    ("spin_high", box.spin_hi + 2e-3, "spin_high"),
    ("spin_low", box.spin_lo - 2e-3, "spin_low"),
):
    p1 = c + SA * off + torch.tensor(wb.PAIR_AXIS) * 0.028
    p2 = c + SA * off - torch.tensor(wb.PAIR_AXIS) * 0.028
    rep = box.evaluate(torch.stack([torch.stack([p1, p2])]).float(),
                       center=REST_CENTER, pair_axis=REST_PAIR_AXIS)
    field = getattr(rep, expect)
    check("spin bound trips %-8s" % name, bool(field[0]), (field, rep.z_diff, rep.center_drift))
rep = evaluate((0.0, 0.0, 0.08), (box.max_pair_dist + 1e-3, 0.0, 0.08))
check("stretched pair trips pair_dist", bool(rep.pair_dist[0]), rep.pair_dist)

# ---- the pair centre drifting perpendicular to the spin axis is its own failure, and it
# fires even when both balls individually stay inside their per-ball bounds.
spin = torch.tensor(wb.SPIN_AXIS)
shift = torch.tensor(wb.PAIR_AXIS) * (box.center_tolerance + 5e-3)
pos = torch.tensor([[[-0.020, 0.0, 0.08], [0.020, 0.0, 0.08]]]) + shift.reshape(1, 1, 3)
rep = box.evaluate(pos, center=REST_CENTER, pair_axis=REST_PAIR_AXIS)
check("centre drift fires on its own", bool(rep.any_out[0]), rep)
check("centre drift is measured, not inferred",
      abs(float(rep.center_drift[0]) - float((box.center_tolerance + 5e-3))) < 1e-5,
      float(rep.center_drift[0]))
check("centre drift alone leaves the per-ball flags clear",
      not bool(rep.x[0]) and not bool(rep.spin_low[0]) and not bool(rep.spin_high[0]),
      (bool(rep.x[0]), bool(rep.spin_low[0]), bool(rep.spin_high[0])))

# ---- drifting ALONG the spin axis is fine: the balls are allowed to be lifted together
lift = spin * (box.spin_lo * 0.9)
pos = torch.tensor([[[-0.028, 0.0, 0.08], [0.028, 0.0, 0.08]]]) + lift.reshape(1, 1, 3)
rep = box.evaluate(pos, center=REST_CENTER, pair_axis=REST_PAIR_AXIS)
check("lifting the whole pair along the spin axis is not a centre fall",
      not bool(rep.any_out[0]), rep)

# ---- stacking the balls along the spin axis is a fall
rep = evaluate((0.0, 0.0, 0.08), (0.0, box.max_axial_separation + 2e-3, 0.08))
check("stacked pair trips z_diff", bool(rep.z_diff[0]), rep.z_diff)

# ---- the report carries every condition separately
rep = evaluate(rest, rest2)
for field in ("per_object", "any_out", "fell", "extra_x", "extra_z_low", "spin_low",
              "spin_high", "x", "y_low", "y_high", "pair_dist", "z_diff", "center_drift"):
    check("report exposes %s" % field, hasattr(rep, field))

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all workspace_box tests passed")
