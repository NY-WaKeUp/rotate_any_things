"""Slow parity check: ball_pair's copied numeric kernels vs the real mjlab ones.

ball_pair.py copies `normalize` / `axis_angle_from_quat` from `mjlab.utils.lab_api.math`
(BSD-3) so that the module and its fast tests stay importable without warp-lang (importing
mjlab pulls warp, which segfaults on ~1/3 of fresh interpreters on this host). This test
proves the copies are bit-identical to the originals, so "no numeric change" holds transitively.

Run (may need a retry on this host): .venv/bin/python tests/test_math_parity.py
"""

import importlib.util
import sys
from pathlib import Path

import torch

_MOD = Path(__file__).resolve().parent.parent / "src/rotate_any_things/tasks/rotate_multi/mdp/ball_pair.py"
if not _MOD.is_file():
    _MOD = Path(__file__).resolve().parent / "ball_pair.py"
_spec = importlib.util.spec_from_file_location("ball_pair", _MOD)
bp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bp  # dataclasses needs the module registered
_spec.loader.exec_module(bp)

from mjlab.utils.lab_api.math import axis_angle_from_quat as mm_axis_angle  # noqa: E402
from mjlab.utils.lab_api.math import normalize as mm_normalize  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply as mm_quat_apply  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        FAILS.append(name)


def _ref_quat_from_two(v0, v1, eps=1e-8):
    """quat_from_two_vectors_wxyz rebuilt on the *mjlab* kernels (the reference)."""
    v0_n = mm_normalize(v0, eps=eps)
    v1_n = mm_normalize(v1, eps=eps)
    dot = torch.clamp(torch.sum(v0_n * v1_n, dim=-1), -1.0, 1.0)
    cross = torch.cross(v0_n, v1_n, dim=-1)
    quat = torch.cat([(1.0 + dot).unsqueeze(-1), cross], dim=-1)
    anti = dot < (-1.0 + 1e-6)
    if anti.any():
        use_x = torch.abs(v0_n[:, 0]) < 0.9
        ref = torch.where(
            use_x.unsqueeze(-1),
            torch.tensor([1.0, 0.0, 0.0], dtype=v0.dtype).expand_as(v0_n),
            torch.tensor([0.0, 1.0, 0.0], dtype=v0.dtype).expand_as(v0_n),
        )
        axis = mm_normalize(torch.cross(v0_n, ref, dim=-1), eps=eps)
        anti_quat = torch.cat([torch.zeros_like(dot).unsqueeze(-1), axis], dim=-1)
        quat = torch.where(anti.unsqueeze(-1), anti_quat, quat)
    return mm_normalize(quat, eps=eps)


torch.manual_seed(0)

x = torch.randn(4096, 3)
same_norm = torch.equal(bp._normalize(x), mm_normalize(x)) and torch.equal(
    bp._normalize(torch.zeros(8, 3)), mm_normalize(torch.zeros(8, 3))
)
check("normalize bit-identical", same_norm)

q = torch.randn(4096, 4)
q[::7, 0] *= -1.0                              # exercise the w < 0 branch
q[::13] = torch.tensor([1.0, 0.0, 0.0, 0.0])   # identity (Taylor branch)
q[5] = torch.tensor([-1.0, 0.0, 0.0, 0.0])     # pi rotation
d_axis = (bp._axis_angle_from_quat(q) - mm_axis_angle(q)).abs().max()
check("axis_angle_from_quat bit-identical",
      torch.equal(bp._axis_angle_from_quat(q), mm_axis_angle(q)), d_axis)

qa = torch.randn(4096, 4)
qa = qa / qa.norm(dim=-1, keepdim=True)
vec = torch.randn(4096, 3)
check("quat_apply_wxyz bit-identical",
      torch.equal(bp.quat_apply_wxyz(qa, vec), mm_quat_apply(qa, vec)))

v0 = torch.randn(4096, 3)
v1 = torch.randn(4096, 3)
v1[::11] = -v0[::11]                            # anti-parallel branch
d_quat = (bp.quat_from_two_vectors_wxyz(v0, v1) - _ref_quat_from_two(v0, v1)).abs().max()
check("quat_from_two_vectors_wxyz bit-identical",
      torch.equal(bp.quat_from_two_vectors_wxyz(v0, v1), _ref_quat_from_two(v0, v1)), d_quat)

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("kernels are bit-identical to mjlab")
