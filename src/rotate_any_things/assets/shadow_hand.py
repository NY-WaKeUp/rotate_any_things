"""Shadow Hand asset configuration for mjlab."""

from __future__ import annotations

import math
import os
import re
from functools import lru_cache
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ASSETS_ROOT = Path(__file__).resolve().parents[3] / "assets" / "shadow_hand"
SHADOW_HAND_XML = ASSETS_ROOT / "assets" / "shadow_hand.xml"

HAND_MOUNT_BODY = "robot0:hand mount"

# 手起始位姿：p = (0, 0, 0.5)，r = 绕 X 轴下倾 15°。
# 注意：mjlab 对 fixed-base 实体会把整棵 MJCF 挂到一个 `mocap_base` mocap body 下，
# 并用 EntityCfg.init_state 覆盖该根体位姿 —— 所以手的世界位姿必须写在这里，
# 而 `robot0:hand mount` 自身的局部 pos 必须清零（见 get_shadow_hand_spec）。
HAND_INIT_POS: tuple[float, float, float] = (0.0, 0.0, 0.5)
HAND_TILT_RAD = math.pi / 12.0

# 被动关节（没有 actuator，只由耦合/弹簧驱动）不应参与动作缩放。
_PASSIVE_JOINT_PATTERN = re.compile(r"^robot0:(FF|MF|RF|LF)J0$")

# Joint PD parameters ported from shared.xml.
SHADOW_HAND_ACTUATORS = (
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:WRJ1",),
        stiffness=5.0,
        damping=0.5,
        effort_limit=4.785,
        armature=0.005,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:WRJ0",),
        stiffness=5.0,
        damping=0.5,
        effort_limit=2.175,
        armature=0.005,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:(FFJ3|FFJ2|MFJ3|MFJ2|RFJ3|RFJ2|LFJ4|LFJ3|LFJ2)",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=0.9,
        armature=0.001,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:(FFJ1|MFJ1|RFJ1|LFJ1)",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=0.7245,
        armature=0.001,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:THJ4",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=2.3722,
        armature=0.001,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:THJ3",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=1.45,
        armature=0.001,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:(THJ2|THJ1)",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=0.99,
        armature=0.001,
    ),
    BuiltinPositionActuatorCfg(
        target_names_expr=("robot0:THJ0",),
        stiffness=1.0,
        damping=0.1,
        effort_limit=0.81,
        armature=0.001,
    ),
)


@lru_cache(maxsize=1)
def actuated_joint_limits() -> dict[str, tuple[float, float]]:
    """Actuated joint limits read from the MJCF (passive/coupled joints excluded)."""
    spec = mujoco.MjSpec.from_file(str(SHADOW_HAND_XML))
    limits: dict[str, tuple[float, float]] = {}
    for jnt in spec.joints:
        if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if _PASSIVE_JOINT_PATTERN.match(jnt.name):
            continue
        low, high = float(jnt.range[0]), float(jnt.range[1])
        if high <= low:
            continue
        limits[jnt.name] = (low, high)
    if not limits:
        raise RuntimeError(f"No actuated joint limits found in {SHADOW_HAND_XML}")
    return limits


# Actuated joints only (passive/coupled FFJ0 & MFJ0 & RFJ0 & LFJ0 excluded), e.g. for
# joint-reset terms that must not fight the equality constraints.
SHADOW_HAND_JOINT_NAMES: tuple[str, ...] = tuple(sorted(actuated_joint_limits()))

# --- 半握预抓初始位姿（rest 基线关节角表）---
# 半握 rest 角作为开局与 reset 基线；按 ShadowHand 主动关节定义标定。
#
# 关节映射：FF/MF/RF/LF 的 J1=MCP 屈曲，J2=PIP 屈曲，J3=外展；LFJ4=DIP；
# THJ0/THJ3=拇指对掌屈曲。未匹配到的被动耦合关节 J0 取默认 0.0。
_REST_HALF_GRIP: dict[str, float] = {
    r"robot0:LFJ2": 0.45,
    r"robot0:LFJ4": 0.25,
    r"robot0:[FMRL]FJ1": 0.45,
    r"robot0:[FMR]FJ2": 0.55,
    r"robot0:[FMRL]FJ3": 0.0,
    r"robot0:THJ0": -0.35,
    r"robot0:THJ3": 0.45,
    r"robot0:THJ[124]": 0.0,
    r"robot0:WRJ[01]": 0.0,
}


def _rest_mid() -> dict[str, float]:
    """半握备选：各主动角取关节范围中点（即动作 0 的中性位），零新增标定。"""
    return {
        name: 0.5 * (lo + hi) for name, (lo, hi) in actuated_joint_limits().items()
    }


def _resolve_rest_pose() -> dict[str, float]:
    """按环境变量 ``RAT_REST_POSE`` 解析开局/rest 基线关节角。

    - ``none``（默认）：全部 0.0，手指完全伸直张开，维持历史行为；
    - ``half_grip``：半握预抓握表（见 ``_REST_HALF_GRIP``）；
    - ``mid``：关节范围中点半握。
    """
    preset: str = os.environ.get("RAT_REST_POSE", "none").lower()
    if preset == "none":
        return {".*": 0.0}
    if preset == "mid":
        return _rest_mid()
    if preset == "half_grip":
        return dict(_REST_HALF_GRIP)
    raise ValueError(
        f"未知 RAT_REST_POSE={preset!r}，可选 none|half_grip|mid"
    )


def get_shadow_hand_spec() -> mujoco.MjSpec:
    """Load Shadow Hand MJCF, zeroing the root-body offset so init_state owns the pose."""
    if not SHADOW_HAND_XML.exists():
        raise FileNotFoundError(f"Shadow Hand XML not found: {SHADOW_HAND_XML}")
    spec = mujoco.MjSpec.from_file(str(SHADOW_HAND_XML))

    # mujoco_warp MULTICCD requires zero geom margin.
    for geom in spec.geoms:
        geom.margin = 0.0
    if spec.default and spec.default.geom:
        spec.default.geom.margin = 0.0

    # Remove XML-defined actuators so mjlab's BuiltinPositionActuatorCfg controls them cleanly.
    for act in list(spec.actuators):
        spec.delete(act)

    # The MJCF was exported from an OpenAI-gym asset and carries an arbitrary root offset
    # pos="1 1.25 0.15". mjlab re-parents this body under its own `mocap_base` body, whose
    # pose comes from EntityCfg.init_state, so the leftover offset must be cleared or the
    # hand ends up at (1, 1.25, 0.65). The rotation (euler="1.5708 0 3.14159") is kept:
    # init_state stacks the 15 deg downward tilt on top of it.
    hand_mount = spec.body(HAND_MOUNT_BODY)
    if hand_mount is not None:
        hand_mount.pos = (0.0, 0.0, 0.0)

    return spec


def get_shadow_hand_cfg() -> EntityCfg:
    """Return mjlab EntityCfg for the Shadow Hand."""
    half_tilt = 0.5 * HAND_TILT_RAD
    return EntityCfg(
        spec_fn=get_shadow_hand_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=HAND_INIT_POS,
            rot=(math.cos(half_tilt), math.sin(half_tilt), 0.0, 0.0),
            joint_pos=_resolve_rest_pose(),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=SHADOW_HAND_ACTUATORS,
            soft_joint_pos_limit_factor=0.95,
        ),
    )
