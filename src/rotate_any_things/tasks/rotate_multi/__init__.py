import os

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task

from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.tasks.rotate_multi.env_cfg import (
    shadow_hand_baoding_env_cfg,
    shadow_hand_pair_env_cfg,
)

# mjlab's task registry requires an RSL-RL runner config in this slot, but RotateAnyThings
# trains with rl_games (see tasks/rotate_multi/rl_games_cfg.py; scripts/train.py). This entry
# is metadata only and is never used to build a runner -- do not pass it to mjlab's own
# train/play scripts, they would train an RSL-RL runner against the rl_games env wrapper.
_RL_CFG_PLACEHOLDER = RslRlOnPolicyRunnerCfg()

register_mjlab_task(
    task_id="RotateAnyThings-ShadowHand-Baoding-v0",
    env_cfg=shadow_hand_baoding_env_cfg(),
    play_env_cfg=shadow_hand_baoding_env_cfg(play=True),
    rl_cfg=_RL_CFG_PLACEHOLDER,
)

# Pair scale target R_ball (m). Default = baoding ball R (26.25 mm).
# Scale uses geometric mean R_* = sqrt(R_in * R_circ); s = RAT_PAIR_R / R_*.
# Escape hatch: `RAT_PAIR_R=0.03`. Pure in/circ paths removed (AABB vs sphere mismatch).
_pair_r: float = float(os.environ.get("RAT_PAIR_R", str(BAODING_BALL_RADIUS)))
# pair 沿掌长方向的落点：默认 0.080（掌远端，与 baoding 一致）。`RAT_PAIR_CZ=0.06` 可退腕侧。
_pair_cz: float = float(os.environ.get("RAT_PAIR_CZ", "0.08"))

# 任意物件对：`RAT_PAIR="torus,apple" rotate-train --task ...-PairCustom-v0` 即可试
# 目录里任一物件（contactdb_objects / ycb_objects 里的名字直接可用，超 R 的自动缩小）。
_custom_pair: tuple[str, str] = ("cube", "strawberry")
_env_pair: str = os.environ.get("RAT_PAIR", "").strip()
if _env_pair:
    _parts: list[str] = [p.strip() for p in _env_pair.split(",")]
    if len(_parts) != 2 or not all(_parts):
        raise ValueError("RAT_PAIR 需要形如 'torus,apple'，收到 %r" % (_env_pair,))
    _custom_pair = (_parts[0], _parts[1])

register_mjlab_task(
    task_id="RotateAnyThings-ShadowHand-PairCustom-v0",
    env_cfg=shadow_hand_pair_env_cfg(
        _custom_pair, pair_target_r=_pair_r, pair_center_z=_pair_cz
    ),
    play_env_cfg=shadow_hand_pair_env_cfg(
        _custom_pair, play=True, pair_target_r=_pair_r, pair_center_z=_pair_cz
    ),
    rl_cfg=_RL_CFG_PLACEHOLDER,
)

# 物件对（非球体）任务：两个同/不同小物件绕掌面法线互换位置。摆放与工作区盒都按
# 包围盒实测尺寸，换物件只需改这个 tuple。
# BottlePair 细长比 2.27，历史验证 R=0.020（55.5 mm / 0.165 kg）为合理尺度；
# PyramidPair 保持默认 R=0.02625（与 CubePair 同尺度 39.9 mm / 61.4 g，配合凸包支撑落位防吞入）。
# 显式传 RAT_PAIR_R 时仍按环境变量覆盖。
_PAIR_DEFAULT_R: dict[str, float] = {
    "BottlePair": 0.020,
}
_env_pair_r_set: bool = "RAT_PAIR_R" in os.environ and bool(os.environ["RAT_PAIR_R"].strip())
for _task_suffix, _pair in (
    ("CylinderPair", ('cylinder', 'cylinder')),
    ("CubePair", ('cube', 'cube')),
    ("BottlePair", ('bottle', 'bottle')),
    ("CylCubePair", ('cylinder', 'cube')),
    ("StrawberryPair", ('strawberry', 'strawberry')),
    ("PearPair", ('pear', 'pear')),
    ("PyramidPair", ('pyramid', 'pyramid')),
):
    _target_r: float = (
        _pair_r if _env_pair_r_set else _PAIR_DEFAULT_R.get(_task_suffix, _pair_r)
    )
    register_mjlab_task(
        task_id=f"RotateAnyThings-ShadowHand-{_task_suffix}-v0",
        env_cfg=shadow_hand_pair_env_cfg(
            _pair, pair_target_r=_target_r, pair_center_z=_pair_cz
        ),
        play_env_cfg=shadow_hand_pair_env_cfg(
            _pair, play=True, pair_target_r=_target_r, pair_center_z=_pair_cz
        ),
        rl_cfg=_RL_CFG_PLACEHOLDER,
    )
