"""RotateAnyThings 各 MDP 项共用的坐标系辅助函数。

mjlab 把 *全部* 机器人运动学量（``root_link_pos_w``、``site_pos_w`` 等）都报在
**环境局部系**里，即相对 ``env.scene.env_origins[env_id]``。物体则不同：它们的根状态
由 ``reset_object_pose_with_noise`` 写入时加上了 ``env.scene.env_origins``，所以
``object.root_link_pos_w`` 读回来是**世界系**坐标。

混用这两种坐标会静默地破坏所有移植自既有基线的手部相对阈值
（``x_min``/``x_max`` 掉落边界、小指半空间目标判定等）：在 512 env 网格中，
物体离掌心最多约 8 m，那些判定就不再是几何，而是 ``env_id`` 的函数。
下面所有函数都在环境局部系里比较。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg


def to_env_frame(env: ManagerBasedRlEnv, pos_w: torch.Tensor) -> torch.Tensor:
    """从世界系位置张量中减去各 env 的原点。

    接受 ``[B, 3]`` 或 ``[B, N, 3]``，并按相应维度广播每个 env 的原点。
    """
    origins = env.scene.env_origins
    while origins.dim() < pos_w.dim():
        origins = origins.unsqueeze(1)
    return pos_w - origins


def object_positions(
    env: ManagerBasedRlEnv, object_names: tuple[str, ...]
) -> torch.Tensor:
    """物体 root 位置，环境局部系，形状 ``[B, len(object_names), 3]``。"""
    pos_w = torch.stack(
        [env.scene[name].data.root_link_pos_w for name in object_names], dim=1
    )
    return to_env_frame(env, pos_w)


def site_positions(env: ManagerBasedRlEnv, cfg: SceneEntityCfg) -> torch.Tensor:
    """机器人 site 位置，环境局部系，形状 ``[B, len(cfg.site_ids), 3]``。"""
    robot = env.scene[cfg.name]
    return to_env_frame(env, robot.data.site_pos_w[:, cfg.site_ids])
