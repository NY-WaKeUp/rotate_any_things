"""RotateAnyThings 任务的观测。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import matrix_from_quat

from rotate_any_things.tasks.rotate_multi.mdp.utils import to_env_frame

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def objects_pose(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
) -> torch.Tensor:
    """拼接后的环境局部系位姿（位置 + 连续 6D 旋转）[B, 9 * num_objects]。

    位置相对 env 原点表达，与机器人自身的观测口径一致。若直接喂绝对世界坐标，
    会把 env 网格偏移（在 0.75 m 间距的 512 env 布局中约 8 m）泄漏给策略，
    并使最外侧环境的取值超出 ``clipObservations=5.0``。
    """
    poses: list[torch.Tensor] = []
    for name in object_names:
        pos: torch.Tensor = to_env_frame(env, env.scene[name].data.root_link_pos_w)
        rot_mat: torch.Tensor = matrix_from_quat(
            env.scene[name].data.root_link_quat_w
        )
        rot6d: torch.Tensor = rot_mat[:, :, :2].reshape(env.num_envs, 6)
        poses.append(torch.cat([pos, rot6d], dim=-1))
    return torch.cat(poses, dim=-1)


def objects_lin_vel(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
) -> torch.Tensor:
    """所有被操作物体的拼接线速度 [B, 3 * num_objects]。

    速度对坐标系平移不变，所以不需要做坐标转换。
    """
    return torch.cat(
        [env.scene[name].data.root_link_lin_vel_w for name in object_names], dim=-1
    )


def objects_ang_vel(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
) -> torch.Tensor:
    """所有被操作物体的拼接角速度 [B, 3 * num_objects]。"""
    return torch.cat(
        [env.scene[name].data.root_link_ang_vel_w for name in object_names], dim=-1
    )
