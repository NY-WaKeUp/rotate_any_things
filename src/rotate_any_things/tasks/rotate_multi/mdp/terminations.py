"""终止函数。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    WorkspaceBox,
    evaluate_task_box,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def objects_out_of_bounds(
    env: ManagerBasedRlEnv,
    object_names: tuple[str, ...] = ("object_1", "object_2"),
    box: WorkspaceBox = DEFAULTS,
) -> torch.Tensor:
    """任一物体掉出掌心工作区盒、或两球整体滑走时终止。

    判界在 palm 系、以 episode 起点的两球中点为原点，投影到 pair 轴与自旋轴
    （task frame 口径；）。``box`` 给出阈值，默认取
    ``WorkspaceBox`` 的基线值。
    """
    return evaluate_task_box(env, object_names, box).any_out
