"""可行域可视化：手本体 + 浅蓝色的工作区。

目标是回答"球可以待在哪里"，不是看球掉落。画面里：

- **手**：从当前 MJCF 关节位姿渲染的 mesh（跟随关节角）。
- **浅蓝色体**：``WorkspaceBox`` 允许的球心范围，按 ``(pair 轴 × spin 轴)`` 两个方向
  每球展开成两段圆柱（pair 界 = 掌宽、spin 界 = 法线），再加上中点允许漂移的球
  （``center_tolerance``）。
- **轴线**：pair（红）/ spin（蓝）。

跑法：

    .venv/bin/python scripts/viz_reachable.py --port 8091
    .venv/bin/python scripts/viz_reachable.py --pose rest      # 只摆静止姿态
    .venv/bin/python scripts/viz_reachable.py --pose random    # 随机关节角，看盒子怎么跟手走
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from rotate_any_things.envs import make_env
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    PALM_FACE_LOCAL_Y,
    PAIR_AXIS,
    SPIN_AXIS,
)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def hand_meshes(env) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, world vertices [n,3], faces [m,3]) for every visual mesh, at the env's pose.

    Reads mjlab's CPU-side ``mj_model`` / ``mj_data``: those carry the exact model mjlab
    built (mount offset cleared, armature added, mocap re-parented), so the mesh poses match
    the simulation. Compiling the raw MJCF gives a different palm pose.
    """
    import mujoco

    m, d = env.sim.mj_model, env.sim.mj_data
    # The CPU model's qpos is not kept in sync with mjlab's warp state, so push the robot's
    # joint positions in before forward kinematics. Fixed-base hand, so no world offset.
    robot = env.scene["robot"]
    q = robot.data.joint_pos[0].detach().cpu().numpy()
    joint_names = robot.joint_names
    for qpos_adr, name in zip(m.jnt_qposadr, [m.joint(i).name for i in range(int(m.njnt))]):
        short = name.split("/")[-1]
        if short in joint_names:
            d.qpos[qpos_adr] = q[joint_names.index(short)]
    mujoco.mj_forward(m, d)
    out = []
    for gid in range(m.ngeom):
        if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(m.geom_dataid[gid])
        if mid < 0:
            continue
        v0 = int(m.mesh_vertadr[mid])
        v1 = v0 + int(m.mesh_vertnum[mid])
        f0 = int(m.mesh_faceadr[mid])
        f1 = f0 + int(m.mesh_facenum[mid])
        verts = m.mesh_vert[v0:v1].astype(np.float64)
        faces = m.mesh_face[f0:f1].astype(np.int32)
        verts = verts @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
        out.append((name, verts, faces))
    return out


def box_volume_mesh(box, half_pair: float = 0.027):
    """The feasible volume as a wireframe-friendly box in the palm frame.

    The box is defined by the two task axes: ``pair`` spans ``[pair_lo, pair_hi]`` and
    ``spin`` spans ``[spin_lo, spin_hi]``, with a ball radius of thickness in the third
    direction. That is exactly what ``WorkspaceBox`` bounds per ball.
    """
    R = 0.02625
    pa = np.asarray(PAIR_AXIS, dtype=np.float64)
    sa = np.asarray(SPIN_AXIS, dtype=np.float64)
    ta = np.cross(pa, sa)

    # 8 corners of the (pair x spin x thickness) box
    corners = []
    for pl in (box.pair_lo, box.pair_hi):
        for sl in (box.spin_lo, box.spin_hi):
            for tl in (-R, R):
                corners.append(pa * pl + sa * sl + ta * tl)
    corners = np.array(corners)
    # 12 edges over (pair, spin, thickness) index triples
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
            [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
            [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )
    return corners, faces


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--pose", choices=("rest", "random"), default="rest")
    ap.add_argument("--opacity", type=float, default=0.18)
    args = ap.parse_args()

    import viser

    env = make_env(num_envs=1, device=args.device, seed=0)
    env.reset()
    robot = env.scene["robot"]
    pid, _ = robot.find_bodies(".*palm")

    if args.pose == "random":
        a_dim = env.action_manager.total_action_dim
        env.step(torch.rand(1, a_dim, device=args.device) * 2 - 1)

    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    print(f"[viz] http://127.0.0.1:{args.port}", flush=True)

    palm_p = robot.data.body_link_pos_w[0, pid[0]].cpu().numpy()
    palm_q = robot.data.body_link_quat_w[0, pid[0]].cpu().numpy()
    Rm = quat_to_mat(palm_q)

    # The hand spans ~0.2 m; a 1 m grid at the default camera distance makes it a speck.
    rest_center_world = palm_p + Rm @ np.array(
        [0.0, PALM_FACE_LOCAL_Y - 0.02625 - 0.001, 0.080]
    )
    server.scene.add_grid(
        "/grid",
        width=0.4,
        height=0.4,
        position=(rest_center_world[0], rest_center_world[1], rest_center_world[2] - 0.12),
    )
    # Three-quarter view: off the palm normal AND off the finger axis, so the hand is not
    # silhouette-flat and the blue volume is not hidden behind it.
    #   -y = out of the palm, +z = toward the fingertips, +x = across the palm
    eye = rest_center_world + Rm @ np.array([0.22, -0.30, 0.20])
    server.initial_camera.position = tuple(eye)
    server.initial_camera.look_at = tuple(rest_center_world)
    server.initial_camera.up = tuple(Rm @ np.array([0.0, 0.0, 1.0]))
    server.initial_camera.fov = 0.75
    server.initial_camera.near = 0.01
    server.initial_camera.far = 5.0

    def to_world(p_palm):
        return palm_p + Rm @ np.asarray(p_palm, dtype=np.float64)

    # hand meshes (already in world coordinates)
    for name, verts, faces in hand_meshes(env):
        server.scene.add_mesh_simple(
            f"/hand/{name}",
            vertices=verts.astype(np.float32),
            faces=faces,
            color=(190, 178, 164),
            flat_shading=True,
            side="double",
        )

    # feasible volume in light blue
    v, f = box_volume_mesh(DEFAULTS)
    rest_center_palm = np.array([0.0, PALM_FACE_LOCAL_Y - 0.02625 - 0.001, 0.080])
    v_world = (v @ Rm.T) + palm_p + Rm @ rest_center_palm
    server.scene.add_mesh_simple(
        "/feasible",
        vertices=v_world.astype(np.float32),
        faces=f.astype(np.int32),
        color=(120, 190, 255),
        opacity=args.opacity,
        side="double",
        flat_shading=False,
    )
    # wireframe outline so the extents read even at low opacity
    edges = set()
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.add((min(a, b), max(a, b)))
    seg_pts = np.array([[v_world[a], v_world[b]] for a, b in sorted(edges)])
    server.scene.add_line_segments(
        "/feasible_edges",
        points=seg_pts.astype(np.float32),
        colors=np.tile(np.array([[70, 140, 220]], dtype=np.uint8), (len(seg_pts), 2, 1)),
        line_width=2.0,
    )

    # axes at the rest centre
    pa, sa = np.asarray(PAIR_AXIS), np.asarray(SPIN_AXIS)
    origin = rest_center_palm
    server.scene.add_arrows(
        "/axes",
        points=np.stack(
            [
                np.stack([to_world(origin), to_world(origin + pa * 0.06)]),
                np.stack([to_world(origin), to_world(origin + sa * 0.06)]),
            ]
        ),
        colors=np.array([[230, 70, 70], [70, 130, 230]], dtype=np.uint8),
        shaft_radius=0.0012,
        head_radius=0.003,
        head_length=0.005,
    )
    # centre-drift sphere
    server.scene.add_icosphere(
        "/center",
        radius=DEFAULTS.center_tolerance,
        position=to_world(origin),
        color=(120, 190, 255),
        opacity=0.10,
    )

    print(
        f"[box] pair ∈ [{DEFAULTS.pair_lo:+.4f}, {DEFAULTS.pair_hi:+.4f}] m,"
        f" spin ∈ [{DEFAULTS.spin_lo:+.4f}, {DEFAULTS.spin_hi:+.4f}] m,"
        f" center drift ≤ {DEFAULTS.center_tolerance:.4f} m,"
        f" |v| ≤ {DEFAULTS.max_pair_dist:.4f} m,"
        f" axial sep ≤ {DEFAULTS.max_axial_separation:.4f} m",
        flush=True,
    )
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
