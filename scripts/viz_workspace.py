"""工作区盒可视化：把 palm 系判界画在真实场景里。

回答"这个球到底为什么算掉落"——盒子、任务轴、每个球相对初始中点的偏移都画出来，
并在终端打印每一项的数值与是否越界。

跑法（默认起一个小规模 env，零动作 / 随机动作）：

    .venv/bin/python scripts/viz_workspace.py
    .venv/bin/python scripts/viz_workspace.py --checkpoint runs/.../last_ep_1000.pth
    .venv/bin/python scripts/viz_workspace.py --headless --steps 300   # 只打印不渲染

浏览器打开终端里打印的 http://127.0.0.1:<port> 即可。
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from rotate_any_things.envs import make_env
from rotate_any_things.constants import BAODING_BALL_RADIUS
from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import (
    DEFAULTS,
    PAIR_AXIS,
    SPIN_AXIS,
    palm_frame_positions,
    task_frame,
)

R = BAODING_BALL_RADIUS


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def load_policy(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)["model"]
    f = lambda k: ck[k].to(device).float()  # noqa: E731
    mean, var = f("running_mean_std.running_mean"), f("running_mean_std.running_var")
    W = [f(f"a2c_network.actor_mlp.{i}.weight") for i in (0, 2, 4, 6)]
    B = [f(f"a2c_network.actor_mlp.{i}.bias") for i in (0, 2, 4, 6)]
    Wm, Bm = f("a2c_network.mu.weight"), f("a2c_network.mu.bias")

    def policy(obs: torch.Tensor) -> torch.Tensor:
        x = (obs.float() - mean) / torch.sqrt(var + 1e-5)
        for w, b in zip(W, B):
            x = torch.nn.functional.elu(x @ w.T + b)
        return x @ Wm.T + Bm

    return policy


def report(env, tag: str = "") -> dict[str, float]:
    """打印并返回本步的判界明细（环境 0）。"""
    pos = palm_frame_positions(env, ("object_1", "object_2"))
    center, pair_axis = task_frame(env, ("object_1", "object_2"))
    box = DEFAULTS
    rep = box.evaluate(pos, center=center, pair_axis=pair_axis)
    off = pos[0] - center[0]
    pa = pair_axis[0]
    sa = torch.tensor(SPIN_AXIS, device=pos.device)
    pair_pos = (off * pa).sum(-1)
    spin_pos = (off * sa).sum(-1)
    cdelta = pos[0].mean(0) - center[0]
    axial = (cdelta * sa).sum() * sa
    drift = float(torch.linalg.norm(cdelta - axial))
    v = pos[0, 1] - pos[0, 0]
    out = {
        "pair_pos_0": float(pair_pos[0]),
        "pair_pos_1": float(pair_pos[1]),
        "spin_pos_0": float(spin_pos[0]),
        "spin_pos_1": float(spin_pos[1]),
        "center_drift": drift,
        "pair_dist": float(torch.linalg.norm(v)),
        "axial_sep": float((v * sa).sum().abs()),
        "any_out": float(rep.any_out[0]),
        "x": float(rep.x[0]),
        "spin_low": float(rep.spin_low[0]),
        "spin_high": float(rep.spin_high[0]),
        "pair_dist_flag": float(rep.pair_dist[0]),
        "axial_flag": float(rep.z_diff[0]),
        "center_flag": float(drift > box.center_tolerance),
    }
    if tag:
        print(
            f"[{tag}] pair=({out['pair_pos_0']:+.3f},{out['pair_pos_1']:+.3f})"
            f" spin=({out['spin_pos_0']:+.3f},{out['spin_pos_1']:+.3f})"
            f" drift={out['center_drift']:.4f} |v|={out['pair_dist']:.4f}"
            f" axial={out['axial_sep']:.4f}"
            f"  flags x={int(out['x'])} spin_lo={int(out['spin_low'])} spin_hi={int(out['spin_high'])}"
            f" pair={int(out['pair_dist_flag'])} axial={int(out['axial_flag'])}"
            f" center={int(out['center_flag'])}"
            f"  ==> {'FALL' if out['any_out'] else 'ok'}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--checkpoint", default=None, help="rl_games .pth; default zero actions")
    ap.add_argument("--headless", action="store_true", help="no viser, print only")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--every", type=int, default=1, help="print every N steps")
    args = ap.parse_args()

    policy = load_policy(args.checkpoint, args.device) if args.checkpoint else None
    env = make_env(num_envs=args.num_envs, device=args.device, seed=0)
    env.cfg.auto_reset = False
    obs, _ = env.reset()
    report(env, "reset")

    if args.headless:
        a_dim = env.action_manager.total_action_dim
        for t in range(args.steps):
            if policy is None:
                act = torch.zeros(args.num_envs, a_dim, device=args.device)
            else:
                act = policy(torch.clamp(obs["actor"], -5, 5)).clamp(-1, 1)
            obs, rew, term, trunc, _ = env.step(act)
            if t % args.every == 0 or term.any():
                report(env, f"t={t}")
            if term.any() or trunc.any():
                env.reset(env_ids=(term | trunc).nonzero().flatten())
                obs, _ = env.reset(ids) if False else (obs, None)
        return

    import viser

    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    print(f"[viz] http://127.0.0.1:{args.port}", flush=True)
    server.scene.add_grid("/grid", width=1.0, height=1.0)

    robot = env.scene["robot"]
    ids, _ = robot.find_bodies(".*palm")
    a_dim = env.action_manager.total_action_dim
    sa = np.asarray(SPIN_AXIS, dtype=np.float64)
    pa = np.asarray(PAIR_AXIS, dtype=np.float64)

    # Persistent handles: create once, move every frame (viser re-creates the node
    # otherwise and the browser flickers).
    h_balls = [
        server.scene.add_icosphere(f"/balls/b{i}", radius=R, color=(80, 200, 120))
        for i in range(2)
    ]
    h_center = server.scene.add_icosphere(
        "/frame/center", radius=0.004, color=(255, 220, 0)
    )
    h_arrows = server.scene.add_arrows(
        "/axes",
        points=np.zeros((3, 2, 3)),
        colors=np.array([[255, 80, 80], [80, 160, 255], [120, 255, 120]], dtype=np.uint8),
        shaft_radius=0.0015,
        head_radius=0.004,
        head_length=0.006,
    )
    h_offsets = server.scene.add_arrows(
        "/offsets",
        points=np.zeros((2, 2, 3)),
        colors=np.array([[210, 210, 210], [210, 210, 210]], dtype=np.uint8),
        shaft_radius=0.001,
        head_radius=0.003,
        head_length=0.004,
    )
    h_bounds = server.scene.add_line_segments(
        "/bounds",
        points=np.zeros((4, 2, 3)),
        colors=np.array(
            [
                [[255, 140, 140], [255, 140, 140]],
                [[255, 140, 140], [255, 140, 140]],
                [[140, 180, 255], [140, 180, 255]],
                [[140, 180, 255], [140, 180, 255]],
            ],
            dtype=np.uint8,
        ),
        line_width=3.0,
    )

    for t in range(args.steps):
        if policy is None:
            act = torch.zeros(args.num_envs, a_dim, device=args.device)
        else:
            act = policy(torch.clamp(obs["actor"], -5, 5)).clamp(-1, 1)
        obs, rew, term, trunc, _ = env.step(act)

        palm_p = robot.data.body_link_pos_w[0, ids[0]].cpu().numpy()
        palm_q = robot.data.body_link_quat_w[0, ids[0]].cpu().numpy()
        Rm = _quat_to_mat(palm_q)

        pos = palm_frame_positions(env, ("object_1", "object_2"))
        center, pair_axis = task_frame(env, ("object_1", "object_2"))
        box = DEFAULTS
        rep = box.evaluate(pos, center=center, pair_axis=pair_axis)
        c_palm = center[0].cpu().numpy()

        def to_world(p_palm) -> np.ndarray:
            return palm_p + Rm @ np.asarray(p_palm, dtype=np.float64)

        # task axes at the rest centre
        h_arrows.points = np.stack(
            [
                np.stack([to_world(c_palm), to_world(c_palm + pa * 0.06)]),
                np.stack([to_world(c_palm), to_world(c_palm + sa * 0.06)]),
                np.stack([to_world(c_palm), to_world(c_palm + np.cross(pa, sa) * 0.06)]),
            ]
        )
        h_center.position = to_world(c_palm)

        segs = []
        for i in range(2):
            p = pos[0, i].cpu().numpy()
            h_balls[i].position = to_world(p)
            h_balls[i].color = (200, 60, 60) if bool(rep.any_out[0]) else (80, 200, 120)
            segs.append(np.stack([to_world(c_palm), to_world(p)]))
        h_offsets.points = np.stack(segs)

        # bounds: pair axis [lo,hi] on each side, then the normal axis [lo,hi]
        lat = pa * 0.028
        lines = [
            np.stack([to_world(c_palm + lat + pa * box.pair_lo), to_world(c_palm + lat + pa * box.pair_hi)]),
            np.stack([to_world(c_palm - lat + pa * box.pair_lo), to_world(c_palm - lat + pa * box.pair_hi)]),
            np.stack([to_world(c_palm + pa * box.spin_lo), to_world(c_palm + pa * box.spin_hi)]),
            np.stack([to_world(c_palm + sa * box.spin_lo), to_world(c_palm + sa * box.spin_hi)]),
        ]
        h_bounds.points = np.stack(lines)

        if t % args.every == 0 or term.any() or trunc.any():
            report(env, f"t={t}")

        if term.any() or trunc.any():
            env.reset(env_ids=(term | trunc).nonzero().flatten())
            obs, _ = env.reset()
        time.sleep(0.01)


if __name__ == "__main__":
    main()
