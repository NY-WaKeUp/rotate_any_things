"""Headless EGL dual-view (side + top) video/GIF/contact-sheet renderer for RotateAnyThings.

Renders deterministic rollouts of any trained rl_games checkpoint under strict final gates
using MuJoCo EGL offscreen rendering (no display or Chrome required).

Usage:
    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 RAT_REST_POSE=half_grip \\
        .venv/bin/python scripts/render_demo_dual.py \\
        --task RotateAnyThings-ShadowHand-Baoding-v0 \\
        --checkpoint path/to/ckpt.pth --out-prefix docs/demos/baoding_s43
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch


def _parse_args() -> argparse.Namespace:
    ap: argparse.ArgumentParser = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-prefix", type=str, required=True)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--rest-pose", type=str, default="half_grip")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=400)
    return ap.parse_args()


ARGS: argparse.Namespace = _parse_args()
os.environ["RAT_REST_POSE"] = ARGS.rest_pose

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
import rotate_any_things  # noqa: F401, E402


def _load_policy(ckpt_path: Path, device: str) -> Any:
    raw_ckpt: dict[str, Any] = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False
    )
    sd: dict[str, torch.Tensor] = raw_ckpt["model"]
    mean: torch.Tensor = sd["running_mean_std.running_mean"].to(device).float()
    var: torch.Tensor = sd["running_mean_std.running_var"].to(device).float()
    ws: list[torch.Tensor] = [
        sd[f"a2c_network.actor_mlp.{i}.weight"].to(device).float() for i in (0, 2, 4, 6)
    ]
    bs: list[torch.Tensor] = [
        sd[f"a2c_network.actor_mlp.{i}.bias"].to(device).float() for i in (0, 2, 4, 6)
    ]
    mu_w: torch.Tensor = sd["a2c_network.mu.weight"].to(device).float()
    mu_b: torch.Tensor = sd["a2c_network.mu.bias"].to(device).float()

    def _fn(obs_in: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        a_obs: torch.Tensor = obs_in["actor"] if isinstance(obs_in, dict) else obs_in
        c_obs: torch.Tensor = torch.clamp(a_obs.float(), -5.0, 5.0)
        n_obs: torch.Tensor = (c_obs - mean) / torch.sqrt(var + 1e-5)
        h: torch.Tensor = torch.clamp(n_obs, -5.0, 5.0)
        for w_m, b_v in zip(ws, bs):
            h = torch.nn.functional.elu(h @ w_m.T + b_v)
        return torch.clamp(h @ mu_w.T + mu_b, -1.0, 1.0)

    return _fn


def main() -> None:
    torch.manual_seed(ARGS.seed)
    np.random.seed(ARGS.seed)

    env_cfg: Any = load_env_cfg(ARGS.task, play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.episode_length_s = float(ARGS.seconds)
    env_cfg.auto_reset = False
    if "swap_cycle" in env_cfg.rewards:
        env_cfg.rewards["swap_cycle"].params["use_curriculum"] = False

    env: ManagerBasedRlEnv = ManagerBasedRlEnv(cfg=env_cfg, device=ARGS.device)
    policy: Any = _load_policy(Path(ARGS.checkpoint), ARGS.device)
    obs, _ = env.reset()

    mj_model: mujoco.MjModel = env.sim.mj_model
    mj_data: mujoco.MjData = mujoco.MjData(mj_model)
    renderer: mujoco.Renderer = mujoco.Renderer(
        mj_model, height=int(ARGS.height), width=int(ARGS.width)
    )

    cam_side: mujoco.MjvCamera = mujoco.MjvCamera()
    cam_side.lookat[:] = np.array([0.0, -0.37, 0.45])
    cam_side.distance = 0.28
    cam_side.elevation = -32.0
    cam_side.azimuth = 225.0

    cam_top: mujoco.MjvCamera = mujoco.MjvCamera()
    cam_top.lookat[:] = np.array([0.0, -0.37, 0.45])
    cam_top.distance = 0.24
    cam_top.elevation = -85.0
    cam_top.azimuth = 270.0

    cycle: Any = env.reward_manager.get_term_cfg("swap_cycle").func
    total_steps: int = int(round(ARGS.seconds / 0.05))
    frames: list[np.ndarray] = []

    with torch.no_grad():
        for step_idx in range(total_steps):
            mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            mj_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
            if mj_model.nmocap > 0:
                mj_data.mocap_pos[:] = env.sim.data.mocap_pos[0].cpu().numpy()
                mj_data.mocap_quat[:] = env.sim.data.mocap_quat[0].cpu().numpy()
            mujoco.mj_forward(mj_model, mj_data)

            renderer.update_scene(mj_data, camera=cam_side)
            img_side: np.ndarray = renderer.render()
            renderer.update_scene(mj_data, camera=cam_top)
            img_top: np.ndarray = renderer.render()

            combined: np.ndarray = np.concatenate([img_side, img_top], axis=1)
            pil_img: Image.Image = Image.fromarray(combined)
            draw: ImageDraw.ImageDraw = ImageDraw.Draw(pil_img)
            t_s: float = step_idx * 0.05
            ph_val: int = int(cycle.phase_total[0].item())
            draw.rectangle([0, 0, combined.shape[1], 24], fill=(15, 20, 28))
            draw.text(
                (10, 5),
                f"{ARGS.task.split('-')[-2]} | t={t_s:4.2f}s | phases={ph_val} | Side / Top",
                fill=(235, 240, 248),
            )
            frames.append(np.asarray(pil_img))

            act: torch.Tensor = policy(obs)
            obs, _, term, trunc, _ = env.step(act)
            if bool(term[0].item()) or bool(trunc[0].item()):
                break

    out_prefix: Path = Path(ARGS.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    mp4_path: Path = Path(f"{out_prefix}_side_top.mp4")
    gif_path: Path = Path(f"{out_prefix}_side_top.gif")
    sheet_path: Path = Path(f"{out_prefix}_contact_sheet.png")

    imageio.mimsave(str(mp4_path), frames, fps=20, macro_block_size=1)
    imageio.mimsave(str(gif_path), frames[::2], fps=10, loop=0)

    # 3x4 contact sheet across the full rollout.
    n_f: int = len(frames)
    idxs: np.ndarray = np.linspace(0, max(0, n_f - 1), 12).astype(int)
    rows: list[np.ndarray] = []
    for r in range(3):
        row_imgs: list[np.ndarray] = [
            np.asarray(Image.fromarray(frames[int(i)]).resize((400, 200)))
            for i in idxs[r * 4 : (r + 1) * 4]
        ]
        rows.append(np.concatenate(row_imgs, axis=1))
    sheet: np.ndarray = np.concatenate(rows, axis=0)
    Image.fromarray(sheet).save(str(sheet_path))

    print(
        f"Rendered {n_f} frames ({n_f * 0.05:.2f}s, phases={int(cycle.phase_total[0].item())}) -> "
        f"{mp4_path}, {gif_path}, {sheet_path}"
    )
    renderer.close()
    env.close()


if __name__ == "__main__":
    main()
