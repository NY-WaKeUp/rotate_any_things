"""Interactive Viser web viewer and upper-side GIF recorder for RotateAnyThings.

Usage:
    # 1. Interactive Viser web viewer (upper-side 3/4 view, runs until Ctrl+C)
    uv run python scripts/play_viser.py --checkpoint runs/.../nn/....pth

    # 2. Headless Viser WebGL -> palette-optimized GIF capture (upper-side view)
    uv run python scripts/play_viser.py \
        --checkpoint runs/.../nn/....pth \
        --record-gif docs/demos/baoding_viser_side_top.gif \
        --record-steps 160
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import imageio.v3 as iio
import mujoco
import numpy as np
import torch
import viser

from mjlab.viewer import ViserPlayViewer
from rotate_any_things.envs import make_env


def load_rl_games_policy(
    checkpoint_path: str | Path,
    device: str,
) -> Callable[[dict[str, torch.Tensor] | torch.Tensor], torch.Tensor]:
    """Load an rl_games PPO actor checkpoint with RunningMeanStd normalization."""
    raw_ckpt: dict[str, Any] = torch.load(
        str(checkpoint_path), map_location="cpu", weights_only=False
    )
    state_dict: dict[str, torch.Tensor] = raw_ckpt["model"]

    mean: torch.Tensor = state_dict["running_mean_std.running_mean"].to(device).float()
    var: torch.Tensor = state_dict["running_mean_std.running_var"].to(device).float()
    weights: list[torch.Tensor] = [
        state_dict[f"a2c_network.actor_mlp.{idx}.weight"].to(device).float()
        for idx in (0, 2, 4, 6)
    ]
    biases: list[torch.Tensor] = [
        state_dict[f"a2c_network.actor_mlp.{idx}.bias"].to(device).float()
        for idx in (0, 2, 4, 6)
    ]
    mu_weight: torch.Tensor = state_dict["a2c_network.mu.weight"].to(device).float()
    mu_bias: torch.Tensor = state_dict["a2c_network.mu.bias"].to(device).float()

    def policy_fn(obs_in: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        actor_obs: torch.Tensor = (
            obs_in["actor"] if isinstance(obs_in, dict) else obs_in
        )
        clipped_obs: torch.Tensor = torch.clamp(actor_obs.float(), -5.0, 5.0)
        normed_obs: torch.Tensor = (clipped_obs - mean) / torch.sqrt(var + 1e-5)
        hidden: torch.Tensor = torch.clamp(normed_obs, -5.0, 5.0)
        for weight_mat, bias_vec in zip(weights, biases):
            hidden = torch.nn.functional.elu(hidden @ weight_mat.T + bias_vec)
        raw_action: torch.Tensor = hidden @ mu_weight.T + mu_bias
        return torch.clamp(raw_action, -1.0, 1.0)

    return policy_fn


def sync_fixed_root_bodies_to_cpu_model(env: Any) -> None:
    """Copy Warp sim root body poses into CPU mj_model before Viser builds fixed meshes.

    mjlab applies EntityCfg.init_state (e.g. 15-deg hand tilt at z=0.5 m) to Warp
    sim.data during reset, while CPU mj_model.body_pos stays at (0, 0, 0). Syncing
    fixed root bodies keeps the forearm mount aligned with the dynamic palm/fingers.
    """
    mj_model: mujoco.MjModel = env.sim.mj_model
    for body_id in range(1, int(mj_model.nbody)):
        is_root_fixed: bool = (
            int(mj_model.body_jntnum[body_id]) == 0
            and int(mj_model.body_parentid[body_id]) == 0
        )
        if not is_root_fixed:
            continue
        pos_w: np.ndarray = env.sim.data.xpos[0, body_id].detach().cpu().numpy()
        mat_w: np.ndarray = (
            env.sim.data.xmat[0, body_id].detach().cpu().numpy().reshape(3, 3)
        )
        quat_wxyz: np.ndarray = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat_wxyz, mat_w.flatten())
        mj_model.body_pos[body_id] = pos_w
        mj_model.body_quat[body_id] = quat_wxyz


def configure_upper_side_camera(
    server: viser.ViserServer,
    viewer: ViserPlayViewer,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    camera_fov_deg: float,
) -> None:
    """Lock Viser scene to world space and set an upper-side 3/4 camera angle."""
    viewer._scene.camera_tracking_enabled = False
    pos_arr: np.ndarray = np.asarray(camera_pos, dtype=np.float64)
    lookat_arr: np.ndarray = np.asarray(camera_lookat, dtype=np.float64)
    up_arr: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fov_rad: float = float(np.deg2rad(camera_fov_deg))

    server.initial_camera.position = tuple(float(v) for v in pos_arr)
    server.initial_camera.look_at = tuple(float(v) for v in lookat_arr)
    server.initial_camera.up = tuple(float(v) for v in up_arr)
    server.initial_camera.fov = fov_rad

    @server.on_client_connect
    def _on_connect(client: viser.ClientHandle) -> None:
        client.camera.position = pos_arr
        client.camera.look_at = lookat_arr
        client.camera.up_direction = up_arr
        client.camera.fov = fov_rad


def record_viser_gif(
    env: Any,
    policy: Callable[[dict[str, torch.Tensor] | torch.Tensor], torch.Tensor],
    server: viser.ViserServer,
    viewer: ViserPlayViewer,
    port: int,
    out_gif: Path,
    num_steps: int,
    fps: int,
    width: int,
    height: int,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
    camera_fov_deg: float,
) -> None:
    """Capture a palette-optimized GIF from Viser's 3D WebGL view via headless Chrome."""
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    chrome_bin: str | None = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome_bin is None:
        raise RuntimeError("google-chrome or chromium is required for --record-gif")

    url: str = f"http://127.0.0.1:{port}"
    chrome_cmd: list[str] = [
        chrome_bin,
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu-sandbox",
        "--use-gl=angle",
        "--use-angle=swiftshader",
        f"--window-size={width + 320},{height + 160}",
        url,
    ]
    chrome_proc: subprocess.Popen[bytes] = subprocess.Popen(
        chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    tmp_dir: Path = Path(tempfile.mkdtemp(prefix="viser_gif_"))
    try:
        client: viser.ClientHandle | None = None
        for _ in range(75):
            clients: dict[int, viser.ClientHandle] = server.get_clients()
            if clients:
                client = next(iter(clients.values()))
                break
            time.sleep(0.2)
        if client is None:
            raise RuntimeError("Timed out waiting for headless Chrome to connect to Viser")

        pos_arr: np.ndarray = np.asarray(camera_pos, dtype=np.float64)
        lookat_arr: np.ndarray = np.asarray(camera_lookat, dtype=np.float64)
        up_arr: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fov_rad: float = float(np.deg2rad(camera_fov_deg))

        client.camera.position = pos_arr
        client.camera.look_at = lookat_arr
        client.camera.up_direction = up_arr
        client.camera.fov = fov_rad

        viewer._scene.update(env.sim.data)
        server.flush()
        time.sleep(0.8)

        for step_idx in range(num_steps):
            with torch.no_grad():
                obs_dict: dict[str, torch.Tensor] = env.get_observations()
                actions: torch.Tensor = policy(obs_dict)
                _, _, terminated, truncated, _ = env.step(actions)
                done_mask: torch.Tensor = terminated | truncated
                if bool(done_mask.any()):
                    done_ids: torch.Tensor = done_mask.nonzero(as_tuple=False).flatten()
                    env.reset(env_ids=done_ids)

            with server.atomic():
                viewer._scene.update(env.sim.data)
                server.flush()

            frame_rgba: np.ndarray = client.get_render(
                height=height, width=width, transport_format="png"
            )
            frame_path: Path = tmp_dir / f"frame_{step_idx:04d}.png"
            iio.imwrite(frame_path, frame_rgba)

        palette_path: Path = tmp_dir / "palette.png"
        ffmpeg_palette_cmd: list[str] = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp_dir / "frame_%04d.png"),
            "-vf",
            "palettegen=stats_mode=diff",
            str(palette_path),
            "-loglevel",
            "error",
        ]
        subprocess.run(ffmpeg_palette_cmd, check=True)

        ffmpeg_gif_cmd: list[str] = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmp_dir / "frame_%04d.png"),
            "-i",
            str(palette_path),
            "-lavfi",
            "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            str(out_gif),
            "-loglevel",
            "error",
        ]
        subprocess.run(ffmpeg_gif_cmd, check=True)
        print(f"[viser-gif] Saved {out_gif} ({num_steps} frames @ {fps} FPS)", flush=True)
    finally:
        chrome_proc.terminate()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Run Viser web viewer (upper-side view) or record a Viser demo GIF."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="RotateAnyThings-ShadowHand-Baoding-v0",
        help="Registered task name.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to rl_games .pth checkpoint. 与 --no-policy 二选一。",
    )
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="不加载策略，全程喂零动作（用于初始位姿/复位探针可视化）。",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=(-0.21, -0.56, 0.57),
        help="Upper-side 3/4 camera position (x, y, z) in world meters.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=(-0.01, -0.365, 0.42),
        help="Camera look-at target (x, y, z) centered on the palm and balls.",
    )
    parser.add_argument(
        "--camera-fov-deg",
        type=float,
        default=42.0,
        help="Vertical field of view in degrees.",
    )
    parser.add_argument(
        "--record-gif",
        type=Path,
        default=None,
        help="Optional output .gif path; records via headless Chrome and exits.",
    )
    parser.add_argument("--record-steps", type=int, default=160)
    parser.add_argument("--record-fps", type=int, default=20)
    parser.add_argument("--record-width", type=int, default=560)
    parser.add_argument("--record-height", type=int, default=420)
    return parser.parse_args()


def main() -> None:
    args: argparse.Namespace = parse_args()
    if args.no_policy:
        if args.checkpoint is not None:
            raise ValueError("--no-policy 与 --checkpoint 不能同时给出")
    elif args.checkpoint is None:
        raise ValueError("需要 --checkpoint 或 --no-policy 二选一")

    env: Any = make_env(
        task=str(args.task),
        num_envs=int(args.num_envs),
        device=str(args.device),
        seed=int(args.seed),
        play=True,
    )
    env.reset()
    sync_fixed_root_bodies_to_cpu_model(env)

    if args.no_policy:
        act_dim: int = int(env.action_manager.total_action_dim)
        dev: torch.device = env.device

        def policy_fn(
            _obs_in: dict[str, torch.Tensor] | torch.Tensor,
        ) -> torch.Tensor:
            return torch.zeros(env.num_envs, act_dim, device=dev)
    else:
        policy_fn = load_rl_games_policy(args.checkpoint, args.device)

    server: viser.ViserServer = viser.ViserServer(host="127.0.0.1", port=int(args.port))
    viewer: ViserPlayViewer = ViserPlayViewer(
        env, policy=policy_fn, viser_server=server
    )
    camera_pos: tuple[float, float, float] = (
        float(args.camera_pos[0]),
        float(args.camera_pos[1]),
        float(args.camera_pos[2]),
    )
    camera_lookat: tuple[float, float, float] = (
        float(args.camera_lookat[0]),
        float(args.camera_lookat[1]),
        float(args.camera_lookat[2]),
    )

    if args.record_gif is not None:
        try:
            viewer.setup()
            configure_upper_side_camera(
                server=server,
                viewer=viewer,
                camera_pos=camera_pos,
                camera_lookat=camera_lookat,
                camera_fov_deg=float(args.camera_fov_deg),
            )
            record_viser_gif(
                env=env,
                policy=policy_fn,
                server=server,
                viewer=viewer,
                port=int(args.port),
                out_gif=Path(args.record_gif),
                num_steps=int(args.record_steps),
                fps=int(args.record_fps),
                width=int(args.record_width),
                height=int(args.record_height),
                camera_pos=camera_pos,
                camera_lookat=camera_lookat,
                camera_fov_deg=float(args.camera_fov_deg),
            )
        finally:
            viewer.close()
            server.stop()
            env.close()
        return

    # Interactive mode: ViserPlayViewer.run() calls viewer.setup() internally.
    orig_setup: Callable[[], None] = viewer.setup

    def _setup_with_camera() -> None:
        orig_setup()
        configure_upper_side_camera(
            server=server,
            viewer=viewer,
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            camera_fov_deg=float(args.camera_fov_deg),
        )
        viewer._scene.update(env.sim.data)
        server.flush()

    viewer.setup = _setup_with_camera  # type: ignore[method-assign]
    print(
        f"[viser] Upper-side viewer running at http://127.0.0.1:{int(args.port)}",
        flush=True,
    )
    try:
        viewer.run()
    finally:
        server.stop()
        env.close()


if __name__ == "__main__":
    main()
