"""rl_games PPO training entrypoint for RotateAnyThings with optional W&B logging."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Literal

# Must be set before CUDA/cuBLAS context init for deterministic GEMM kernels.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import tyro
import wandb
from rl_games.common.algo_observer import IsaacAlgoObserver
from rl_games.torch_runner import Runner

import rotate_any_things  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from rotate_any_things.rl import (
    close_registered_envs,
    register_rl_games_env,
    run_layout,
)
from rotate_any_things.tasks.rotate_multi.env_cfg import REWARD_VERSION
from rotate_any_things.tasks.rotate_multi.rl_games_cfg import make_rl_games_ppo_cfg

EXIT_META_MISMATCH = 3


@dataclass
class TrainArgs:
    task: Literal[
        "RotateAnyThings-ShadowHand-Baoding-v0",
        "RotateAnyThings-ShadowHand-CylinderPair-v0",
        "RotateAnyThings-ShadowHand-CubePair-v0",
        "RotateAnyThings-ShadowHand-BottlePair-v0",
        "RotateAnyThings-ShadowHand-CylCubePair-v0",
        "RotateAnyThings-ShadowHand-StrawberryPair-v0",
        "RotateAnyThings-ShadowHand-PearPair-v0",
        "RotateAnyThings-ShadowHand-PyramidPair-v0",
        "RotateAnyThings-ShadowHand-PairCustom-v0",
    ] = "RotateAnyThings-ShadowHand-Baoding-v0"
    num_envs: int | None = None
    """None = 训练 8192、play 1。"""
    max_epochs: int = 5000
    horizon_length: int = 8
    minibatch_size: int = 16384
    device: str = "cuda:0"
    seed: int = 42
    # 针对 mujoco_warp 的最大化确定性配置：锁定 RNG + cuDNN/cuBLAS 确定性 + 禁用 TF32 +
    # torch.use_deterministic_algorithms(True, warn_only=True)（warn_only 避免 Warp 原子归约和
    # scatter_add_ 等无确定性实现的算子直接抛异常中断训练）。
    deterministic: bool = True
    # Resume is explicit: --resume continues the newest run of this task+reward version,
    # --checkpoint continues a specific file. Default (neither) is a fresh run in a new directory.
    resume: bool = False
    checkpoint: str | None = None
    # Escape hatch for deliberately continuing a run whose meta.json does not match
    # (e.g. archaeology on the reach_goal-era ep_5000). Logs loudly, never silent.
    ignore_meta: bool = False
    train_root: str = "runs"
    run_tag: str | None = None
    play: bool = False
    experiment_name: str | None = None
    wandb_activate: bool = False
    wandb_project: str = "rotate_any_things"
    # None = 按物件类别自动分组（RotateAnyThings/<object_label>），显式给值则覆盖。
    wandb_group: str | None = None
    wandb_entity: str | None = None
    wandb_base_url: str | None = None
    # 抓 NaN 现场（mjlab 官方 nan_guard）：把出 NaN 时的物理状态 dump 到磁盘，
    # 用于做最小复现并向 mujoco_warp 上报。默认关，只加约一次分支判断。
    nan_guard: bool = False
    # 训练视频（默认开，--no-video 关）：env 0 的离线渲染片段，mp4 落到 run 目录，
    # 并记入 W&B。视角见 env_cfg.viewer（既有基线口径）。
    video: bool = True
    # 每段视频的帧数（step_dt=0.05 s，200 帧 ≈ 10 s）。
    video_length: int = 200
    # 每隔多少个 env step 录一段。
    video_interval: int = 6000
    # 视频宽度；None 用 env_cfg.viewer 的默认值。
    video_width: int | None = None
    # 视频高度；None 用 env_cfg.viewer 的默认值。
    video_height: int | None = None
    # --play 跑多少个 episode 后退出（rl_games 默认 100000，即一直跑）。
    play_games: int = 1
    # --play 是否用确定性动作（mu）。默认关：这些策略的 sigma=1，训练/训练期视频都是
    # 采样的；只取 mu 时初始抓取常常不闭合，球会掉。要与训练分布一致就保持采样。
    play_deterministic: bool = False


def _object_label(env_cfg: object, task: str) -> str:
    """物件类别标签：优先 env cfg 上的 ``object_label``，回退到 task 名后缀。"""
    label = getattr(env_cfg, "object_label", None)
    if isinstance(label, str) and label:
        return label
    return task.replace("RotateAnyThings-ShadowHand-", "").removesuffix("-v0")


def _pair_of(env_cfg: object) -> list[str] | None:
    pair = getattr(env_cfg, "object_pair", None)
    return None if pair is None else [str(p) for p in pair]


def _configure_determinism(seed: int, deterministic: bool = True) -> None:
    """Seed Python/NumPy/PyTorch and enable best-effort determinism compatible with mujoco_warp."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # warn_only=True is required with mujoco_warp / mjlab: Warp uses atomic reductions in
        # contact/constraint kernels, and certain PyTorch ops lack deterministic GPU kernels.
        torch.use_deterministic_algorithms(True, warn_only=True)


def _fail(msg: str) -> None:
    print("[run-layout] " + msg, file=sys.stderr)
    sys.exit(EXIT_META_MISMATCH)


def main(argv: list[str] | None = None) -> None:
    """``argv=None`` parses ``sys.argv`` (CLI use); pass a list to drive training from code."""
    args = tyro.cli(TrainArgs, args=argv)
    _configure_determinism(args.seed, deterministic=args.deterministic)
    num_envs = args.num_envs if args.num_envs is not None else (1 if args.play else 8192)
    env_cfg = load_env_cfg(args.task, play=args.play)
    if hasattr(env_cfg, "seed"):
        env_cfg.seed = args.seed
    env_cfg.scene.num_envs = num_envs
    if args.nan_guard:
        env_cfg.sim.nan_guard.enabled = True
        print(
            f"[nan-guard] enabled, dumps -> {env_cfg.sim.nan_guard.output_dir}",
            flush=True,
        )

    reward_version: str = str(getattr(env_cfg, "reward_version", REWARD_VERSION))
    name = run_layout.experiment_name(args.task, reward_version)
    spec = run_layout.reward_spec(env_cfg.rewards)
    # 物件类别：优先用 env cfg 上的标签（物件对任务才有），否则从 task 名推。
    object_pair: list[str] | None = _pair_of(env_cfg)
    object_label: str = _object_label(env_cfg, args.task)

    expected = run_layout.make_meta(
        task=args.task,
        reward_version=reward_version,
        spec=spec,
        git_commit=run_layout.git_commit(),
    )
    # 只给诊断/分组用，不参与 reward_fingerprint（resume 判据不受影响）。
    expected["object"] = object_label
    expected["object_pair"] = object_pair
    base = run_layout.run_base(args.train_root, args.task, reward_version)

    resume = False
    if args.checkpoint is not None:
        ckpt = Path(args.checkpoint)
        if not ckpt.is_file():
            _fail("checkpoint 不存在：%s" % ckpt)
        run_root = ckpt.parents[2]  # .../<run>/<name>/nn/x.pth -> <run>
        resume = True
    else:
        run_root, resume = run_layout.resolve_run(
            base, name, resume=args.resume, run_tag=args.run_tag
        )
        if args.resume and not resume:
            # Nothing to resume (the earlier attempt died before creating its run dir, or there is
            # no run at all): start fresh rather than failing, the meta guard still applies.
            print(
                "[run-layout] --resume 但没有可续训的 run，改为新开：%s" % run_root,
                file=sys.stderr,
            )
            ckpt = None
        elif resume:
            ckpt = run_layout.latest_checkpoint(run_root, name)
        else:
            ckpt = None

    meta_path = run_layout.meta_file(run_root, name)
    if resume:
        diffs = run_layout.meta_diff(expected, run_layout.read_meta(meta_path))
        if diffs and not args.ignore_meta:
            _fail(
                "拒绝续训：奖励/任务与本次不一致\n  "
                + "\n  ".join(diffs)
                + "\n  (确认要用旧权重就加 --ignore-meta，或改 --checkpoint 指向正确 run)"
            )
        if diffs:
            print(
                "[run-layout] --ignore-meta：明知不一致仍续训\n  " + "\n  ".join(diffs),
                file=sys.stderr,
            )
        print("[run-layout] resuming %s from %s" % (run_root, ckpt))
    else:
        run_layout.write_meta(meta_path, expected)
        print(
            "[run-layout] fresh run %s (reward_version=%s fp=%s)"
            % (run_root, reward_version, expected["reward_fingerprint"])
        )

    use_wandb = args.wandb_activate and not args.play

    video_folder: Path | None = None
    if args.video:
        if not args.play and (args.video_interval <= 0 or args.video_length <= 0):
            raise SystemExit("--video-interval and --video-length must be positive")
        for flag, value in (
            ("--video-width", args.video_width),
            ("--video-height", args.video_height),
        ):
            if value is not None and value <= 0:
                raise SystemExit(f"{flag} must be positive")
        if args.video_width is not None:
            env_cfg.viewer.width = args.video_width
        if args.video_height is not None:
            env_cfg.viewer.height = args.video_height
        video_folder = run_layout.video_dir(
            run_root, name, kind="play" if args.play else "train"
        )

    # Local mp4 only. Do not wandb.log Video: self-hosted W&B keeps hitting
    # 507 Insufficient Storage on media upload; metrics still sync via TB.
    register_rl_games_env(
        env_cfg=env_cfg,
        device=args.device,
        meta_path=meta_path,
        video_folder=video_folder,
        video_length=None if args.play else args.video_length,
        video_interval=None if args.play else args.video_interval,
        on_video_saved=None,
    )

    rl_cfg = make_rl_games_ppo_cfg(
        experiment_name=args.experiment_name or name,
        run_name=name,
        train_dir=str(run_root),
        num_actors=num_envs,
        max_epochs=args.max_epochs,
        horizon_length=args.horizon_length,
        minibatch_size=args.minibatch_size,
        device=args.device,
        seed=args.seed,
    )

    if args.play:
        player_cfg = rl_cfg["params"]["config"]["player"]
        player_cfg["games_num"] = args.play_games
        player_cfg["deterministic"] = args.play_deterministic

    if resume:
        rl_cfg["params"]["load_checkpoint"] = True
        rl_cfg["params"]["load_path"] = str(ckpt)

    if use_wandb:
        if args.wandb_base_url:
            os.environ["WANDB_BASE_URL"] = args.wandb_base_url
        wandb.init(
            project=args.wandb_project,
            group=args.wandb_group or f"RotateAnyThings/{object_label}",
            entity=args.wandb_entity,
            name=f"{name}_s{args.seed}",
            config={
                "task": args.task,
                "object": object_label,
                "object_pair": object_pair,
                "seed": args.seed,
                "deterministic": args.deterministic,
                "reward_version": reward_version,
                "reward_fingerprint": expected["reward_fingerprint"],
                "run_dir": str(run_root),
                "num_envs": num_envs,
                "video": None
                if video_folder is None
                else {
                    "dir": str(video_folder),
                    "length": args.video_length,
                    "interval": args.video_interval,
                },
                "rl_games": rl_cfg,
            },
            sync_tensorboard=True,
        )

    try:
        # IsaacAlgoObserver（IsaacGymEnvs 的标准选择）才读 `infos["episode"]`：wrapper 把
        # mjlab 的 Episode_Reward/Episode_Metrics 放在那里，默认 DefaultAlgoObserver 会
        # 静默丢掉这些键。它同时把 episode 值在两次 print 之间取均值，正好压掉 reset 批次的
        # 逐 step 抖动。
        runner = Runner(IsaacAlgoObserver())
        runner.load(rl_cfg)
        run_args: dict[str, Any] = {"train": not args.play, "play": args.play}
        if args.play:
            if ckpt is None:
                raise SystemExit(
                    "--play 需要 --checkpoint 或 --resume；否则 rl_games 会拿随机初始化"
                    "的网络跑（player 的权重是从 run() 的 args['checkpoint'] 读的）"
                )
            # rl_games' play path restores from run() args, not from params.load_path.
            run_args["checkpoint"] = str(ckpt)
        elif resume and ckpt is not None:
            # rl_games' train path ALSO restores exclusively via torch_runner._restore(agent, args)
            # reading args['checkpoint']; params.load_path alone is ignored!
            run_args["checkpoint"] = str(ckpt)
        runner.run(run_args)
    finally:
        # Flush the in-progress clip and release the EGL renderer before the interpreter exits.
        close_registered_envs()
        if use_wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
