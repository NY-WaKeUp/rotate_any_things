#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
SUPERVISOR="$REPO_DIR/scripts/train_supervisor.sh"
TRAIN_UNIT="rotate-any-things-train.service"
TB_UNIT="rotate-any-things-tb.service"
LOG_ROOT="$REPO_DIR/runs"

# --gpu N pins the run to physical GPU N (the index `nvidia-smi` prints). It is consumed
# here, not forwarded, because pinning needs three things that must agree:
#   * CUDA_VISIBLE_DEVICES  -> torch and warp allocate only on that GPU
#   * CUDA_DEVICE_ORDER     -> PCI order, so the CVD index equals the nvidia-smi index
#   * MUJOCO_EGL_DEVICE_ID  -> the video recorder's EGL device. EGL is NOT filtered by
#     CUDA_VISIBLE_DEVICES (measured: CVD=1 + EGL=0 renders on GPU 0), so it gets the
#     physical index. EGL enumerates in PCI order on this host (verified: EGL 0 -> GPU 0,
#     EGL 1 -> GPU 1), which is the same order CUDA_DEVICE_ORDER=PCI_BUS_ID gives.
# Only one GPU stays visible, so the trainer is told `--device cuda:0`.
GPU=""
SEED=""
SEEDS="${SEEDS:-}"
POS=()
while (( $# > 0 )); do
  case "$1" in
    --gpu)     [[ $# -ge 2 ]] || { echo "ERROR: --gpu 需要一个 GPU 下标（见 nvidia-smi）" >&2; exit 1; }
               GPU="$2"; shift 2 ;;
    --gpu=*)   GPU="${1#*=}"
               [[ -n "$GPU" ]] || { echo "ERROR: --gpu= 需要一个 GPU 下标（见 nvidia-smi）" >&2; exit 1; }
               shift ;;
    --seed)    [[ $# -ge 2 ]] || { echo "ERROR: --seed 需要一个整数种子" >&2; exit 1; }
               SEED="$2"; shift 2 ;;
    --seed=*)  SEED="${1#*=}"
               [[ -n "$SEED" ]] || { echo "ERROR: --seed= 需要一个整数种子" >&2; exit 1; }
               shift ;;
    --seeds)   [[ $# -ge 2 ]] || { echo "ERROR: --seeds 需要种子列表（如 42,43,44）" >&2; exit 1; }
               SEEDS="$2"; shift 2 ;;
    --seeds=*) SEEDS="${1#*=}"
               [[ -n "$SEEDS" ]] || { echo "ERROR: --seeds= 需要种子列表" >&2; exit 1; }
               shift ;;
    *)         POS+=("$1"); shift ;;
  esac
done

CMD="${POS[0]:-status}"
ARGS=("${POS[@]:1}")
INITIAL_RESUME="${INITIAL_RESUME:-0}"
if [[ "$CMD" == "start-3seeds" ]]; then
  CMD="start"
  SEEDS="${SEEDS:-42 43 44}"
elif [[ "$CMD" == "foreground-3seeds" ]]; then
  CMD="foreground"
  SEEDS="${SEEDS:-42 43 44}"
elif [[ "$CMD" == "resume" ]]; then
  CMD="start"
  INITIAL_RESUME="1"
elif [[ "$CMD" == "foreground-resume" ]]; then
  CMD="foreground"
  INITIAL_RESUME="1"
fi

DEVICE_ARGS=()
if [[ -n "$GPU" ]]; then
  if [[ ! "$GPU" =~ ^[0-9]+$ ]] \
    || ! nvidia-smi --query-gpu=index --format=csv,noheader -i "$GPU" >/dev/null 2>&1; then
    echo "ERROR: --gpu $GPU 不存在。本机 GPU：" >&2
    nvidia-smi --query-gpu=index,name,memory.used,memory.total \
      --format=csv,noheader >&2 || true
    exit 1
  fi
  for a in "${ARGS[@]}"; do
    if [[ "$a" == --device || "$a" == --device=* ]]; then
      echo "ERROR: --gpu 与 --device 不能同时给：--gpu 已把可见 GPU 限定为 $GPU，" \
        "训练固定用 cuda:0。" >&2
      exit 1
    fi
  done
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="$GPU"
  export MUJOCO_EGL_DEVICE_ID="$GPU"
  DEVICE_ARGS=(--device cuda:0)
  TRAIN_UNIT="rotate-any-things-train-gpu${GPU}.service"
  LOG_START_FILE="$LOG_ROOT/.train_service_start_gpu${GPU}" 
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CMD" =~ ^(start|foreground)$ ]]; then
  # Without --gpu we forward nothing, so an inherited CUDA_VISIBLE_DEVICES would pin
  # training to that GPU while the video recorder stays on EGL device 0. Either use --gpu
  # (which sets both) or drop the variable.
  echo "ERROR: 检测到继承的 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES。" >&2
  echo "  它只影响训练，不影响 EGL 渲染，两张卡会被拆开。请改用 --gpu N，" >&2
  echo "  或先 unset CUDA_VISIBLE_DEVICES。" >&2
  exit 1
fi

# Production scale, measured on this box (2x4090, 24 GB each; see README "规模"):
#   512 envs   -> 1.4 GB, 19k fps      12288 -> 17.9 GB, 98k env-steps/s
#   8192 envs  -> 12.2 GB, 87k fps      14336 -> 20.8 GB, 99k (only 3 GB left, not used)
#   16384 envs -> OOM during step
# minibatch_size 8192 keeps batch/12 minibatches (batch = num_envs * horizon_length = 98304).
DEFAULT_TRAIN_ARGS=(
  --task RotateAnyThings-ShadowHand-Baoding-v0
  --num-envs 1024 # 12288
  --minibatch-size 2048 # 32768
)

if (( ${#ARGS[@]} > 0 )); then
  TRAIN_ARGS=("${ARGS[@]}")
else
  TRAIN_ARGS=("${DEFAULT_TRAIN_ARGS[@]}")
fi
TRAIN_ARGS+=("${DEVICE_ARGS[@]}")
if [[ -n "$SEED" && -z "$SEEDS" ]]; then
  TRAIN_ARGS+=(--seed "$SEED")
fi

# systemd-run does not inherit the caller's environment, so a pinned GPU has to be passed
# explicitly. Without this, `start --gpu 1` would silently train on GPU 0.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
SETENV_ARGS=("--setenv=CUBLAS_WORKSPACE_CONFIG=$CUBLAS_WORKSPACE_CONFIG")
if [[ -n "$GPU" ]]; then
  SETENV_ARGS+=(
    "--setenv=CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER"
    "--setenv=CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "--setenv=MUJOCO_EGL_DEVICE_ID=$MUJOCO_EGL_DEVICE_ID"
  )
fi
if [[ -n "$SEEDS" ]]; then
  export SEEDS
  SETENV_ARGS+=("--setenv=SEEDS=$SEEDS")
fi
if [[ "$INITIAL_RESUME" == "1" ]]; then
  export INITIAL_RESUME
  SETENV_ARGS+=("--setenv=INITIAL_RESUME=1")
fi
# Pair-scale / rest-pose escape hatches are read at task-registration import time, so they
# must cross into the transient unit just like the GPU pinning vars.
for _rat_var in RAT_PAIR RAT_PAIR_R RAT_PAIR_CZ RAT_REST_POSE RAT_BALL_CENTER_Z WANDB_MODE; do
  if [[ -n "${!_rat_var:-}" ]]; then
    export "$_rat_var"
    SETENV_ARGS+=("--setenv=$_rat_var=${!_rat_var}")
  fi
done

# Shared family tag: lets a two-GPU submission (GPU0 seed sweep + GPU1 single seed)
# reuse one BASE_RUN_TAG instead of each supervisor minting its own timestamp.
if [[ -n "${RUN_TAG:-}" ]]; then
  export RUN_TAG
  SETENV_ARGS+=("--setenv=RUN_TAG=$RUN_TAG")
fi

case "$CMD" in
  start)
    if systemctl --user is-active --quiet "$TRAIN_UNIT"; then
      echo "ERROR: $TRAIN_UNIT is already active. Refusing concurrent submission."
      exit 1
    fi
    mkdir -p "$LOG_ROOT"
    # Journal entries survive across submissions because the transient unit name is reused.
    # Record this submission's start so `logs` can filter out all older runs.
    date '+%Y-%m-%d %H:%M:%S' > "${LOG_START_FILE:-$LOG_ROOT/.train_service_start}"
    systemctl --user reset-failed "$TRAIN_UNIT" "$TB_UNIT" 2>/dev/null || true

    if ! systemctl --user is-active --quiet "$TB_UNIT"; then
      # Bypass `uv run` here too: it re-syncs the venv on every launch. That is what replaced
      # imageio-ffmpeg's bundled ffmpeg binary under a running training (2026-11-24, rc=1 on
      # the next video write). The venv is pinned by pyproject/uv.lock; don't re-resolve it.
      systemd-run --user --collect \
        --unit="$TB_UNIT" \
        --working-directory="$REPO_DIR" \
        --description="RotateAnyThings TensorBoard" \
        "$REPO_DIR/.venv/bin/tensorboard" --logdir "$LOG_ROOT" --host 127.0.0.1 --port 0
    fi

    # Launched through the supervisor: mjlab's env imports (mujoco + warp) crash at
    # interpreter start on this host, so the unit auto-retries and resumes from the
    # newest checkpoint instead of dying silently with status=139.
    systemd-run --user --collect \
      --unit="$TRAIN_UNIT" \
      --working-directory="$REPO_DIR" \
      --description="RotateAnyThings rl_games PPO Training" \
      --setenv=PYTHONUNBUFFERED=1 \
      ${SETENV_ARGS[@]+"${SETENV_ARGS[@]}"} \
      "$SUPERVISOR" "${TRAIN_ARGS[@]}"

    echo "Started $TRAIN_UNIT and $TB_UNIT"
    if [[ -n "$GPU" ]]; then
      echo "  GPU:    $GPU (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, EGL=$MUJOCO_EGL_DEVICE_ID)"
    fi
    echo "  Status: $0 status"
    echo "  Logs:   $0 logs"
    echo "  TB URL: $0 tb-url"
    echo "  Stop:   $0 stop"
    ;;
  foreground)
    cd "$REPO_DIR"
    exec "$SUPERVISOR" "${TRAIN_ARGS[@]}"
    ;;
  logs)
    # The transient unit name is reused, so `journalctl -u` alone interleaves every past
    # submission. Use the newest of: (a) the start time recorded by `start`, (b) the last
    # systemd "Started/Starting RotateAnyThings..." message (survives --collect).
    STATE_TS="$(date -d "$(cat "${LOG_START_FILE:-$LOG_ROOT/.train_service_start}" 2>/dev/null)" +%s 2>/dev/null || true)"
    UNIT_US="$(journalctl --user -u "$TRAIN_UNIT" -o json --no-pager 2>/dev/null \
      | jq -r --arg u "$TRAIN_UNIT" 'select(.USER_UNIT==$u and (.MESSAGE|test("^(Starting|Started) RotateAnyThings"))) | .__REALTIME_TIMESTAMP' \
      | tail -n 1)"
    CANDIDATES=()
    [[ -n "$STATE_TS" ]] && CANDIDATES+=("$STATE_TS")
    [[ -n "$UNIT_US" ]] && CANDIDATES+=("$((UNIT_US / 1000000))")
    if (( ${#CANDIDATES[@]} > 0 )); then
      SINCE_EPOCH="$(printf '%s\n' "${CANDIDATES[@]}" | sort -n | tail -n 1)"
      SINCE="$(date -d "@$SINCE_EPOCH" '+%Y-%m-%d %H:%M:%S')"
      exec journalctl --user -u "$TRAIN_UNIT" --since "$SINCE" -f
    fi
    # Never started (or no journal metadata): show a short tail, never -n all.
    exec journalctl --user -u "$TRAIN_UNIT" -n 200 -f
    ;;
  status)
    systemctl --user status "rotate-any-things-train*" "$TB_UNIT" --no-pager || true
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    ;;
  tb-url)
    journalctl --user -u "$TB_UNIT" --no-pager | grep -Eo 'http://127\.0\.0\.1:[0-9]+/?' | tail -n 1 || true
    ;;
  stop)
    if [[ -n "$GPU" ]]; then
      systemctl --user stop "$TRAIN_UNIT" 2>/dev/null || true
      echo "Stopped $TRAIN_UNIT (TensorBoard kept running for any other GPU)"
    else
      systemctl --user stop "rotate-any-things-train*" "$TB_UNIT" 2>/dev/null || true
      echo "Stopped all rotate-any-things-train* units and $TB_UNIT"
    fi
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true
    ;;
  *)
    echo "Usage: $0 [--gpu N] [--seed S] [--seeds 42,43,44] {start|start-3seeds|resume|foreground|foreground-3seeds|foreground-resume|logs|status|tb-url|stop} [rotate-train args...]"
    echo
    echo "  --gpu N           只用物理 GPU N（nvidia-smi 的下标），训练用 cuda:0，视频渲染也落在同一张卡。"
    echo "  --seeds 42,43,44  顺序跑多个 seed（每个 seed 独立目录 <timestamp>-s<seed> + 崩溃自动续训）。"
    echo "  start-3seeds      快捷启动 3-seed 实验（默认 SEEDS=42,43,44）。"
    echo "  resume            从最新 run（或配合 --run-tag / --checkpoint）续训。"
    exit 2
    ;;
esac
