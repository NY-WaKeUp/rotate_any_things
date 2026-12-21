#!/usr/bin/env bash
# Sequential multi-task training queue, one queue per GPU.
#
# Usage:
#   scripts/train_queue.sh <gpu> <task-spec> [<task-spec> ...]
#   <task-spec>  TASK_ID  or  TASK_ID:ENV=VAL[,ENV=VAL]
#
# Every task runs the 3-seed sweep (SEEDS=42 43 44) under the rest-anchored
# half_grip preset. train_supervisor.sh retries the SIGSEGV-prone interpreter
# crashes and resumes the newest checkpoint; a task that ultimately fails stops
# the queue so a broken run cannot silently chain into the next task.
set -uo pipefail

REPO_DIR="${REPO_DIR:-$HOME/rotate_any_things}"

GPU="${1:?usage: train_queue.sh <gpu> <task>...}"
shift

if ! [[ "$GPU" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU 下标必须是整数，收到 $GPU" >&2
  exit 1
fi

# Pin the physical GPU: CVD limits torch/warp, EGL gets the physical index
# (EGL is NOT filtered by CVD, see train_service.sh header), training uses cuda:0.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_EGL_DEVICE_ID="$GPU"

# Rest-anchored half-grip initial pose for every task in this generation.
export RAT_REST_POSE=half_grip
export SEEDS="42 43 44"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

TRAIN_ARGS=(
  --num-envs 1024
  --minibatch-size 2048
  --max-epochs 5000
  --device cuda:0
)

cd "$REPO_DIR" || exit 1

for spec in "$@"; do
  task="${spec%%:*}"
  kv="${spec#*:}"
  if [[ "$kv" == "$spec" ]]; then
    kv=""
  fi

  echo "[queue gpu$GPU] === $(date '+%Y-%m-%d %H:%M:%S') start task=$task env=${kv:-<default>} ==="
  if [[ -n "$kv" ]]; then
    # Per-task env overrides (e.g. RAT_PAIR_R=0.020 for the narrow bottle).
    # shellcheck disable=SC2086
    env ${kv} ./scripts/train_supervisor.sh --task "$task" "${TRAIN_ARGS[@]}"
  else
    ./scripts/train_supervisor.sh --task "$task" "${TRAIN_ARGS[@]}"
  fi
  rc=$?
  echo "[queue gpu$GPU] task=$task exited rc=$rc"
  if (( rc != 0 )); then
    echo "[queue gpu$GPU] aborting: $task failed" >&2
    exit "$rc"
  fi
done

echo "[queue gpu$GPU] all $# task(s) finished cleanly"
