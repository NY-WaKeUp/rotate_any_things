#!/usr/bin/env bash
# Restart wrapper for rotate-train.
#
# Why this exists: on some Linux/CUDA hosts the *import* of mujoco + warp (i.e. every
# process that loads both native extensions) dies with SIGSEGV for roughly 10-50% of
# fresh interpreters, independent of warp/numpy/ml-dtypes versions (verified by bisecting
# `import mujoco`, `import warp`, `import mujoco, warp`). It is not a bug in this project;
# it kills training on startup and occasionally mid-run, so this wrapper retries and
# resumes from the newest checkpoint instead of leaving a dead unit behind.
#
# Run-directory policy: every `train_service.sh start` is a FRESH run in a new
# timestamped directory; `--resume` continues only the newest run of this task + reward
# version. rl_games no longer keeps a single "last" pointer in one fixed directory, so the
# old "always resume whatever .pth is newest on disk" behaviour is gone on purpose.
#
# Usage: scripts/train_supervisor.sh [rotate-train args...]
#   RESUME=1 (default) retries continue the run started by attempt 1.
#   Exit code 3 from rotate-train (reward/meta mismatch) is never retried.
set -uo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-10}"
RESUME="${RESUME:-1}"
RETRY_DELAY="${RETRY_DELAY:-10}"
TRAIN_BIN="${TRAIN_BIN:-$REPO_DIR/.venv/bin/rotate-train}"

# Bypass `uv run`: it re-resolves the project env on every launch, which is both slow and a
# source of surprise upgrades. The venv is pinned by pyproject + README instead.
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR" || exit 1

INITIAL_RESUME="${INITIAL_RESUME:-0}"
HAS_CHECKPOINT=0
HAS_RUN_TAG=0
for arg in "$@"; do
  case "$arg" in
    --resume) INITIAL_RESUME=1 ;;
    --checkpoint|--checkpoint=*) HAS_CHECKPOINT=1 ;;
    --run-tag|--run-tag=*) HAS_RUN_TAG=1 ;;
  esac
done

BASE_RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"

run_one_tag() {
  local tag="$1"
  shift
  local attempt=1
  while (( attempt <= MAX_ATTEMPTS )); do
    local extra=()
    if [[ -n "$tag" && "$HAS_RUN_TAG" == "0" && "$HAS_CHECKPOINT" == "0" ]]; then
      extra+=(--run-tag "$tag")
    fi
    if [[ "$INITIAL_RESUME" == "1" ]] || ( [[ "$RESUME" == "1" ]] && (( attempt > 1 )) ); then
      if [[ "$HAS_CHECKPOINT" == "0" ]]; then
        extra+=(--resume)
      fi
      echo "[supervisor] attempt $attempt/$MAX_ATTEMPTS resuming${tag:+ run tag $tag}"
    else
      echo "[supervisor] attempt $attempt/$MAX_ATTEMPTS fresh run tag $tag"
    fi

    "$TRAIN_BIN" "$@" "${extra[@]}"
    local rc=$?
    if (( rc == 0 )); then
      echo "[supervisor] run${tag:+ tag $tag} finished cleanly"
      return 0
    fi
    if (( rc == 3 )); then
      echo "[supervisor] rc=3: reward/task meta mismatch, refusing to retry" >&2
      exit 3
    fi
    echo "[supervisor] attempt $attempt${tag:+ for $tag} crashed rc=$rc"
    attempt=$(( attempt + 1 ))
    if (( attempt <= MAX_ATTEMPTS )); then
      sleep "$RETRY_DELAY"
    fi
  done

  echo "[supervisor] giving up${tag:+ on $tag} after $MAX_ATTEMPTS attempts" >&2
  return 1
}

if [[ -n "${SEEDS:-}" ]]; then
  # Multi-seed sweep (e.g. SEEDS="42 43 44" or "42,43,44"): sequential supervised runs,
  # each with its own isolated run directory tag (<timestamp>-s<seed>) and --seed.
  SEED_LIST="${SEEDS//,/ }"
  for s in $SEED_LIST; do
    echo "[supervisor] === starting seed $s (tag ${BASE_RUN_TAG}-s${s}) ==="
    run_one_tag "${BASE_RUN_TAG}-s${s}" "$@" --seed "$s" || exit $?
  done
  echo "[supervisor] all seeds ($SEED_LIST) finished cleanly"
  exit 0
else
  # When resuming without an explicit --run-tag, pass empty tag so rotate-train --resume
  # resolves the latest existing run directory instead of creating a new timestamped one.
  if [[ "$INITIAL_RESUME" == "1" && -z "${RUN_TAG:-}" && "$HAS_RUN_TAG" == "0" ]]; then
    run_one_tag "" "$@"
  else
    run_one_tag "$BASE_RUN_TAG" "$@"
  fi
  exit $?
fi
