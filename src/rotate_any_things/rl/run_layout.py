"""Run-directory layout and reward fingerprinting.

Deliberately stdlib-only: importable without mujoco/warp/torch, so the "which run, which
checkpoint, does the meta match" logic can be unit-tested instantly.

Layout::

    runs/<task_slug>/<reward_version>/<YYYYmmdd-HHMMSS>[-n]/<task_slug>_<reward_version>/
        meta.json
        nn/last_<name>_ep_*.pth
        summaries/
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _normalize(value: Any) -> Any:
    """Canonical, JSON-safe view of a reward param tree."""
    if isinstance(value, Mapping):
        return {str(k): _normalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return repr(value)  # tensors, callables, custom objects: stable-ish repr


def reward_spec(terms: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Plain-dict description of a rewards mapping (term name -> func/weight/params)."""
    spec: dict[str, dict[str, Any]] = {}
    for name in sorted(terms):
        term = terms[name]
        fn = getattr(term, "func", None)
        spec[name] = {
            "func": getattr(fn, "__name__", repr(fn)),
            "weight": float(getattr(term, "weight", 0.0)),
            "params": _normalize(getattr(term, "params", {}) or {}),
        }
    return spec


def reward_fingerprint(spec: Mapping[str, Any]) -> str:
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def task_slug(task: str) -> str:
    return task.replace("-", "_")


def experiment_name(task: str, reward_version: str) -> str:
    return f"{task_slug(task)}_{reward_version}"


def run_base(root: str | Path, task: str, reward_version: str) -> Path:
    return Path(root) / task_slug(task) / reward_version


def new_run_dir(base: str | Path, stamp: str | None = None) -> Path:
    """A fresh, unused run directory under ``base`` (same-second collisions get ``-2``)."""
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    cand = Path(base) / stamp
    n = 1
    while cand.exists():
        n += 1
        cand = Path(base) / f"{stamp}-{n}"
    return cand


def resolve_run(
    base: str | Path,
    name: str,
    *,
    resume: bool = False,
    run_tag: str | None = None,
) -> tuple[Path, bool]:
    """Which run directory this process writes to, and whether it continues existing weights.

    A supervisor uses ONE ``run_tag`` for the whole submission: attempt 1 creates
    ``base/<tag>``, and every later attempt calls with ``resume=True`` and the same tag. So a
    crash *before the first checkpoint* still lands in the run this submission owns, instead of
    silently adopting whatever run happens to be newest on disk (which is how a 12k-env run
    once "resumed" an unrelated 512-env smoke run).

    ``run_tag=None`` keeps the human semantics: resume the newest run, else start a fresh
    timestamped one.
    """
    base = Path(base)
    if not resume:
        return new_run_dir(base, stamp=run_tag), False
    if run_tag is not None:
        tagged = base / run_tag
        if tagged.is_dir():
            return tagged, True
        # The earlier attempt died before creating its directory: this submission's run does not
        # exist yet, so create it. It must not fall through to latest_run_dir.
        return new_run_dir(base, stamp=run_tag), False
    found = latest_run_dir(base, name)
    if found is None:
        return new_run_dir(base), False
    return found, True


def _checkpoint_candidates(run_root: str | Path, name: str) -> list[Path]:
    """Periodic ``last_*.pth`` plus the continuously updated best ``<name>.pth``."""
    nn: Path = Path(run_root) / name / "nn"
    if not nn.is_dir():
        return []
    cks: list[Path] = list(nn.glob("last_*.pth"))
    best: Path = nn / f"{name}.pth"
    if best.is_file():
        cks.append(best)
    return cks


def _ckpt_mtime(run_root: str | Path, name: str) -> float:
    """mtime of the newest checkpoint of ``name`` inside ``run_root`` (-inf if none)."""
    cks: list[Path] = _checkpoint_candidates(run_root, name)
    if not cks:
        return float("-inf")
    return max(p.stat().st_mtime for p in cks)


def latest_run_dir(base: str | Path, name: str) -> Path | None:
    """Run directory under ``base`` with the newest checkpoint of ``name``.

    Ranking is by checkpoint mtime, not by directory mtime: a directory's mtime also moves
    when summaries/ are written, and two run dirs created within the same second are
    indistinguishable by it. Name is only a tie-breaker.
    """
    base = Path(base)
    if not base.is_dir():
        return None
    runs = [d for d in base.iterdir() if d.is_dir() and _ckpt_mtime(d, name) > float("-inf")]
    if not runs:
        return None
    return max(runs, key=lambda d: (_ckpt_mtime(d, name), d.name))


def latest_checkpoint(run_root: str | Path, name: str) -> Path | None:
    cks: list[Path] = _checkpoint_candidates(run_root, name)
    if not cks:
        return None
    return max(cks, key=lambda p: p.stat().st_mtime)


def meta_file(run_root: str | Path, name: str) -> Path:
    return Path(run_root) / name / "meta.json"


def video_dir(
    run_root: str | Path, name: str, kind: str = "train", stamp: str | None = None
) -> Path:
    """Per-process directory for training (``kind="train"``) or play clips.

    A resumed attempt restarts the env step counter at 0, so its ``train-step-*.mp4``
    filenames would overwrite the previous attempt's clips. One subdirectory per process
    keeps every attempt's videos; the supervisor retries land in the same run, side by side.
    """
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(run_root) / name / "videos" / kind / stamp


def read_meta(path: str | Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def write_meta(path: str | Path, meta: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )


def merge_meta(path: str | Path, **fields: Any) -> dict[str, Any]:
    meta = read_meta(path) or {}
    meta.update(fields)
    write_meta(path, meta)
    return meta


def make_meta(
    *,
    task: str,
    reward_version: str,
    spec: Mapping[str, Any],
    git_commit: str | None = None,
) -> dict[str, Any]:
    return {
        "task": task,
        "reward_version": reward_version,
        "rewards": dict(spec),
        "reward_fingerprint": reward_fingerprint(spec),
        "git_commit": git_commit,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def meta_diff(
    expected: Mapping[str, Any], found: Mapping[str, Any] | None
    ) -> list[str]:
    """Human-readable differences between the current spec and a run's meta.json."""
    if found is None:
        return ["meta.json 缺失（历史 run 或不是本流程产生的）"]
    diffs: list[str] = []
    for key in ("task", "reward_version", "reward_fingerprint"):
        if expected.get(key) != found.get(key):
            diffs.append("%s: 现在 %r / 该 run 是 %r" % (key, expected.get(key), found.get(key)))
    exp_terms = expected.get("rewards", {}) or {}
    got_terms = found.get("rewards", {}) or {}
    for name in sorted(set(exp_terms) | set(got_terms)):
        exp, got = exp_terms.get(name), got_terms.get(name)
        if exp == got:
            continue
        if exp is None:
            diffs.append("term %s: 现在已不存在" % name)
        elif got is None:
            diffs.append("term %s: 该 run 里没有这一项" % name)
        else:
            if exp.get("weight") != got.get("weight"):
                diffs.append("term %s: weight %s -> %s" % (name, got.get("weight"), exp.get("weight")))
            if exp.get("params") != got.get("params"):
                diffs.append("term %s: params 变了" % name)
    return diffs


def git_commit(repo: str | Path | None = None) -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(repo or Path.cwd()), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:  # noqa: BLE001 - git absent / not a repo
        return None
    return out.stdout.strip() or None
