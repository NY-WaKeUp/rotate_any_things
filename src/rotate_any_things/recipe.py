"""Recipe identity shared by every object pair.

All pairs must train with the same recipe and budget (.cursor/rules/uniform-object-pairs.mdc).
A recipe is the trainer config plus the environment config with object geometry and run
bookkeeping removed; its hash is stamped into each run directory so runs can be compared.

    python -m rotate_any_things.recipe RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# Fields that legitimately differ between object pairs (identity and derived geometry).
OBJECT_FIELDS: frozenset[str] = frozenset(
    {
        "object_type",
        "object_pair",
        "pairs",
        "object_label",
        "scene",
        "pair_extents",
        "pair_support_verts",
        "workspace_box",
    }
)
# Fields that do not change what is trained (seeds, devices, IO, logging, compilation).
RUN_FIELDS: frozenset[str] = frozenset(
    {
        "seed",
        "device",
        "learner_device",
        "viewer",
        "resume",
        "checkpoint",
        "model_checkpoint",
        "out_dir",
        "log_dir",
        "logger",
        "wandb",
        "wandb_project",
        "wandb_entity",
        "wandb_mode",
        "wandb_base_url",
        "log_interval",
        "save_interval",
        "profile",
        "compile",
        "compile_ppo",
        "compile_policy",
        "compile_policy_dynamic",
    }
)
# Trainer-side CLI forwarders/resume overrides: excluded from ``trainer`` only so
# effective ADR schedule values remain hashed inside ``env`` (preserving legacy hashes).
TRAINER_OVERRIDE_FIELDS: frozenset[str] = frozenset(
    {
        "adr_advance_phases",
        "adr_retreat_phases",
        "adr_min_gate_level",
        "adr_update_interval_steps",
        "resume_curriculum_level",
        "resume_init_rand_level",
        "resume_adr_level",
    }
)
# Environment variables read by the env outside its config object.
RECIPE_ENV_VARS: tuple[str, ...] = ("RAT_BALL_CENTER_Z",)
RECIPE_FILE: str = "recipe.json"


def serialize(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {f.name: serialize(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): serialize(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize(v) for v in value]
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def recipe_payload(trainer_cfg: Any, env_cfg: Any) -> dict[str, Any]:
    excluded: frozenset[str] = OBJECT_FIELDS | RUN_FIELDS
    excluded_trainer: frozenset[str] = excluded | TRAINER_OVERRIDE_FIELDS
    trainer: dict[str, Any] = serialize(trainer_cfg)
    env: dict[str, Any] = serialize(env_cfg)
    return {
        "trainer": {k: v for k, v in trainer.items() if k not in excluded_trainer},
        "env": {k: v for k, v in env.items() if k not in excluded},
        "environ": {k: os.environ.get(k) for k in RECIPE_ENV_VARS},
    }


def recipe_hash(payload: dict[str, Any]) -> str:
    text: str = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def stamp_recipe(directory: Path, payload: dict[str, Any], *, create: bool = True) -> str:
    """Write ``recipe.json`` into ``directory``; refuse to mix recipes in one run directory.

    With ``create=False`` an existing file is verified and a missing one is left alone
    (legacy runs predating recipe stamping).
    """
    digest: str = recipe_hash(payload)
    path: Path = directory / RECIPE_FILE
    if path.exists():
        stored: str = json.loads(path.read_text())["hash"]
        if stored != digest:
            raise ValueError(
                f"Recipe mismatch in {directory}: stored {stored}, current {digest}. "
                "All object pairs must share one recipe and budget."
            )
    elif create:
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"hash": digest, "recipe": payload}, indent=2, sort_keys=True))
    return digest


def main(argv: list[str]) -> int:
    hashes: dict[str, list[str]] = {}
    run: str
    for run in argv:
        digest: str = json.loads((Path(run) / RECIPE_FILE).read_text())["hash"]
        hashes.setdefault(digest, []).append(run)
    digest_key: str
    runs: list[str]
    for digest_key, runs in hashes.items():
        print(f"{digest_key}: {' '.join(runs)}")
    return 0 if len(hashes) == 1 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
