"""Every object pair must share one recipe (.cursor/rules/uniform-object-pairs.mdc)."""

from pathlib import Path

import pytest

from rotate_any_things.direct import make_rotate_pair_direct_cfg
from rotate_any_things.recipe import recipe_hash, recipe_payload, stamp_recipe
from rotate_any_things.rl.ppo import PPOConfig
from rotate_any_things.rl.supermimic import Config


def _hash(
    trainer: object, object_type: str, object_pair: tuple[str, str] | None
) -> str:
    return recipe_hash(
        recipe_payload(
            trainer,
            make_rotate_pair_direct_cfg(
                object_type=object_type, object_pair=object_pair, num_envs=64, seed=0
            ),
        )
    )


@pytest.mark.parametrize("make", [PPOConfig, Config])
def test_all_pairs_share_recipe(make: type) -> None:
    pairs: list[tuple[str, tuple[str, str] | None]] = [
        ("baoding", None),
        ("cube", ("cube", "cube")),
        ("cylcube", ("cylinder", "cube")),
        ("duck", ("duck", "duck")),
    ]
    hashes: set[str] = {
        _hash(make(object_type=t, object_pair=p, seed=s), t, p)
        for s, (t, p) in enumerate(pairs)
    }
    assert len(hashes) == 1


def test_stamp_rejects_other_budget(tmp_path: Path) -> None:
    base: dict[str, object] = recipe_payload(PPOConfig(max_epochs=8000), {})
    stamp_recipe(tmp_path, base)
    stamp_recipe(tmp_path, base)
    with pytest.raises(ValueError, match="Recipe mismatch"):
        stamp_recipe(tmp_path, recipe_payload(PPOConfig(max_epochs=24000), {}))
