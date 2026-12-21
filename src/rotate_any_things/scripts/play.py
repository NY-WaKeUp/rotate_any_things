"""rl_games PPO evaluation entrypoint for RotateAnyThings.

Play is not a separate program: it is the training entrypoint with ``--play`` forced. This module
therefore owns exactly one thing — how that flag is spliced into the argument list — so the
behaviour can be tested without building an env.
"""

from __future__ import annotations

import sys

from rotate_any_things.scripts.train import main as train_main

PLAY_FLAG = "--play"


def play_argv(argv: list[str]) -> list[str]:
    """``argv`` with ``--play`` forced, and any copy the caller already passed dropped."""
    return [PLAY_FLAG, *[arg for arg in argv if arg != PLAY_FLAG]]


def main() -> None:
    train_main(play_argv(sys.argv[1:]))


if __name__ == "__main__":
    main()
