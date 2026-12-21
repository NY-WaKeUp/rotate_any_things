"""Interface tests for the play entrypoint and the rl_games env name.

Neither subject needs an env to be meaningful, so this stays a fast, warp-free test:
- ``play_argv`` is a pure function of argv;
- the registry name must exist exactly once in ``src/`` (the PPO config imports the constant).
"""

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAILED = []


def check(name, ok, detail=None):
    if ok:
        print("ok   " + name)
    else:
        print("FAIL " + name + ("" if detail is None else "  ->  " + repr(detail)))
        FAILED.append(name)


# ---- load play.py without importing the (heavy) real train module: stub the package chain
CALLS = []
_train_stub = types.ModuleType("rotate_any_things.scripts.train")
_train_stub.main = lambda argv=None: CALLS.append(argv)
_pkg = types.ModuleType("rotate_any_things")
_pkg.__path__ = []
_scripts = types.ModuleType("rotate_any_things.scripts")
_scripts.__path__ = []
sys.modules.update({
    "rotate_any_things": _pkg,
    "rotate_any_things.scripts": _scripts,
    "rotate_any_things.scripts.train": _train_stub,
})

_spec = importlib.util.spec_from_file_location(
    "play_under_test", ROOT / "src" / "rotate_any_things" / "scripts" / "play.py")
play = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = play
_spec.loader.exec_module(play)

check("play imports the training entrypoint, not a separate program",
      play.train_main is _train_stub.main)
check("PLAY_FLAG is --play", play.PLAY_FLAG == "--play", play.PLAY_FLAG)

# ---- play_argv: force the flag, never duplicate it
cases = [
    ([], ["--play"]),
    (["--task", "X"], ["--play", "--task", "X"]),
    (["--play", "--task", "X"], ["--play", "--task", "X"]),
    (["--task", "X", "--play"], ["--play", "--task", "X"]),
    (["--checkpoint", "a.pth", "--num-envs", "2"], ["--play", "--checkpoint", "a.pth", "--num-envs", "2"]),
]
for argv, expected in cases:
    got = play.play_argv(argv)
    check("play_argv(%r) == %r" % (argv, expected), got == expected, got)
    check("  ...--play appears exactly once for %r" % (argv,), got.count("--play") == 1, got)
    check("  ...other args preserved in order for %r" % (argv,),
          [a for a in got if a != "--play"] == [a for a in argv if a != "--play"], got)

# ---- main(): sys.argv[1:] goes through play_argv, no global mutation
CALLS.clear()
_orig = sys.argv
sys.argv = ["rotate-play", "--task", "T", "--play"]
try:
    play.main()
finally:
    sys.argv = _orig
check("main() hands play_argv(sys.argv[1:]) to train", CALLS == [["--play", "--task", "T"]], CALLS)
check("main() does not mutate sys.argv", sys.argv is _orig and "--play" not in [a for a in sys.argv[1:2]],
      sys.argv)

# ---- train.py must accept an explicit argv list (that is what play relies on)
train_src = (ROOT / "src" / "rotate_any_things" / "scripts" / "train.py").read_text(encoding="utf-8")
check("train.main takes argv", "def main(argv: list[str] | None = None) -> None:" in train_src)
check("train parses the argv it was given", "tyro.cli(TrainArgs, args=argv)" in train_src)
check("train no longer parses bare sys.argv", "tyro.cli(TrainArgs)" not in train_src)
check(
    "train passes run_args['checkpoint'] on training --resume too",
    'elif resume and ckpt is not None:' in train_src
    and train_src.count('run_args["checkpoint"] = str(ckpt)') >= 2,
)

# ---- the registry name lives in exactly one place
hits = [p for p in (ROOT / "src").rglob("*.py") if "mjlab_rlgpu" in p.read_text(encoding="utf-8")]
check("exactly one source file mentions mjlab_rlgpu", len(hits) == 1, [str(h) for h in hits])
if hits:
    check("...and it is the rl_games wrapper", hits[0].name == "rl_games_wrapper.py", hits[0].name)
    body = hits[0].read_text(encoding="utf-8")
    check("...as a single constant definition", body.count("mjlab_rlgpu") == 1, body.count("mjlab_rlgpu"))
cfg_src = (ROOT / "src" / "rotate_any_things" / "tasks" / "rotate_multi" / "rl_games_cfg.py"
           ).read_text(encoding="utf-8")
check("rl_games cfg uses the constant", '"env_name": RL_GAMES_ENV_NAME,' in cfg_src)
check("rl_games cfg imports it from the wrapper",
      "from rotate_any_things.rl.rl_games_wrapper import RL_GAMES_ENV_NAME" in cfg_src)

if FAILED:
    print("\n%d FAILED: %s" % (len(FAILED), FAILED))
    raise SystemExit(1)
print("\nall play_argv tests passed")
