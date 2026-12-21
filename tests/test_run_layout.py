"""Unit tests for run_layout (stdlib only, no mujoco/warp/torch).

Run: .venv/bin/python tests/test_run_layout.py
"""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

# Load run_layout by file path: importing the `rl` package would pull in mjlab/mujoco/warp,
# which segfaults on ~10-50% of fresh interpreters on this host (see train_supervisor.sh).
_MOD = Path(__file__).resolve().parent.parent / "src/rotate_any_things/rl/run_layout.py"
if not _MOD.is_file():  # running from a scratch copy of the script
    _MOD = Path(__file__).resolve().parent / "run_layout.py"
_spec = importlib.util.spec_from_file_location("run_layout", _MOD)
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print("ok   %s" % name)
    else:
        print("FAIL %s %s" % (name, detail))
        FAILS.append(name)


class FakeTerm:
    def __init__(self, func, weight, params=None):
        self.func = func
        self.weight = weight
        self.params = params or {}


def spin(env, **kw):
    pass


def ret(env, **kw):
    pass


def make_spec(ring_weight=0.1, tol=(0.01, 0.02)):
    return rl.reward_spec({
        "spin_angle": FakeTerm(spin, 1.0, {"mode": "both", "scale": 0.5}),
        "ring_little_open": FakeTerm(ret, ring_weight, {"tolerance": tol}),
    })


# ---------------------------------------------------------------- spec / fingerprint
spec_a = make_spec(0.1, (0.01, 0.02))
spec_b = make_spec(1.0, (0.01, 0.02))               # the ep_5000 era weight
spec_c = make_spec(0.1, [0.01, 0.02])               # list vs tuple must normalize identically

check("spec names", sorted(spec_a) == ["ring_little_open", "spin_angle"], spec_a)
check("func recorded", spec_a["spin_angle"]["func"] == "spin", spec_a["spin_angle"])
check("tuple normalizes to list",
      spec_a["ring_little_open"]["params"]["tolerance"] == [0.01, 0.02],
      spec_a["ring_little_open"])
fp_a, fp_b = rl.reward_fingerprint(spec_a), rl.reward_fingerprint(spec_b)
check("fingerprint stable", rl.reward_fingerprint(spec_a) == fp_a, fp_a)
check("tuple/list same fp", rl.reward_fingerprint(spec_c) == fp_a)
check("weight change changes fp", fp_a != fp_b, "%s vs %s" % (fp_a, fp_b))


# ---------------------------------------------------------------- directory helpers
def touch_ckpt(run_root, name, fname, mtime=None):
    nn = Path(run_root) / name / "nn"
    nn.mkdir(parents=True, exist_ok=True)
    p = nn / fname
    p.write_bytes(b"stub")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


with tempfile.TemporaryDirectory() as td:
    base = rl.run_base(td, "RotateAnyThings-ShadowHand-Baoding-v0", "test_reward")
    name = rl.experiment_name("RotateAnyThings-ShadowHand-Baoding-v0", "test_reward")
    check("base path", str(base).endswith("runs?/RotateAnyThings_ShadowHand_Baoding_v0/test_reward")
          or "RotateAnyThings_ShadowHand_Baoding_v0/test_reward" in str(base), str(base))
    check("experiment name", name == "RotateAnyThings_ShadowHand_Baoding_v0_test_reward", name)

    r1 = rl.new_run_dir(base, stamp="20261123-120000")
    check("fresh dir does not exist yet", not r1.exists(), str(r1))
    r1.mkdir(parents=True)
    r2 = rl.new_run_dir(base, stamp="20261123-120000")
    check("same-second collision -> -2", r2.name == "20261123-120000-2", r2.name)

    # two complete runs, different times
    touch_ckpt(r1, name, "last_x_ep_1.pth", mtime=1000)
    r3 = rl.new_run_dir(base, stamp="20261124-090000")
    touch_ckpt(r3, name, "last_x_ep_2.pth", mtime=2000)

    check("neither-seen-yet run ignored",
          rl.latest_run_dir(base, name).name == "20261124-090000",
          str(rl.latest_run_dir(base, name)))
    check("latest checkpoint by mtime",
          rl.latest_checkpoint(r3, name).name == "last_x_ep_2.pth",
          str(rl.latest_checkpoint(r3, name)))

    # Continuously updated best <name>.pth must beat an older last_*.pth by mtime.
    touch_ckpt(r3, name, f"{name}.pth", mtime=3000)
    check(
        "best name.pth wins over older last_*.pth",
        rl.latest_checkpoint(r3, name).name == f"{name}.pth",
        str(rl.latest_checkpoint(r3, name)),
    )

    # a directory that only holds summaries/ (crash before first save) must not win
    r4 = rl.new_run_dir(base, stamp="20261125-090000")
    (r4 / name / "summaries").mkdir(parents=True)
    check("empty run ignored",
          rl.latest_run_dir(base, name).name == "20261124-090000",
          str(rl.latest_run_dir(base, name)))

    # meta round-trip + diff
    mp = rl.meta_file(r3, name)
    meta = rl.make_meta(task="t", reward_version="test_reward", spec=spec_a, git_commit="abc1234")
    rl.write_meta(mp, meta)
    check("meta written next to nn", mp.parent.name == name and mp.is_file(), str(mp))
    check("meta round trip", rl.read_meta(mp)["reward_fingerprint"] == fp_a)
    merged = rl.merge_meta(mp, obs_dim=186)
    check("meta merge dims",
          merged["obs_dim"] == 186 and rl.read_meta(mp).get("action_dim") is None, merged.get("obs_dim"))

    check("resume same spec -> no diff", rl.meta_diff(meta, rl.read_meta(mp)) == [])
    stale = dict(meta, rewards=spec_b, reward_fingerprint=fp_b)
    diffs = rl.meta_diff(meta, stale)
    check("weight change detected",
          any("ring_little_open" in d and "weight" in d for d in diffs), diffs)
    check("version change detected",
          any("reward_version" in d for d in rl.meta_diff(dict(meta, reward_version="old"), meta)), "")
    check("missing meta reported",
          rl.meta_diff(meta, None) == ["meta.json 缺失（历史 run 或不是本流程产生的）"],
          str(rl.meta_diff(meta, None)))
    check("extra term detected",
          any("new_term" in d for d in rl.meta_diff({**meta, "rewards": {**spec_a, "new_term": {"weight": 1.0}}}, meta)),
          "")

    # ---- resolve_run: ONE run identity per submission
    # Regression this guards: attempt 1 crashes before creating its run dir; attempt 2 used to
    # fall back to "newest run on disk" and silently continue an unrelated run.
    other = rl.new_run_dir(base, stamp="20261123-173806")   # an unrelated, newer run
    touch_ckpt(other, name, "last_y_ep_900.pth", mtime=1_600_000_000)

    tagged_root, is_resume = rl.resolve_run(base, name, resume=True, run_tag="20261126-100000")
    check("tagged resume with missing dir creates that run (not the newest one)",
          tagged_root.name == "20261126-100000" and not is_resume, str(tagged_root))
    (tagged_root / name / "nn").mkdir(parents=True)

    again, is_resume = rl.resolve_run(base, name, resume=True, run_tag="20261126-100000")
    check("tagged resume now continues that run", again == tagged_root and is_resume, str(again))

    tagged2, _ = rl.resolve_run(base, name, resume=True, run_tag="20261126-100000")
    check("tagged resume is idempotent (no -2 suffix)", tagged2 == tagged_root, str(tagged2))

    check("fresh + tag creates exactly that dir",
          rl.resolve_run(base, name, run_tag="20261127-080000")[0].name == "20261127-080000")
    check("fresh without tag still timestamps a new dir",
          rl.resolve_run(base, name)[0].name not in ("20261123-173806", "20261124-090000"))

    empty = Path(tempfile.mkdtemp())
    none_root, is_resume = rl.resolve_run(empty, name, resume=True)
    check("resume on empty base starts fresh", not is_resume and none_root.parent == empty, str(none_root))
    newest, is_resume = rl.resolve_run(base, name, resume=True)
    check("untagged resume picks the newest run",
          is_resume and newest.name == "20261123-173806", str(newest))

    # ---- video_dir: one clips dir per process attempt
    vdir = rl.video_dir(base, name, stamp="20261124-101500")
    check("video_dir nests under run name/videos/train",
          vdir == base / name / "videos" / "train" / "20261124-101500", str(vdir))
    check("video_dir has no filesystem side effect", not vdir.exists())
    check("video_dir keeps play clips apart",
          rl.video_dir(base, name, "play", stamp="20261124-101500").parent.name == "play")

print()
if FAILS:
    print("%d FAILED: %s" % (len(FAILS), FAILS))
    sys.exit(1)
print("all run_layout tests passed")
