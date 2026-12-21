"""Print what an env actually is: dims, reward terms, and one step's per-term values.

    uv run rotate-probe --device cuda:1

The point is to answer "what does this env give me" without writing another probe script.
Everything it needs to build the env comes from ``rotate_any_things.envs.make_env``.
"""

from __future__ import annotations

import argparse
import sys

from rotate_any_things.envs import DEFAULT_DEVICE, DEFAULT_TASK, TASKS, make_env


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="rotate-probe", description=__doc__)
    p.add_argument("--task", default=DEFAULT_TASK, choices=TASKS)
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--device", default=DEFAULT_DEVICE)
    p.add_argument("--play", action="store_true", help="build the play cfg instead of train")
    return p.parse_args()


def main() -> None:
    args = _parse()
    env = make_env(
        task=args.task,
        num_envs=args.num_envs,
        device=args.device,
        play=args.play,
    )
    print("task        %s%s" % (args.task, "  (play)" if args.play else ""))
    print("device      %s   num_envs %d   episode %d steps" % (
        args.device, env.num_envs, env.max_episode_length))

    for group, dims in env.observation_manager.group_obs_dim.items():
        print("obs.%-8s %s" % (group, [int(d) for d in dims]))
    print("action      %d" % int(env.action_manager.total_action_dim))
    try:
        print("joints      %d" % int(env.scene["robot"].num_joints))
    except Exception:  # noqa: BLE001 - robot naming differs across mjlab versions
        pass

    names = list(env.reward_manager.active_terms)
    # mjlab keeps the per-term configs next to the names; weights are the contract, print them.
    cfgs = getattr(env.reward_manager, "_term_cfgs", None)
    weights = [float(c.weight) for c in cfgs] if cfgs is not None else None
    print("reward terms (%d):" % len(names))
    for i, name in enumerate(names):
        w = "" if weights is None else "   w=%g" % weights[i]
        print("  [%d] %s%s" % (i, name, w))

    # One zero-action step, so a reader can see the *sign and scale* of every term. Note that
    # per-term values are already weight*scale*dt-composed; this task uses scale_by_dt=False.
    # ``make_env`` only builds: without this reset the step runs on the un-initialised state
    # (objects at their XML pose, which is outside the palm box -> a spurious -3 fall penalty).
    import torch

    env.reset()

    obs, rew, terminated, truncated, extras = env.step(
        torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=args.device))
    terms = env.reward_manager._step_reward
    print("one step (zero action): reward sum %s" % [round(float(v), 4) for v in rew])
    for i, name in enumerate(names):
        print("  %-22s %s" % (name, [round(float(v), 4) for v in terms[:, i]]))
    if terminated.any() or truncated.any():
        print("WARNING: terminated/truncated fired on the first step "
              "(terminated=%s truncated=%s)" % (
                  terminated.tolist(), truncated.tolist()))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
