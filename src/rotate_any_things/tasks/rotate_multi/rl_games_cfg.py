"""rl_games PPO configuration matching official IsaacGymEnvs ShadowHandPPO.yaml."""

from __future__ import annotations

from typing import Any

from rotate_any_things.rl.rl_games_wrapper import RL_GAMES_ENV_NAME


def make_rl_games_ppo_cfg(
    experiment_name: str = "rotate_any_things",
    train_dir: str = "runs",
    run_name: str | None = None,
    num_actors: int = 512,
    max_epochs: int = 5000,
    horizon_length: int = 8,
    minibatch_size: int = 1024,
    device: str = "cuda:0",
    seed: int = 42,
    asymmetric: bool = True,
) -> dict[str, Any]:
    """Build an rl_games config dict matching official IsaacGymEnvs ShadowHandPPO.yaml."""
    batch_size = num_actors * horizon_length
    mb_size = min(minibatch_size, batch_size)
    while batch_size % mb_size != 0 and mb_size > 1:
        mb_size -= 1

    config: dict[str, Any] = {
        "name": run_name or experiment_name,
        "full_experiment_name": experiment_name,
        "train_dir": train_dir,
        "env_name": RL_GAMES_ENV_NAME,
        "multi_gpu": False,
        "ppo": True,
        "mixed_precision": False,
        # rl_games 新版默认 `torch_compile: True`（torch_runner.py:206 的 .get(..., True)），
        # 会把 actor 和 central-value critic 都包进 torch.compile(mode="default")。在
        # 20480/24576 envs 上这会**间歇**在 critic 的反向炸 NaN（记录了栈：
        # central_value.py train_critic → loss.backward() →
        # `Function 'PowBackward0' returned nan values`）。早期 rl_games
        # （IsaacGymEnvs 时代）本来没有编译路径，关掉它是回到既有行为，不是偏离。
        "torch_compile": False,
        "normalize_input": True,
        "normalize_value": True,
        "value_bootstrap": True,
        "num_actors": num_actors,
        "reward_shaper": {"scale_value": 0.01},
        "normalize_advantage": True,
        "gamma": 0.99,
        "tau": 0.95,
        "learning_rate": 5e-4,
        "lr_schedule": "adaptive",
        "schedule_type": "standard",
        "kl_threshold": 0.016,
        "score_to_win": 100000,
        "max_epochs": max_epochs,
        "save_best_after": 100,
        # Dense enough that a mid-run restart loses at most ~100 epochs (was 500).
        "save_frequency": 100,
        "print_stats": True,
        "grad_norm": 1.0,
        "entropy_coef": 0.0,
        "truncate_grads": True,
        "e_clip": 0.2,
        "horizon_length": horizon_length,
        "minibatch_size": mb_size,
        "mini_epochs": 5,
        "critic_coef": 4,
        "clip_value": True,
        "seq_len": 4,
        "bounds_loss_coef": 0.0001,
        "device": device,
        "device_name": device,
        "player": {
            "deterministic": True,
            "games_num": 100000,
            "print_stats": True,
        },
    }

    if asymmetric:
        config["central_value_config"] = {
            "minibatch_size": mb_size,
            "mini_epochs": 5,
            "learning_rate": 5e-4,
            "lr_schedule": "adaptive",
            "schedule_type": "standard",
            "kl_threshold": 0.016,
            "clip_value": True,
            "normalize_input": True,
            "truncate_grads": True,
            "network": {
                "name": "actor_critic",
                "central_value": True,
                "mlp": {
                    "units": [512, 512, 256, 128],
                    "activation": "elu",
                    "d2rl": False,
                    "initializer": {"name": "default"},
                    "regularizer": {"name": "None"},
                },
            },
        }

    return {
        "params": {
            "seed": seed,
            "algo": {"name": "a2c_continuous"},
            "model": {"name": "continuous_a2c_logstd"},
            "network": {
                "name": "actor_critic",
                "separate": False,
                "space": {
                    "continuous": {
                        "mu_activation": "None",
                        "sigma_activation": "None",
                        "mu_init": {"name": "default"},
                        "sigma_init": {"name": "const_initializer", "val": 0},
                        "fixed_sigma": True,
                    }
                },
                "mlp": {
                    "units": [512, 512, 256, 128],
                    "activation": "elu",
                    "d2rl": False,
                    "initializer": {"name": "default"},
                    "regularizer": {"name": "None"},
                },
            },
            "load_checkpoint": False,
            "load_path": "",
            "config": config,
        }
    }
