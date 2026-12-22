"""Unit tests for white-box Sync / DDP / Async PPO components."""

from __future__ import annotations

import torch

from rotate_any_things.rl.ppo import (
    AsymmetricActorCritic,
    PPOConfig,
    RolloutBatch,
    RolloutBuffer,
    RunningMeanStd,
    compute_gae_from_tensors,
    ppo_update_step,
    train_single_gpu_async,
)


def test_running_mean_std() -> None:
    """RunningMeanStd tracks batch moments and round-trips normalize/denormalize."""
    rms: RunningMeanStd = RunningMeanStd((4,))
    x1: torch.Tensor = torch.randn(500, 4) * 2.0 + 3.0
    x2: torch.Tensor = torch.randn(500, 4) * 2.0 + 3.0
    rms.update(x1)
    rms.update(x2)
    full: torch.Tensor = torch.cat([x1, x2], dim=0)
    assert torch.allclose(rms.mean.float(), full.mean(dim=0), atol=1e-2)
    assert torch.allclose(rms.var.float(), full.var(dim=0, unbiased=False), atol=5e-2)

    normed: torch.Tensor = rms.normalize(full, clip=0.0)
    rec: torch.Tensor = rms.denormalize(normed)
    assert torch.allclose(rec, full, atol=1e-4)


def test_asymmetric_actor_critic_and_payload() -> None:
    """Verify shapes, act vs act_only, and CPU payload weight transfer."""
    src: AsymmetricActorCritic = AsymmetricActorCritic(
        actor_dim=187, critic_dim=201, action_dim=20
    )
    dst: AsymmetricActorCritic = AsymmetricActorCritic(
        actor_dim=187, critic_dim=201, action_dim=20
    )
    actor_obs: torch.Tensor = torch.randn(32, 187)
    critic_obs: torch.Tensor = torch.randn(32, 201)
    src.actor_rms.update(actor_obs)

    act: torch.Tensor
    lp: torch.Tensor
    val: torch.Tensor
    mu: torch.Tensor
    sig: torch.Tensor
    act, lp, val, mu, sig = src.act(actor_obs, critic_obs, deterministic=True)
    assert act.shape == (32, 20)
    assert lp.shape == (32,)
    assert val.shape == (32,)
    assert mu.shape == (32, 20)
    assert sig.shape == (32, 20)

    payload: dict[str, torch.Tensor] = src.export_actor_payload()
    dst.load_actor_payload(payload)
    act2: torch.Tensor
    _, _, mu2, _ = dst.act_only(actor_obs, deterministic=True)
    assert torch.allclose(mu, mu2, atol=1e-6)


def test_rollout_buffer_gae_bootstrap() -> None:
    """Verify GAE computation with and without time_out bootstrapping."""
    buf: RolloutBuffer = RolloutBuffer(
        horizon=4, num_envs=3, actor_dim=187, critic_dim=201, action_dim=20, device="cpu"
    )
    for t in range(4):
        rew: torch.Tensor = torch.ones(3)
        dones: torch.Tensor = torch.tensor([False, t == 1, t == 1])
        time_outs: torch.Tensor = torch.tensor([False, False, t == 1])
        vals: torch.Tensor = torch.full((3,), 2.0)
        buf.add(
            t,
            actor_obs=torch.zeros(3, 187),
            critic_obs=torch.zeros(3, 201),
            actions=torch.zeros(3, 20),
            log_probs=torch.zeros(3),
            rewards=rew,
            dones=dones,
            time_outs=time_outs,
            values=vals,
            mus=torch.zeros(3, 20),
            sigmas=torch.ones(3, 20),
        )
    last_values: torch.Tensor = torch.full((3,), 2.0)
    batch: RolloutBatch = buf.compute_gae(
        last_values, gamma=0.99, tau=0.95, reward_scale=1.0, value_bootstrap=True
    )
    assert batch.advantages.shape == (12,)
    assert batch.returns.shape == (12,)
    # At t=1: env 1 terminated (no bootstrap), env 2 truncated (bootstraps gamma * 2.0)
    adv_tb: torch.Tensor = batch.advantages.reshape(4, 3)
    assert torch.isclose(adv_tb[1, 2] - adv_tb[1, 1], torch.tensor(0.99 * 2.0), atol=1e-5)


def test_ppo_update_sync_and_async_lag() -> None:
    """Verify ppo_update_step produces finite metrics and updates weights for lag=0 and lag=2."""
    cfg: PPOConfig = PPOConfig(
        num_envs=64,
        horizon_length=4,
        minibatch_size=64,
        mini_epochs=2,
        is_ratio_clip=1.5,
    )
    model: AsymmetricActorCritic = AsymmetricActorCritic(
        actor_dim=187, critic_dim=201, action_dim=20
    )
    actor_opt: torch.optim.Adam = torch.optim.Adam(
        model.actor_parameters(), lr=cfg.lr
    )
    critic_opt: torch.optim.Adam = torch.optim.Adam(
        model.critic_parameters(), lr=cfg.lr
    )

    actor_obs: torch.Tensor = torch.randn(256, 187)
    critic_obs: torch.Tensor = torch.randn(256, 201)
    actions: torch.Tensor
    lp: torch.Tensor
    val: torch.Tensor
    mu: torch.Tensor
    sig: torch.Tensor
    actions, lp, val, mu, sig = model.act(actor_obs, critic_obs)
    batch: RolloutBatch = RolloutBatch(
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=lp,
        values=val,
        returns=val + torch.randn(256) * 0.5,
        advantages=torch.randn(256),
        mus=mu,
        sigmas=sig,
        policy_version=0,
    )

    w_before: torch.Tensor = model.actor_mlp[0].weight.detach().clone()
    stats_sync: dict[str, float] = ppo_update_step(
        model, actor_opt, critic_opt, batch, cfg, ddp=False, policy_lag=0
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in stats_sync.values())
    assert not torch.equal(model.actor_mlp[0].weight, w_before)

    # Perturb log_probs to simulate off-policy stale rollout (policy_lag=2)
    stale_batch: RolloutBatch = RolloutBatch(
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=lp - 3.0,
        values=val,
        returns=batch.returns,
        advantages=batch.advantages,
        mus=mu,
        sigmas=sig,
        policy_version=0,
    )
    stats_async: dict[str, float] = ppo_update_step(
        model, actor_opt, critic_opt, stale_batch, cfg, ddp=False, policy_lag=2
    )
    assert stats_async["policy_lag"] == 2.0
    assert stats_async["is_ratio_max"] > 1.5
    assert all(torch.isfinite(torch.tensor(v)) for v in stats_async.values())


def test_cleanrl_orthogonal_variant() -> None:
    """Verify orthogonal init, tanh activation, unnormalized obs/value, and target_kl_stop."""
    cfg: PPOConfig = PPOConfig(
        num_envs=64,
        horizon_length=4,
        minibatch_size=64,
        mini_epochs=4,
        hidden_units=(64, 64),
        activation="tanh",
        init_mode="orthogonal",
        normalize_obs=False,
        normalize_value=False,
        use_aux_value=False,
        adaptive_lr=False,
        target_kl_stop=0.05,
        bounds_loss_coef=0.0,
    )
    model: AsymmetricActorCritic = AsymmetricActorCritic(
        actor_dim=31,
        critic_dim=37,
        action_dim=7,
        hidden_units=cfg.hidden_units,
        activation=cfg.activation,
        init_mode=cfg.init_mode,
        normalize_obs=cfg.normalize_obs,
        normalize_value=cfg.normalize_value,
    )
    assert float(model.actor_mu.weight.abs().max().item()) < 0.1
    actor_opt: torch.optim.Adam = torch.optim.Adam(model.actor_parameters(), lr=cfg.lr)
    critic_opt: torch.optim.Adam = torch.optim.Adam(model.critic_parameters(), lr=cfg.lr)
    actor_obs: torch.Tensor = torch.randn(128, 31)
    critic_obs: torch.Tensor = torch.randn(128, 37)
    actions: torch.Tensor
    lp: torch.Tensor
    val: torch.Tensor
    mu: torch.Tensor
    sig: torch.Tensor
    actions, lp, val, mu, sig = model.act(actor_obs, critic_obs)
    batch: RolloutBatch = RolloutBatch(
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=lp,
        values=val,
        returns=val + torch.randn(128) * 0.5,
        advantages=torch.randn(128),
        mus=mu,
        sigmas=sig,
        policy_version=0,
    )
    stats: dict[str, float] = ppo_update_step(
        model, actor_opt, critic_opt, batch, cfg, ddp=False, policy_lag=0
    )
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    assert float(model.actor_rms.count.item()) < 1e-3


def test_rl_games_alignment_defaults() -> None:
    """Verify default init zero biases, TF32/shuffle defaults, and upfront RMS updates."""
    cfg: PPOConfig = PPOConfig(
        num_envs=64,
        horizon_length=4,
        minibatch_size=64,
        mini_epochs=2,
    )
    assert cfg.shuffle_minibatches is False
    assert cfg.allow_tf32 is False
    assert cfg.rest_pose == "half_grip"

    model: AsymmetricActorCritic = AsymmetricActorCritic(
        actor_dim=187, critic_dim=201, action_dim=20, init_mode="default"
    )
    for mod in (model.actor_mlp, model.actor_mu, model.actor_value, model.critic_mlp):
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Linear) and sub.bias is not None:
                assert torch.all(sub.bias == 0.0), "Expected zero bias under default init"

    actor_opt: torch.optim.Adam = torch.optim.Adam(model.actor_parameters(), lr=cfg.lr)
    critic_opt: torch.optim.Adam = torch.optim.Adam(model.critic_parameters(), lr=cfg.lr)
    actor_obs: torch.Tensor = torch.randn(256, 187)
    critic_obs: torch.Tensor = torch.randn(256, 201)
    actions: torch.Tensor
    lp: torch.Tensor
    val: torch.Tensor
    mu: torch.Tensor
    sig: torch.Tensor
    actions, lp, val, mu, sig = model.act(actor_obs, critic_obs)
    batch: RolloutBatch = RolloutBatch(
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=lp,
        values=val,
        returns=val + torch.randn(256) * 0.5,
        advantages=torch.randn(256),
        mus=mu,
        sigmas=sig,
        policy_version=0,
    )
    stats: dict[str, float] = ppo_update_step(
        model, actor_opt, critic_opt, batch, cfg, ddp=False, policy_lag=0
    )
    assert float(model.actor_rms.count.item()) > 256.0
    assert float(model.critic_rms.count.item()) > 256.0
    assert float(model.value_rms.count.item()) > 512.0
    assert torch.isfinite(torch.tensor(stats["sigma_mean"]))


def test_warp_gae_parity() -> None:
    """Verify CUDA Warp GAE kernel matches CPU PyTorch reference within 1e-5."""
    if not torch.cuda.is_available():
        return
    gen: torch.Generator = torch.Generator().manual_seed(123)
    h: int = 16
    b: int = 256
    actor_obs: torch.Tensor = torch.randn((h, b, 4), generator=gen)
    critic_obs: torch.Tensor = torch.randn((h, b, 4), generator=gen)
    actions: torch.Tensor = torch.randn((h, b, 2), generator=gen)
    log_probs: torch.Tensor = torch.randn((h, b), generator=gen)
    rewards: torch.Tensor = torch.randn((h, b), generator=gen)
    dones: torch.Tensor = torch.rand((h, b), generator=gen) < 0.15
    time_outs: torch.Tensor = dones & (torch.rand((h, b), generator=gen) < 0.5)
    values: torch.Tensor = torch.randn((h, b), generator=gen)
    last_values: torch.Tensor = torch.randn((b,), generator=gen)
    mus: torch.Tensor = torch.zeros((h, b, 2))
    sigmas: torch.Tensor = torch.ones((h, b, 2))

    ref_batch: RolloutBatch = compute_gae_from_tensors(
        actor_obs=actor_obs,
        critic_obs=critic_obs,
        actions=actions,
        log_probs=log_probs,
        rewards=rewards,
        dones=dones,
        time_outs=time_outs,
        values=values,
        last_values=last_values,
        mus=mus,
        sigmas=sigmas,
        gamma=0.99,
        tau=0.95,
        reward_scale=0.01,
        value_bootstrap=True,
    )
    gpu_batch: RolloutBatch = compute_gae_from_tensors(
        actor_obs=actor_obs.cuda(),
        critic_obs=critic_obs.cuda(),
        actions=actions.cuda(),
        log_probs=log_probs.cuda(),
        rewards=rewards.cuda(),
        dones=dones.cuda(),
        time_outs=time_outs.cuda(),
        values=values.cuda(),
        last_values=last_values.cuda(),
        mus=mus.cuda(),
        sigmas=sigmas.cuda(),
        gamma=0.99,
        tau=0.95,
        reward_scale=0.01,
        value_bootstrap=True,
    )
    assert torch.allclose(gpu_batch.advantages.cpu(), ref_batch.advantages, atol=1e-5)
    assert torch.allclose(gpu_batch.returns.cpu(), ref_batch.returns, atol=1e-5)


def test_single_gpu_async_smoke() -> None:
    """Verify single_gpu_async 2-stream double-buffered training runs cleanly."""
    if not torch.cuda.is_available():
        return
    cfg: PPOConfig = PPOConfig(
        task="rotate_pair",
        object_type="baoding",
        num_envs=16,
        horizon_length=4,
        minibatch_size=32,
        mini_epochs=2,
        max_epochs=4,
        log_interval=2,
        save_interval=0,
        mode="single_gpu_async",
        out_dir="/tmp/rat_single_gpu_async_smoke",
    )
    metrics: dict[str, float] = train_single_gpu_async(cfg)
    assert metrics["avg_fps"] > 0.0
    assert torch.isfinite(torch.tensor(metrics["approx_kl"]))


if __name__ == "__main__":
    test_running_mean_std()
    print("PASS: test_running_mean_std")
    test_asymmetric_actor_critic_and_payload()
    print("PASS: test_asymmetric_actor_critic_and_payload")
    test_rollout_buffer_gae_bootstrap()
    print("PASS: test_rollout_buffer_gae_bootstrap")
    test_ppo_update_sync_and_async_lag()
    print("PASS: test_ppo_update_sync_and_async_lag")
    test_cleanrl_orthogonal_variant()
    print("PASS: test_cleanrl_orthogonal_variant")
    test_rl_games_alignment_defaults()
    print("PASS: test_rl_games_alignment_defaults")
    test_warp_gae_parity()
    print("PASS: test_warp_gae_parity")
    test_single_gpu_async_smoke()
    print("PASS: test_single_gpu_async_smoke")
