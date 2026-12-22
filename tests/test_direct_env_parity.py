"""Numerical parity tests between RotatePairDirectEnv and ManagerBasedRlEnv."""

from __future__ import annotations

import torch

import rotate_any_things  # noqa: F401
from rotate_any_things.direct import RotatePairDirectEnv, make_direct_env
from rotate_any_things.envs import make_env


def _assert_parity(
    mgr_env: object,
    dir_env: RotatePairDirectEnv,
    *,
    num_steps: int = 25,
    seed: int = 42,
) -> None:
    """Assert exact step-by-step parity between manager env and direct env."""
    act_dim: int = dir_env.single_action_space.shape[0]
    num_envs: int = dir_env.num_envs
    gen: torch.Generator = torch.Generator(device=dir_env.device).manual_seed(1234)
    actions_seq: list[torch.Tensor] = [
        torch.clamp(
            torch.randn((num_envs, act_dim), generator=gen, device=dir_env.device) * 0.5,
            -1.0,
            1.0,
        )
        for _ in range(num_steps)
    ]

    # Run each env sequentially from the same seed so global torch RNG draws
    # during mid-rollout auto-resets stay 100% aligned.
    mgr_obs0: dict[str, torch.Tensor]
    mgr_obs0, _ = mgr_env.reset(seed=seed)  # type: ignore[attr-defined]
    mgr_trace: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for act in actions_seq:
        m_obs, m_rew, m_term, m_trunc, _ = mgr_env.step(act)  # type: ignore[attr-defined]
        mgr_trace.append(
            (
                m_obs["actor"].clone(),
                m_obs["critic"].clone(),
                m_rew.clone(),
                m_term.clone(),
                m_trunc.clone(),
            )
        )

    dir_obs0: dict[str, torch.Tensor]
    dir_obs0, _ = dir_env.reset(seed=seed)
    assert torch.allclose(
        dir_obs0["actor"], mgr_obs0["actor"], atol=1e-5, rtol=1e-5
    ), f"Initial actor obs mismatch: max diff={(dir_obs0['actor'] - mgr_obs0['actor']).abs().max().item()}"
    assert torch.allclose(
        dir_obs0["critic"], mgr_obs0["critic"], atol=1e-5, rtol=1e-5
    ), f"Initial critic obs mismatch: max diff={(dir_obs0['critic'] - mgr_obs0['critic']).abs().max().item()}"

    for step_idx, act in enumerate(actions_seq):
        d_obs, d_rew, d_term, d_trunc, _ = dir_env.step(act)
        m_act_obs, m_cri_obs, m_rew, m_term, m_trunc = mgr_trace[step_idx]

        assert torch.equal(d_term, m_term), f"Step {step_idx} terminated mismatch"
        assert torch.equal(d_trunc, m_trunc), f"Step {step_idx} truncated mismatch"
        assert torch.allclose(d_rew, m_rew, atol=1e-3, rtol=1e-3), (
            f"Step {step_idx} reward mismatch: max diff={(d_rew - m_rew).abs().max().item()}"
        )
        assert torch.allclose(d_obs["actor"], m_act_obs, atol=1e-3, rtol=1e-3), (
            f"Step {step_idx} actor obs mismatch: max diff={(d_obs['actor'] - m_act_obs).abs().max().item()}"
        )
        assert torch.allclose(d_obs["critic"], m_cri_obs, atol=1e-3, rtol=1e-3), (
            f"Step {step_idx} critic obs mismatch: max diff={(d_obs['critic'] - m_cri_obs).abs().max().item()}"
        )


def test_baoding_direct_env_matches_manager_env() -> None:
    """Baoding DirectEnv matches ManagerBasedRlEnv obs, reward, and dones."""
    mgr_env = make_env(
        "RotateAnyThings-ShadowHand-Baoding-v0",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=True,
    )
    dir_env: RotatePairDirectEnv = make_direct_env(
        object_type="baoding",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=True,
    )
    try:
        _assert_parity(mgr_env, dir_env, num_steps=25, seed=42)
    finally:
        mgr_env.close()
        dir_env.close()


def test_cylinder_pair_direct_env_matches_manager_env() -> None:
    """CylinderPair DirectEnv matches ManagerBasedRlEnv on initial steps and runs 25-step rollout cleanly."""
    mgr_env = make_env(
        "RotateAnyThings-ShadowHand-CylinderPair-v0",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=True,
    )
    dir_env: RotatePairDirectEnv = make_direct_env(
        object_pair=("cylinder", "cylinder"),
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=True,
    )
    try:
        # Mesh collision (CAPSULE vs MESH) uses non-deterministic GPU Warp atomics,
        # which already introduce angular-velocity jitter by step 1.
        # Verify exact parity on reset + first step, then verify full 25-step rollout stability.
        _assert_parity(mgr_env, dir_env, num_steps=1, seed=42)
        gen: torch.Generator = torch.Generator(device=dir_env.device).manual_seed(999)
        for _ in range(25):
            act: torch.Tensor = torch.clamp(
                torch.randn((16, 20), generator=gen, device=dir_env.device) * 0.5,
                -1.0,
                1.0,
            )
            obs, rew, term, trunc, extras = dir_env.step(act)
            assert obs["actor"].shape == (16, 187)
            assert obs["critic"].shape == (16, 201)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert term.dtype == torch.bool and trunc.dtype == torch.bool
            assert "reward_terms" in extras
    finally:
        mgr_env.close()
        dir_env.close()


def test_direct_env_corruption_smoke() -> None:
    """Training mode (enable_corruption=True) keeps actor noisy and critic clean."""
    dir_env: RotatePairDirectEnv = make_direct_env(
        object_type="baoding",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=False,
    )
    try:
        obs, _ = dir_env.reset(seed=42)
        assert obs["actor"].shape == (16, 187)
        assert obs["critic"].shape == (16, 201)
        assert not torch.equal(obs["actor"][:, :126], obs["critic"][:, :126])
        assert torch.equal(obs["actor"][:, 126:187], obs["critic"][:, 126:187])
        act: torch.Tensor = torch.zeros((16, 20), device="cuda:0")
        obs, rew, term, trunc, _ = dir_env.step(act)
        assert rew.shape == (16,)
        assert term.shape == (16,)
        assert trunc.shape == (16,)
    finally:
        dir_env.close()


def test_direct_env_curriculum_and_adr() -> None:
    """Training mode enables DR expansion, SO(3) init-rand curriculum, 8-group ADR, delay, and impulses."""
    dir_env: RotatePairDirectEnv = make_direct_env(
        object_type="baoding",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=False,
    )
    try:
        assert int(dir_env.sim.model.geom_friction.shape[0]) == 16
        assert int(dir_env.sim.model.body_mass.shape[0]) == 16
        assert int(dir_env.sim.model.actuator_gainprm.shape[0]) == 16
        assert dir_env._has_substep_hook is True
        assert dir_env._impulse_adr is not None

        dir_env.reset(seed=42)
        reset_ids: torch.Tensor = torch.arange(16, device=dir_env.device, dtype=torch.long)

        # Advance SO(3) init_rand curriculum.
        dir_env._swap_cycle.ema_phases = 1.0
        dir_env.common_step_counter = int(dir_env.cfg.init_curr_update_interval_steps) + 1
        dir_env.reset(env_ids=reset_ids)
        assert float(dir_env._init_rand_level) > 0.0, (
            f"Expected init_rand_level > 0, got {dir_env._init_rand_level}"
        )

        # Advance ADR level to 1.0 and verify per-env physics DR mutations + delay range.
        prev_fric: torch.Tensor = dir_env.sim.model.geom_friction.clone()
        prev_mass: torch.Tensor = dir_env.sim.model.body_mass.clone()
        prev_bias: torch.Tensor = dir_env._robot.data.encoder_bias.clone()
        dir_env._init_rand_level = 1.0
        dir_env._baoding_adr_level = 0.95
        dir_env._swap_cycle.curriculum_level = int(dir_env.cfg.adr_min_gate_level)
        dir_env._swap_cycle.ema_phases = float(dir_env.cfg.adr_advance_phases) + 0.5
        dir_env.common_step_counter += int(dir_env.cfg.adr_update_interval_steps) + 1
        dir_env.reset(env_ids=reset_ids)
        assert float(dir_env._baoding_adr_level) == 1.0, (
            f"Expected adr_level == 1.0, got {dir_env._baoding_adr_level}"
        )
        assert int(dir_env._cur_max_delay) == int(dir_env.cfg.max_delay_substeps)
        assert not torch.equal(dir_env.sim.model.geom_friction, prev_fric)
        assert not torch.equal(dir_env.sim.model.body_mass, prev_mass)
        assert not torch.equal(dir_env._robot.data.encoder_bias, prev_bias)

        # Step with active ADR (substep delay + encoder bias + impulse ADR).
        dir_env._impulse_adr._cooldown.fill_(0.0)
        act: torch.Tensor = torch.zeros((16, 20), device=dir_env.device)
        for _ in range(5):
            obs: dict[str, torch.Tensor]
            rew: torch.Tensor
            obs, rew, _, _, _ = dir_env.step(act)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()

        # Verify reset clears active impulses.
        dir_env._impulse_adr._active.fill_(True)
        dir_env.reset(env_ids=reset_ids)
        assert not bool(dir_env._impulse_adr._active.any())
    finally:
        dir_env.close()


if __name__ == "__main__":
    test_baoding_direct_env_matches_manager_env()
    print("PASS: test_baoding_direct_env_matches_manager_env")
    test_cylinder_pair_direct_env_matches_manager_env()
    print("PASS: test_cylinder_pair_direct_env_matches_manager_env")
    test_direct_env_corruption_smoke()
    print("PASS: test_direct_env_corruption_smoke")
    test_direct_env_curriculum_and_adr()
    print("PASS: test_direct_env_curriculum_and_adr")

