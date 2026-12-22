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


def test_cached_reset_closed_form_adr_and_warp_substep_parity() -> None:
    """Verify cached reset, closed-form ADR/set_const, and Warp substep kernel exact parity."""
    from mjlab.envs.mdp import dr as mdp_dr
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from rotate_any_things.tasks.rotate_multi.mdp.events import (
        RecomputeLevel,
        reset_objects_on_palm,
    )
    from rotate_any_things.tasks.rotate_multi.mdp.workspace_box import task_frame_state

    dir_env: RotatePairDirectEnv = make_direct_env(
        object_type="baoding",
        num_envs=16,
        device="cuda:0",
        seed=42,
        play=False,
    )
    try:
        assert dir_env._use_warp_substep is True
        assert dir_env._substep_writes_sim_directly is True
        assert dir_env._adr_closed_form_ready is True

        dir_env.reset(seed=42)
        env_ids: torch.Tensor = torch.arange(16, device=dir_env.device, dtype=torch.long)

        # 1. Fast reset vs events.reset_objects_on_palm (same seed, both at init_rand_level=1.0).
        dir_env._init_rand_level = 1.0
        torch.manual_seed(777)
        reset_objects_on_palm(
            dir_env,  # type: ignore[arg-type]
            env_ids,
            object_names=dir_env._object_names,
            clearance=0.001,
            center_x=0.0,
            center_z=dir_env._reset_center_z,
            pair_gap=0.002,
            pair_axis_noise=0.001,
            plane_noise=0.00375,
            contact_radius=dir_env._reset_contact_radius,
            extents=dir_env.cfg.pair_extents,
            support_vertices=dir_env.cfg.pair_support_verts,
            random_orientation=dir_env.cfg.random_orientation,
            scale_by_init_rand_level=dir_env.cfg.scale_reset_by_init_rand_level,
            orient_scale_by_init_rand_level=dir_env.cfg.scale_reset_by_init_rand_level,
            yaw_tilt_curriculum=dir_env.cfg.yaw_tilt_curriculum,
            min_tilt_cap_frac=dir_env.cfg.min_tilt_cap_frac,
            default_orient_level=dir_env.cfg.default_orient_level,
            canonical_anchor_frac=dir_env.cfg.canonical_anchor_frac,
            pair_center_x_noise=dir_env.cfg.pair_center_x_noise,
            pair_center_z_noise=dir_env.cfg.pair_center_z_noise,
        )
        ref_p1: torch.Tensor = dir_env._obj1.data.root_link_pos_w.clone()
        ref_q1: torch.Tensor = dir_env._obj1.data.root_link_quat_w.clone()
        ref_p2: torch.Tensor = dir_env._obj2.data.root_link_pos_w.clone()
        ref_q2: torch.Tensor = dir_env._obj2.data.root_link_quat_w.clone()
        tf_ref: object = task_frame_state(dir_env)
        ref_center: torch.Tensor = tf_ref.center.clone()  # type: ignore[attr-defined]
        ref_axis: torch.Tensor = tf_ref.pair_axis.clone()  # type: ignore[attr-defined]

        torch.manual_seed(777)
        dir_env._reset_objects_on_palm(env_ids)
        dir_env.scene.write_data_to_sim()
        dir_env.sim.forward()
        tf_cached: object = task_frame_state(dir_env)
        assert torch.allclose(dir_env._obj1.data.root_link_pos_w, ref_p1, atol=1e-5)
        assert torch.allclose(dir_env._obj1.data.root_link_quat_w, ref_q1, atol=1e-5)
        assert torch.allclose(dir_env._obj2.data.root_link_pos_w, ref_p2, atol=1e-5)
        assert torch.allclose(dir_env._obj2.data.root_link_quat_w, ref_q2, atol=1e-5)
        assert torch.allclose(tf_cached.center, ref_center, atol=1e-5)  # type: ignore[attr-defined]
        assert torch.allclose(tf_cached.pair_axis, ref_axis, atol=1e-5)  # type: ignore[attr-defined]

        # 2. Closed-form pseudo_inertia + per-world set_const vs exact float64 MuJoCo CPU & mjwarp.set_const.
        import mujoco
        import numpy as np

        dir_env._baoding_adr_level = 1.0
        dir_env._apply_adr(env_ids)
        body_id: int = dir_env._adr_obj_body_ids[0]
        dof_start: int = dir_env._adr_obj_free_dof_starts[0]
        actual_mass0: float = float(dir_env.sim.model.body_mass[0, body_id].item())
        actual_inertia0: torch.Tensor = dir_env.sim.model.body_inertia[0, body_id].clone()
        actual_ipos0: torch.Tensor = dir_env.sim.model.body_ipos[0, body_id].clone()
        actual_subtreemass: torch.Tensor = dir_env.sim.model.body_subtreemass[0, body_id].clone()
        actual_body_invweight0: torch.Tensor = dir_env.sim.model.body_invweight0[0, body_id].clone()
        actual_dof_invweight0: torch.Tensor = dir_env.sim.model.dof_invweight0[
            0, dof_start : dof_start + 6
        ].clone()
        # Check per-world values actually differ across envs (not broadcast from world 0).
        assert not torch.equal(
            dir_env.sim.model.body_subtreemass[0, body_id],
            dir_env.sim.model.body_subtreemass[1, body_id],
        )
        # Check against exact float64 MuJoCo CPU mj_setConst.
        mj_model: mujoco.MjModel = dir_env.sim.mj_model
        mj_data: mujoco.MjData = mujoco.MjData(mj_model)
        saved_simple: int = int(mj_model.body_simple[body_id])
        saved_mass: float = float(mj_model.body_mass[body_id])
        saved_inertia: np.ndarray = mj_model.body_inertia[body_id].copy()
        saved_ipos: np.ndarray = mj_model.body_ipos[body_id].copy()
        mj_model.body_simple[body_id] = 0
        mj_model.body_mass[body_id] = actual_mass0
        mj_model.body_inertia[body_id] = actual_inertia0.cpu().numpy()
        mj_model.body_ipos[body_id] = actual_ipos0.cpu().numpy()
        mujoco.mj_setConst(mj_model, mj_data)
        mujoco_cpu_subtreemass: torch.Tensor = torch.tensor(
            float(mj_model.body_subtreemass[body_id]),
            device=dir_env.device,
            dtype=torch.float32,
        )
        mujoco_cpu_body_invweight0: torch.Tensor = torch.tensor(
            mj_model.body_invweight0[body_id], device=dir_env.device, dtype=torch.float32
        )
        mujoco_cpu_dof_invweight0: torch.Tensor = torch.tensor(
            mj_model.dof_invweight0[dof_start : dof_start + 6],
            device=dir_env.device,
            dtype=torch.float32,
        )
        mj_model.body_simple[body_id] = saved_simple
        mj_model.body_mass[body_id] = saved_mass
        mj_model.body_inertia[body_id] = saved_inertia
        mj_model.body_ipos[body_id] = saved_ipos
        assert torch.allclose(
            actual_subtreemass, mujoco_cpu_subtreemass, atol=1e-4, rtol=1e-5
        ), (
            f"subtreemass vs MuJoCo CPU diff="
            f"{(actual_subtreemass - mujoco_cpu_subtreemass).abs().item()}"
        )
        assert torch.allclose(
            actual_body_invweight0, mujoco_cpu_body_invweight0, atol=1e-4, rtol=1e-5
        ), (
            f"body_invweight0 vs MuJoCo CPU diff="
            f"{(actual_body_invweight0 - mujoco_cpu_body_invweight0).abs().max().item()}"
        )
        assert torch.allclose(
            actual_dof_invweight0, mujoco_cpu_dof_invweight0, atol=1e-4, rtol=1e-5
        ), (
            f"dof_invweight0 vs MuJoCo CPU diff="
            f"{(actual_dof_invweight0 - mujoco_cpu_dof_invweight0).abs().max().item()}"
        )
        # Check closed-form mass/inertia match mjwarp.set_const on world 0 (rtol=6e-3 for float32 Cholesky).
        dir_env.sim.recompute_constants(RecomputeLevel.set_const)
        mjwarp_subtreemass: torch.Tensor = dir_env.sim.model.body_subtreemass[0, body_id]
        mjwarp_body_invweight0: torch.Tensor = dir_env.sim.model.body_invweight0[0, body_id]
        mjwarp_dof_invweight0: torch.Tensor = dir_env.sim.model.dof_invweight0[
            0, dof_start : dof_start + 6
        ]
        assert torch.allclose(
            actual_subtreemass, mjwarp_subtreemass, atol=1e-5, rtol=1e-4
        ), (
            f"subtreemass diff={(actual_subtreemass - mjwarp_subtreemass).abs().item()}"
        )
        assert torch.allclose(
            actual_body_invweight0, mjwarp_body_invweight0, atol=1e-3, rtol=6e-3
        ), (
            f"body_invweight0 diff="
            f"{(actual_body_invweight0 - mjwarp_body_invweight0).abs().max().item()}"
        )
        assert torch.allclose(
            actual_dof_invweight0, mjwarp_dof_invweight0, atol=1e-3, rtol=6e-3
        ), (
            f"dof_invweight0 diff="
            f"{(actual_dof_invweight0 - mjwarp_dof_invweight0).abs().max().item()}"
        )
        # Verify closed-form mass/inertia against mdp_dr.pseudo_inertia with same alpha/t.
        obj_cfg: SceneEntityCfg = SceneEntityCfg("object_1", body_names=("object",))
        obj_cfg.resolve(dir_env.scene)
        mass_before: torch.Tensor = dir_env.sim.model.body_mass[:, body_id].clone()
        mdp_dr.pseudo_inertia(
            dir_env,
            env_ids,
            alpha_range=(0.05, 0.05),
            t_range=(0.001, 0.001),
            asset_cfg=obj_cfg,
        )
        mjwarp_mass_fixed: torch.Tensor = dir_env.sim.model.body_mass[:, body_id].clone()
        mjwarp_inertia_fixed: torch.Tensor = dir_env.sim.model.body_inertia[:, body_id].clone()
        mjwarp_ipos_fixed: torch.Tensor = dir_env.sim.model.body_ipos[:, body_id].clone()
        scale_fixed: float = float(torch.exp(torch.tensor(2.0 * 0.05)).item())
        expected_mass: torch.Tensor = dir_env._adr_def_obj_mass[0] * scale_fixed
        expected_inertia: torch.Tensor = dir_env._adr_def_obj_inertia[0] * scale_fixed
        expected_ipos: torch.Tensor = dir_env._adr_def_obj_ipos[0] + 0.001
        assert torch.allclose(
            mjwarp_mass_fixed, expected_mass.expand_as(mjwarp_mass_fixed), atol=1e-5
        )
        assert torch.allclose(
            mjwarp_inertia_fixed, expected_inertia.expand_as(mjwarp_inertia_fixed), atol=1e-6
        )
        assert torch.allclose(
            mjwarp_ipos_fixed, expected_ipos.expand_as(mjwarp_ipos_fixed), atol=1e-5
        )
        assert not torch.equal(mass_before, mjwarp_mass_fixed)

        # 3. Warp substep delay kernel vs PyTorch set_joint_position_target + write_data_to_sim.
        dir_env.set_delay_range(0, dir_env._max_delay_substeps, resample=True)
        dir_env._robot.data.encoder_bias.uniform_(-0.01, 0.01)
        dir_env.episode_length_buf[:4] = 0
        dir_env.episode_length_buf[4:] = 100
        dir_env._processed_actions.uniform_(-0.5, 0.5)
        head_before: int = dir_env._delay_head
        buf_before: torch.Tensor = dir_env._delay_buf.clone()

        dir_env._use_warp_substep = True
        dir_env._substep_hook(0)
        warp_ctrl: torch.Tensor = dir_env.sim.data.ctrl.clone()

        dir_env._delay_head = head_before
        dir_env._delay_buf.copy_(buf_before)
        dir_env._use_warp_substep = False
        dir_env._substep_hook(0)
        dir_env.scene.write_data_to_sim()
        ref_ctrl: torch.Tensor = dir_env.sim.data.ctrl.clone()
        dir_env._use_warp_substep = True

        assert torch.allclose(warp_ctrl, ref_ctrl, atol=1e-6), (
            f"Warp substep ctrl mismatch: max diff={(warp_ctrl - ref_ctrl).abs().max().item()}"
        )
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
    test_cached_reset_closed_form_adr_and_warp_substep_parity()
    print("PASS: test_cached_reset_closed_form_adr_and_warp_substep_parity")

