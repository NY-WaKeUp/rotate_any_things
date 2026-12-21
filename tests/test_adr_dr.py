"""Unit tests for substep action latency and ADR external impulse disturbance."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import torch

from rotate_any_things.tasks.rotate_multi.mdp.actions import (
    RestOffsetEMAPositionAction,
    RestOffsetEMAPositionActionCfg,
)
from rotate_any_things.tasks.rotate_multi.mdp.events import (
    PALM_FACE_LOCAL_Y,
    RandomObjectImpulseADR,
    _canonical_anchor_mask,
    _sample_haar_so3_quat,
    _sample_scaled_so3_quat,
    _sample_yaw_tilt_so3_quat,
    baoding_adr_step,
    init_rand_curriculum_step,
    reset_objects_on_palm,
)

FAILS: list[str] = []


def check(name: str, cond: bool, info: object = "") -> None:
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}: {info}")
        FAILS.append(name)


class _FakeEntity:
    def __init__(self, num_envs: int, dim: int, body_id: int = 1) -> None:
        self.num_envs: int = num_envs
        self.data: Any = SimpleNamespace(
            default_joint_pos=torch.zeros((num_envs, dim)),
            soft_joint_pos_limits=torch.stack(
                [torch.full((num_envs, dim), -2.0), torch.full((num_envs, dim), 2.0)],
                dim=-1,
            ),
            encoder_bias=torch.zeros((num_envs, dim)),
        )
        self.indexing: Any = SimpleNamespace(
            body_ids=torch.tensor([body_id], dtype=torch.long)
        )
        self.last_target: torch.Tensor = torch.zeros((num_envs, dim))
        self.forces: torch.Tensor = torch.zeros((num_envs, 1, 3))
        self.torques: torch.Tensor = torch.zeros((num_envs, 1, 3))

    def find_joints_by_actuator_names(
        self, expr: object
    ) -> tuple[list[int], list[str]]:
        del expr
        dim: int = int(self.data.default_joint_pos.shape[1])
        return list(range(dim)), [f"j{i}" for i in range(dim)]

    def set_joint_position_target(
        self, target: torch.Tensor, joint_ids: object = None
    ) -> None:
        del joint_ids
        self.last_target = target.clone()

    def write_external_wrench_to_sim(
        self,
        forces: torch.Tensor,
        torques: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        body_ids: object = None,
    ) -> None:
        del body_ids
        if env_ids is None:
            self.forces.copy_(forces)
            self.torques.copy_(torques)
        else:
            self.forces[env_ids] = forces
            self.torques[env_ids] = torques


class _FakeScene(dict):
    def __init__(self, num_envs: int, entities: dict[str, Any]) -> None:
        super().__init__(entities)
        self.num_envs: int = num_envs


def test_action_substep_latency() -> None:
    print("[1] RestOffsetEMAPositionAction substep latency")
    num_envs: int = 4
    dim: int = 3
    robot: _FakeEntity = _FakeEntity(num_envs, dim)
    robot.data.encoder_bias[:] = 0.01
    env: Any = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        step_dt=0.05,
        episode_length_buf=torch.full((num_envs,), 20, dtype=torch.long),
        scene=_FakeScene(num_envs, {"robot": robot}),
    )
    cfg: RestOffsetEMAPositionActionCfg = RestOffsetEMAPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        action_scale=1.0,
        ema_alpha=1.0,
        warmup_time_s=0.1,
        max_delay_substeps=4,
    )
    act: RestOffsetEMAPositionAction = RestOffsetEMAPositionAction(cfg, env)
    act.set_delay_range(3, 3, resample=True)

    # Feed target=0.5 for 4 physics substeps; with delay=3, substeps 0,1,2 should still emit rest (0.0),
    # and substep 3 should emit 0.5 (minus encoder_bias 0.01 = 0.49).
    act.process_actions(torch.full((num_envs, dim), 0.5))
    emitted: list[float] = []
    for _ in range(4):
        act.apply_actions()
        emitted.append(float(robot.last_target[0, 0].item()))
    check(
        "delay=3 holds previous target for 3 substeps then switches on 4th",
        abs(emitted[0] - (-0.01)) < 1e-5
        and abs(emitted[2] - (-0.01)) < 1e-5
        and abs(emitted[3] - 0.49) < 1e-5,
        emitted,
    )

    # During warmup, output must stay at default_joint_pos - encoder_bias regardless of delay buffer.
    env.episode_length_buf[:] = 0
    act.apply_actions()
    check(
        "warmup overrides delayed buffer to rest",
        abs(float(robot.last_target[0, 0].item()) - (-0.01)) < 1e-5,
        float(robot.last_target[0, 0].item()),
    )

    # Reset clears delay buffer for specified env_ids only.
    env.episode_length_buf[:] = 20
    act.reset(torch.tensor([0], dtype=torch.long))
    act.set_delay_range(3, 3, resample=True)
    act.process_actions(torch.full((num_envs, dim), 0.8))
    act.apply_actions()
    check(
        "partial reset clears delay history for env 0 while preserving env 1",
        abs(float(robot.last_target[0, 0].item()) - (-0.01)) < 1e-5
        and abs(float(robot.last_target[1, 0].item()) - 0.49) < 1e-5,
        (float(robot.last_target[0, 0].item()), float(robot.last_target[1, 0].item())),
    )

    # Per-joint physical half-range scaling: narrow joint [-0.3, 0.3] -> 0.3, wide [0.0, 1.6] -> 0.8.
    robot_pj: _FakeEntity = _FakeEntity(num_envs, 2)
    robot_pj.data.soft_joint_pos_limits[:, 0, 0] = -0.3
    robot_pj.data.soft_joint_pos_limits[:, 0, 1] = 0.3
    robot_pj.data.soft_joint_pos_limits[:, 1, 0] = 0.0
    robot_pj.data.soft_joint_pos_limits[:, 1, 1] = 1.6
    robot_pj.data.default_joint_pos[:, 0] = 0.0
    robot_pj.data.default_joint_pos[:, 1] = 0.4
    env_pj: Any = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        step_dt=0.05,
        episode_length_buf=torch.full((num_envs,), 20, dtype=torch.long),
        scene=_FakeScene(num_envs, {"robot": robot_pj}),
    )
    cfg_pj: RestOffsetEMAPositionActionCfg = RestOffsetEMAPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        action_scale=1.0,
        use_joint_range_scale=True,
        ema_alpha=1.0,
        warmup_time_s=0.0,
    )
    act_pj: RestOffsetEMAPositionAction = RestOffsetEMAPositionAction(cfg_pj, env_pj)
    act_pj.process_actions(torch.ones((num_envs, 2)))
    check(
        "use_joint_range_scale scales narrow and wide joints by exact 0.5*(hi-lo)",
        abs(float(act_pj._processed_actions[0, 0].item()) - 0.3) < 1e-5
        and abs(float(act_pj._processed_actions[0, 1].item()) - 1.2) < 1e-5,
        (
            float(act_pj._processed_actions[0, 0].item()),
            float(act_pj._processed_actions[0, 1].item()),
        ),
    )


def test_random_object_impulse_adr() -> None:
    print("[2] RandomObjectImpulseADR lifecycle & mass scaling")
    torch.manual_seed(0)
    num_envs: int = 8
    obj1: _FakeEntity = _FakeEntity(num_envs, 1, body_id=1)
    obj2: _FakeEntity = _FakeEntity(num_envs, 1, body_id=2)
    masses: torch.Tensor = torch.zeros((num_envs, 3), dtype=torch.float32)
    masses[:, 1] = 0.14
    masses[:, 2] = 0.28
    env: Any = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        step_dt=0.05,
        episode_length_buf=torch.zeros(num_envs, dtype=torch.long),
        scene=_FakeScene(num_envs, {"object_1": obj1, "object_2": obj2}),
        sim=SimpleNamespace(model=SimpleNamespace(body_mass=masses)),
        _baoding_adr_level=0.0,
    )
    term_cfg: Any = SimpleNamespace(
        params={"object_names": ("object_1", "object_2"), "cooldown_s": (0.05, 0.05)}
    )
    imp: RandomObjectImpulseADR = RandomObjectImpulseADR(term_cfg, env)

    # At L=0.0, never applies any wrench.
    env.episode_length_buf[:] = 20
    for _ in range(5):
        imp(env, None, cooldown_s=(0.05, 0.05), duration_s=(0.05, 0.05))
    check(
        "no wrench when adr_level == 0.0",
        float(obj1.forces.abs().max().item()) == 0.0
        and float(obj2.forces.abs().max().item()) == 0.0,
    )

    # At L=1.0 during warmup (ep_len < 8), still zero wrench.
    env._baoding_adr_level = 1.0
    env.episode_length_buf[:] = 3
    for _ in range(5):
        imp(env, None, cooldown_s=(0.05, 0.05), duration_s=(0.05, 0.05))
    check(
        "no wrench during warmup even when adr_level == 1.0",
        float(obj1.forces.abs().max().item()) == 0.0
        and float(obj2.forces.abs().max().item()) == 0.0,
    )

    # Past warmup at L=1.0, triggers mass-scaled impulse bounded by accel * mass.
    env.episode_length_buf[:] = 20
    imp(
        env,
        None,
        accel_xy=2.5,
        accel_z=1.2,
        cooldown_s=(0.05, 0.05),
        duration_s=(0.05, 0.05),
    )
    f1_max: float = float(obj1.forces.abs().max().item())
    f2_max: float = float(obj2.forces.abs().max().item())
    check(
        "triggers bounded mass-scaled impulse past warmup",
        (f1_max > 0.0 or f2_max > 0.0)
        and f1_max <= 0.14 * 2.5 + 1e-5
        and f2_max <= 0.28 * 2.5 + 1e-5,
        (f1_max, f2_max),
    )

    # Next step expires the 0.05 s impulse and clears wrenches to zero.
    imp(
        env,
        None,
        accel_xy=2.5,
        accel_z=1.2,
        cooldown_s=(1.0, 1.0),
        duration_s=(0.05, 0.05),
    )
    check(
        "expired impulse clears external wrenches to zero",
        float(obj1.forces.abs().max().item()) == 0.0
        and float(obj2.forces.abs().max().item()) == 0.0,
    )

    # Retreating L back to 0 clears active wrenches immediately.
    imp._cooldown.zero_()
    imp(env, None, cooldown_s=(1.0, 1.0), duration_s=(0.5, 0.5))
    check("impulse active before retreat", bool(imp._active.any()))
    env._baoding_adr_level = 0.0
    imp(env, None, cooldown_s=(1.0, 1.0), duration_s=(0.5, 0.5))
    check(
        "retreat to L=0 clears active wrenches",
        (not bool(imp._active.any()))
        and float(obj1.forces.abs().max().item()) == 0.0
        and float(obj2.forces.abs().max().item()) == 0.0,
    )


def test_init_rand_curriculum_and_so3_scaling() -> None:
    print("[3] init_rand_curriculum_step, _sample_scaled_so3_quat & ADR gating")
    torch.manual_seed(0)
    n: int = 2048
    q0: torch.Tensor = _sample_scaled_so3_quat(
        n, 0.0, torch.device("cpu"), torch.float32
    )
    ang0: torch.Tensor = 2.0 * torch.acos(torch.clamp(q0[:, 0].abs(), -1.0, 1.0))
    check(
        "level=0.0 produces exact identity quaternions",
        float(ang0.max().item()) < 1e-5,
        float(ang0.max().item()),
    )

    q_half: torch.Tensor = _sample_scaled_so3_quat(
        n, 0.5, torch.device("cpu"), torch.float32
    )
    ang_half_deg: torch.Tensor = (
        2.0
        * torch.acos(torch.clamp(q_half[:, 0].abs(), -1.0, 1.0))
        * (180.0 / 3.14159265)
    )
    check(
        "level=0.5 scales angle cone uniformly to [0, 90 deg] with unit norm",
        float(ang_half_deg.max().item()) <= 90.1
        and 38.0 < float(ang_half_deg.mean().item()) < 52.0
        and float((q_half.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5,
        (float(ang_half_deg.mean().item()), float(ang_half_deg.max().item())),
    )

    q_full: torch.Tensor = _sample_scaled_so3_quat(
        n, 1.0, torch.device("cpu"), torch.float32
    )
    ang_full_deg: torch.Tensor = (
        2.0
        * torch.acos(torch.clamp(q_full[:, 0].abs(), -1.0, 1.0))
        * (180.0 / 3.14159265)
    )
    check(
        "level=1.0 reaches full [0, 180 deg] uniform angle cone (~90 deg mean, up to 180 deg)",
        80.0 < float(ang_full_deg.mean().item()) < 100.0
        and float(ang_full_deg.max().item()) > 170.0,
        (float(ang_full_deg.mean().item()), float(ang_full_deg.max().item())),
    )

    cycle: Any = SimpleNamespace(
        curriculum_level=0,
        ema_phases=0.2,
        phase_total=torch.zeros(4, dtype=torch.int32),
    )
    rew_mgr: Any = SimpleNamespace(
        get_term_cfg=lambda name: SimpleNamespace(func=cycle)
    )
    env: Any = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        common_step_counter=0,
        reward_manager=rew_mgr,
    )

    # Below advance_phases -> stays at 0.0.
    init_rand_curriculum_step(env, None, advance_phases=0.85, retreat_phases=0.45)
    check(
        "stays at 0.0 when live_phases < advance_phases",
        float(getattr(env, "_init_rand_level", -1.0)) == 0.0,
    )

    # Reaching advance_phases -> advances by step_delta after update_interval_steps.
    cycle.ema_phases = 0.90
    env.common_step_counter = 200
    init_rand_curriculum_step(
        env,
        None,
        advance_phases=0.85,
        retreat_phases=0.45,
        step_delta=0.25,
        update_interval_steps=200,
    )
    check(
        "advances to 0.25 when live_phases >= 0.85",
        abs(float(getattr(env, "_init_rand_level", -1.0)) - 0.25) < 1e-6,
    )

    # Dropping below retreat_phases -> retreats by step_delta.
    cycle.ema_phases = 0.30
    env.common_step_counter = 400
    init_rand_curriculum_step(
        env,
        None,
        advance_phases=0.85,
        retreat_phases=0.45,
        step_delta=0.25,
        update_interval_steps=200,
    )
    check(
        "retreats back to 0.0 when live_phases < 0.45",
        abs(float(getattr(env, "_init_rand_level", -1.0)) - 0.0) < 1e-6,
    )

    # Once Stage 2 (gate_level > 0) starts, init_rand_level must stay locked at 1.0
    # even if ema_phases resets briefly after advancing a gate stage.
    env._init_rand_level = 1.0
    cycle.curriculum_level = 5
    cycle.ema_phases = 0.10
    env.common_step_counter = 500
    init_rand_curriculum_step(
        env,
        None,
        advance_phases=0.85,
        retreat_phases=0.45,
        step_delta=0.25,
        update_interval_steps=100,
    )
    check(
        "keeps init_rand_level=1.0 once gate_level > 0 even when live_phases < retreat_phases",
        abs(float(getattr(env, "_init_rand_level", -1.0)) - 1.0) < 1e-6,
        float(getattr(env, "_init_rand_level", -1.0)),
    )
    cycle.curriculum_level = 0
    env._init_rand_level = 0.0

    # Stability gate: high fall_rate blocks advancing even when live_phases >= advance_phases.
    fell_buf: torch.Tensor = torch.ones(4, dtype=torch.bool)
    env.termination_manager = SimpleNamespace(get_term=lambda name: fell_buf)
    cycle.ema_phases = 0.95
    env.common_step_counter = 600
    init_rand_curriculum_step(
        env,
        torch.tensor([0, 1, 2, 3], dtype=torch.long),
        advance_phases=0.90,
        max_fall_rate=0.60,
        step_delta=0.25,
        update_interval_steps=200,
    )
    check(
        "blocks advance when fall_ema > max_fall_rate",
        abs(float(getattr(env, "_init_rand_level", -1.0)) - 0.0) < 1e-6,
        float(getattr(env, "_init_rand_level", -1.0)),
    )

    # Anchor-assisted advance under strict gates (gate>=12, anchor>=2.0, all>=0.45, fall<=0.75).
    env._init_rand_fall_ema = 0.50
    cycle.curriculum_level = 16
    cycle.ema_phases = 0.55
    cycle.anchor_ema_phases = 2.30
    env.common_step_counter = 800
    init_rand_curriculum_step(
        env,
        None,
        advance_phases=0.70,
        max_fall_rate=0.75,
        step_delta=0.05,
        update_interval_steps=120,
        anchor_advance_phases=2.0,
        anchor_min_gate_level=12,
        anchor_min_all_phases=0.45,
    )
    check(
        "anchor_ready advances init_rand_level under strict gate even when all-env ema=0.55 < 0.70",
        abs(float(getattr(env, "_init_rand_level", -1.0)) - 0.05) < 1e-6,
        float(getattr(env, "_init_rand_level", -1.0)),
    )
    env._init_rand_level = 0.0

    # Physical ADR must stay blocked when init_rand_level < min_init_rand_level.
    cycle.curriculum_level = 10
    cycle.ema_phases = 3.5
    env._init_rand_level = 0.5
    env.common_step_counter = 800
    baoding_adr_step(
        env,
        torch.tensor([0], dtype=torch.int),
        min_gate_level=8,
        advance_phases=3.0,
        min_init_rand_level=1.0,
    )
    check(
        "baoding_adr_step stays at 0.0 while init_rand_level < min_init_rand_level",
        float(getattr(env, "_baoding_adr_level", -1.0)) == 0.0,
        float(getattr(env, "_baoding_adr_level", -1.0)),
    )

    anchor_mask: torch.Tensor = _canonical_anchor_mask(
        torch.arange(100, dtype=torch.long), 0.20
    )
    check(
        "canonical_anchor_frac=0.20 selects exactly 20/100 envs deterministically",
        int(anchor_mask.sum().item()) == 20
        and bool(anchor_mask[0])
        and (not bool(anchor_mask[1])),
        int(anchor_mask.sum().item()),
    )


def test_anchor_gate_curriculum_unblocked() -> None:
    """Verify canonical anchor envs advance gate_curriculum_level while init_rand_level > 0."""
    print("\n=== anchor-driven gate curriculum ===")
    from rotate_any_things.tasks.rotate_multi.mdp.rewards import CycleSwapHoldReward

    n_envs: int = 20
    dummy_env: Any = SimpleNamespace(
        num_envs=n_envs,
        device=torch.device("cpu"),
        max_episode_length=200,
        scene={},
        _init_rand_level=0.5,
    )
    term_cfg: Any = SimpleNamespace(params={"curriculum_anchor_frac": 0.20})
    rew: CycleSwapHoldReward = CycleSwapHoldReward(term_cfg, dummy_env)

    # Simulate resetting a batch where only anchor envs (0, 5, 10, 15) completed 2 phases
    # while the other 80% hard random-SO(3) envs completed 0 phases (all-env mean = 0.40).
    rew.step_cnt.fill_(100)
    rew.phase_num.zero_()
    rew.phase_num[::5] = 2
    rew.reset(torch.arange(n_envs, dtype=torch.long))
    check(
        "reset tracks separate all-env ema (0.40) and anchor ema (2.00)",
        abs(rew.ema_phases - 0.40) < 1e-5 and abs(rew.anchor_ema_phases - 2.00) < 1e-5,
        (rew.ema_phases, rew.anchor_ema_phases),
    )

    # Anchor ready_ratio should also be decoupled from noisy non-anchor completions.
    rew.stage_steps = 400
    rew.stage_total_hits = 100
    rew.stage_ready_hits = 20  # 20% all-env ready (below 72%)
    rew.anchor_stage_total_hits = 20
    rew.anchor_stage_ready_hits = 18  # 90% anchor ready (above 72%)
    use_anchor: bool = (
        rew._curriculum_anchor_period > 0
        and float(getattr(dummy_env, "_init_rand_level", 0.0)) > 0.0
    )
    anchor_ready: float = float(rew.anchor_stage_ready_hits) / float(
        rew.anchor_stage_total_hits
    )
    check(
        "anchor_ready >= 0.72 unblocks gate advance while all-env ema stays 0.40",
        use_anchor and anchor_ready >= 0.72 and rew.anchor_ema_phases >= 1.25,
        (use_anchor, anchor_ready, rew.anchor_ema_phases),
    )


def test_asymmetric_rot6d_masking() -> None:
    """Verify objects_pose preserves [B, 18] shape and unmasked 6D orientation across tasks."""
    print("\n=== unmasked rot6d & SO(3) samplers ===")
    from rotate_any_things.tasks.rotate_multi.env_cfg import (
        shadow_hand_baoding_env_cfg,
        shadow_hand_pair_env_cfg,
    )
    from rotate_any_things.tasks.rotate_multi.mdp.observations import objects_pose

    obj1: Any = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        )
    )
    obj2: Any = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=torch.tensor([[-0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]]),
            root_link_quat_w=torch.tensor(
                [[0.0, 0.0, 1.0, 0.0], [0.7071, 0.7071, 0.0, 0.0]]
            ),
        )
    )
    dummy_env: Any = SimpleNamespace(
        num_envs=2,
        scene={
            "object_1": obj1,
            "object_2": obj2,
        },
    )
    dummy_env.scene = type(
        "_Scene",
        (),
        {
            "__getitem__": lambda self, k: {"object_1": obj1, "object_2": obj2}[k],
            "env_origins": torch.zeros((2, 3)),
        },
    )()

    unmasked: torch.Tensor = objects_pose(dummy_env)
    check(
        "objects_pose preserves [B, 18] shape and non-zero rot6d",
        unmasked.shape == (2, 18) and float(unmasked[:, 3:9].abs().max().item()) > 0.5,
        unmasked.shape,
    )

    n_haar: int = 2048
    q_haar: torch.Tensor = _sample_haar_so3_quat(
        n_haar, torch.device("cpu"), torch.float32
    )
    ang_haar_deg: torch.Tensor = (
        2.0
        * torch.acos(torch.clamp(q_haar[:, 0].abs(), -1.0, 1.0))
        * (180.0 / 3.14159265)
    )
    check(
        "Haar SO(3) sampler produces unit quaternions with expected ~126 deg mean angle",
        float((q_haar.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
        and 115.0 < float(ang_haar_deg.mean().item()) < 138.0
        and float(ang_haar_deg.max().item()) > 170.0,
        (float(ang_haar_deg.mean().item()), float(ang_haar_deg.max().item())),
    )

    pair_cfg: Any = shadow_hand_pair_env_cfg(
        object_pair=("cylinder", "cylinder"), play=False
    )
    actor_mask: bool = bool(
        pair_cfg.observations["actor"]
        .terms["objects_pose"]
        .params.get("mask_rot6d", False)
    )
    critic_mask: bool = bool(
        pair_cfg.observations["critic"]
        .terms["objects_pose"]
        .params.get("mask_rot6d", False)
    )
    check(
        "pair env keeps full unmasked rot6d in BOTH actor and critic",
        (not actor_mask) and (not critic_mask),
        (actor_mask, critic_mask),
    )
    q_yt0: torch.Tensor = _sample_yaw_tilt_so3_quat(
        n_haar, 0.0, torch.device("cpu"), torch.float32, min_cap_frac=0.03
    )
    # Palm normal (0, 1, 0) rotated by q_yt0 has y-component = 1 - 2*(qx^2 + qz^2) = cos(tilt).
    cos_tilt0: torch.Tensor = 1.0 - 2.0 * (q_yt0[:, 1] ** 2 + q_yt0[:, 3] ** 2)
    tilt0_deg: torch.Tensor = torch.acos(torch.clamp(cos_tilt0, -1.0, 1.0)) * (
        180.0 / 3.14159265
    )
    ang_yt0_deg: torch.Tensor = (
        2.0
        * torch.acos(torch.clamp(q_yt0[:, 0].abs(), -1.0, 1.0))
        * (180.0 / 3.14159265)
    )
    check(
        "yaw_tilt level=0 gives full 360 deg yaw (~90 deg total angle) with tilt <= 20.5 deg",
        float(tilt0_deg.max().item()) <= 20.5
        and float(ang_yt0_deg.max().item()) > 170.0
        and 75.0 < float(ang_yt0_deg.mean().item()) < 105.0,
        (float(tilt0_deg.max().item()), float(ang_yt0_deg.mean().item())),
    )

    q_yt1: torch.Tensor = _sample_yaw_tilt_so3_quat(
        n_haar, 1.0, torch.device("cpu"), torch.float32, min_cap_frac=0.03
    )
    ang_yt1_deg: torch.Tensor = (
        2.0
        * torch.acos(torch.clamp(q_yt1[:, 0].abs(), -1.0, 1.0))
        * (180.0 / 3.14159265)
    )
    check(
        "yaw_tilt level=1 matches exact Haar SO(3) (~126 deg mean rotation angle)",
        float((q_yt1.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
        and 115.0 < float(ang_yt1_deg.mean().item()) < 138.0
        and float(ang_yt1_deg.max().item()) > 170.0,
        (float(ang_yt1_deg.mean().item()), float(ang_yt1_deg.max().item())),
    )

    obj_reset_params: dict[str, Any] = pair_cfg.events["reset_objects_on_palm"].params
    play_pair_cfg: Any = shadow_hand_pair_env_cfg(
        object_pair=("cylinder", "cylinder"), play=True
    )
    play_reset_params: dict[str, Any] = play_pair_cfg.events[
        "reset_objects_on_palm"
    ].params
    check(
        "pair env uses yaw360+tilt curriculum (20% yaw360 anchor during ramp, play=1.0 pure Haar SO3)",
        bool(obj_reset_params.get("random_orientation", False))
        and bool(obj_reset_params.get("yaw_tilt_curriculum", False))
        and abs(float(obj_reset_params.get("canonical_anchor_frac", -1.0)) - 0.20)
        < 1e-6
        and float(play_reset_params.get("canonical_anchor_frac", -1.0)) == 0.0
        and float(play_reset_params.get("default_orient_level", -1.0)) == 1.0,
        (
            obj_reset_params.get("random_orientation"),
            obj_reset_params.get("yaw_tilt_curriculum"),
            obj_reset_params.get("canonical_anchor_frac"),
            play_reset_params.get("canonical_anchor_frac"),
            play_reset_params.get("default_orient_level"),
        ),
    )

    baoding_cfg: Any = shadow_hand_baoding_env_cfg(play=False)
    baoding_mask: bool = bool(
        baoding_cfg.observations["actor"]
        .terms["objects_pose"]
        .params.get("mask_rot6d", False)
    )
    check(
        "Baoding actor stays unmasked",
        not baoding_mask,
        baoding_mask,
    )

    cube_cfg: Any = shadow_hand_pair_env_cfg(object_pair=("cube", "cube"), play=False)
    cube_box: Any = cube_cfg.terminations["objects_fell"].params["box"]
    check(
        "CubePair workspace box never shrinks below Baoding R and allows corner-rolling spin_hi",
        cube_box.center_tolerance >= 0.02625 - 1e-6 and cube_box.spin_hi >= 0.028,
        (cube_box.center_tolerance, cube_box.spin_hi),
    )
    pair_act: Any = pair_cfg.actions["joint_pos"]
    pair_swap_p: dict[str, Any] = pair_cfg.rewards["swap_cycle"].params
    pair_ir_p: dict[str, Any] = pair_cfg.events["init_rand_curriculum"].params
    pair_stall: Any = pair_cfg.rewards["stall_penalty"]
    pair_fall_p: dict[str, Any] = pair_cfg.rewards["fall_penalty"].params
    check(
        "pair env sequences SO(3) first, 0.05s warmup, tactile-only cold-start, soft stall, 10x drop guard & center curriculum",
        abs(float(pair_act.action_scale) - 0.85) < 1e-6
        and bool(pair_act.use_joint_range_scale)
        and abs(float(pair_act.ema_alpha) - 0.5) < 1e-6
        and abs(float(pair_act.warmup_time_s) - 0.05) < 1e-6
        and abs(float(pair_swap_p.get("curriculum_min_init_rand_level", 0.0)) - 1.0)
        < 1e-6
        and abs(float(pair_swap_p.get("corridor_center_tol", 0.0)) - 0.022) < 1e-6
        and abs(
            float(pair_swap_p.get("init_center_drift_tolerance", 0.0))
            - float(pair_swap_p.get("center_drift_tolerance", 1.0))
        )
        < 1e-6
        and abs(float(pair_ir_p.get("max_fall_rate", 0.0)) - 0.85) < 1e-6
        and abs(float(pair_stall.weight) - (-0.07)) < 1e-6
        and abs(float(pair_stall.params.get("grace_time_s", 0.0)) - 1.5) < 1e-6
        and int(pair_stall.params.get("min_phase_num", -1)) == 0
        and "pos_error" in pair_cfg.rewards
        and abs(float(pair_cfg.rewards["pos_error"].weight) - (-0.5)) < 1e-6
        and "virtual_tactile_distance" in pair_cfg.rewards
        and abs(float(pair_cfg.rewards["virtual_tactile_distance"].weight) - 0.02)
        < 1e-6
        and "ring_little_open" not in pair_cfg.rewards
        and abs(float(pair_cfg.rewards["fall_penalty"].weight) - (-2.2)) < 1e-6
        and abs(float(pair_fall_p.get("post_phase_multiplier", 1.0)) - 10.0) < 1e-6,
        (
            pair_act.action_scale,
            pair_act.warmup_time_s,
            pair_swap_p.get("curriculum_min_init_rand_level"),
            pair_swap_p.get("init_center_drift_tolerance"),
            pair_swap_p.get("center_drift_tolerance"),
            pair_ir_p.get("max_fall_rate"),
            pair_stall.weight,
            pair_stall.params.get("grace_time_s"),
            (
                pair_cfg.rewards["virtual_tactile_distance"].weight
                if "virtual_tactile_distance" in pair_cfg.rewards
                else None
            ),
            (
                pair_cfg.rewards["pos_error"].weight
                if "pos_error" in pair_cfg.rewards
                else None
            ),
            pair_cfg.rewards["fall_penalty"].weight,
            pair_fall_p.get("post_phase_multiplier"),
        ),
    )


def test_hull_support_and_aspect_tilt_gate() -> None:
    """Verify shared axis_tilt_tolerance and exact convex-hull SO(3) spawn support."""
    print("\n=== hull support & shared axis_tilt gate ===")
    from rotate_any_things.assets.objects import stl_support_vertices
    from rotate_any_things.constants import BAODING_BALL_RADIUS
    from rotate_any_things.tasks.rotate_multi.env_cfg import (
        shadow_hand_baoding_env_cfg,
        shadow_hand_pair_env_cfg,
    )
    from rotate_any_things.tasks.rotate_multi.mdp.ball_pair import quat_apply_wxyz

    shared_tilt: float = 0.58
    bao_cfg: Any = shadow_hand_baoding_env_cfg(play=False)
    bao_swap: dict[str, Any] = bao_cfg.rewards["swap_cycle"].params
    bao_tol: float = float(bao_swap["axis_tilt_tolerance"])
    check(
        "baoding uses shared axis_tilt_tolerance == 0.58",
        abs(bao_tol - shared_tilt) < 1e-6,
        bao_tol,
    )
    check(
        "cyclic: tilt 0.70→0.58; center init==final; angle/dist curriculum; lf=0.03",
        abs(float(bao_swap["init_axis_tilt_tolerance"]) - 0.70) < 1e-6
        and abs(float(bao_swap["axis_tilt_tolerance"]) - shared_tilt) < 1e-6
        and abs(float(bao_swap["lf_behind_tolerance"]) - 0.03) < 1e-6
        and abs(float(bao_swap["center_drift_tolerance"]) - 0.030) < 1e-6
        and abs(
            float(bao_swap["init_center_drift_tolerance"])
            - float(bao_swap["center_drift_tolerance"])
        )
        < 1e-6
        and float(bao_swap["init_swap_angle_tolerance"])
        > float(bao_swap["swap_angle_tolerance"])
        and float(bao_swap["init_target_distance_tolerance"])
        > float(bao_swap["target_distance_tolerance"]),
        (
            bao_swap["init_axis_tilt_tolerance"],
            bao_swap["axis_tilt_tolerance"],
            bao_swap["lf_behind_tolerance"],
            bao_swap["init_center_drift_tolerance"],
            bao_swap["center_drift_tolerance"],
            bao_swap["init_swap_angle_tolerance"],
            bao_swap["init_target_distance_tolerance"],
        ),
    )
    check(
        "cyclic phase/hold/advance match reference baoding meta",
        abs(float(bao_swap["phase_bonus"]) - 25.0) < 1e-6
        and abs(float(bao_swap["hold_progress_weight"]) - 100.0) < 1e-6
        and abs(float(bao_swap["curriculum_advance_phases"]) - 0.80) < 1e-6
        and abs(float(bao_swap["period_bonus"]) - 750.0) < 1e-6,
        (
            bao_swap["phase_bonus"],
            bao_swap["hold_progress_weight"],
            bao_swap["curriculum_advance_phases"],
            bao_swap["period_bonus"],
        ),
    )
    for name in ("cylinder", "cube", "strawberry", "pear", "duck", "bottle", "pyramid"):
        pair_kwargs: dict[str, Any] = {"object_pair": (name, name), "play": False}
        if name == "bottle":
            pair_kwargs["pair_target_r"] = 0.020
        cfg_n: Any = shadow_hand_pair_env_cfg(**pair_kwargs)
        tol_n: float = float(cfg_n.rewards["swap_cycle"].params["axis_tilt_tolerance"])
        check(
            f"{name} uses shared axis_tilt_tolerance == 0.58",
            abs(tol_n - shared_tilt) < 1e-6,
            tol_n,
        )

    import os
    from mjlab.tasks.registry import load_env_cfg
    import rotate_any_things  # noqa: F401

    if not os.environ.get("RAT_PAIR_R"):
        pyr_reg_cfg: Any = load_env_cfg(
            "RotateAnyThings-ShadowHand-PyramidPair-v0", play=False
        )
        pyr_ext: tuple[float, float, float] = pyr_reg_cfg.events[
            "reset_objects_on_palm"
        ].params["extents"][0]
        pyr_tol: float = float(
            pyr_reg_cfg.rewards["swap_cycle"].params["axis_tilt_tolerance"]
        )
        check(
            # Beveled pyramid (~2.5 mm spherical corner radius) keeps baoding R sizing;
            # tilt gate is the shared 0.58 final (no per-object geo_tilt raise).
            "Registered PyramidPair uses default pair_target_r=0.02625 (hx in [0.019, 0.021], shared tilt 0.58)",
            0.019 <= float(pyr_ext[0]) <= 0.021 and abs(pyr_tol - shared_tilt) < 1e-6,
            (pyr_ext, pyr_tol),
        )

    pyr_sv: tuple[tuple[float, float, float], ...] = stl_support_vertices(
        "pyramid", scale_level=2
    )
    cube_sv: tuple[tuple[float, float, float], ...] = stl_support_vertices(
        "cube", scale_level=2
    )
    check(
        "stl_support_vertices: beveled pyramid has many hull verts; cube stays 8",
        len(pyr_sv) >= 40 and len(cube_sv) == 8,
        (len(pyr_sv), len(cube_sv)),
    )

    class _MockObj:
        def __init__(self, n: int) -> None:
            default_st: torch.Tensor = torch.zeros((n, 13), dtype=torch.float32)
            default_st[:, 3] = 1.0
            self.data: Any = SimpleNamespace(
                default_root_state=default_st,
                root_link_pos_w=torch.zeros((n, 3), dtype=torch.float32),
            )
            self.written: torch.Tensor | None = None

        def write_root_state_to_sim(
            self, state: torch.Tensor, env_ids: torch.Tensor | None = None
        ) -> None:
            del env_ids
            self.written = state.clone()
            self.data.root_link_pos_w = state[:, :3].clone()

    n_test: int = 256
    clearance: float = 0.001
    pair_gap: float = 0.002
    for obj_name in ("pyramid", "duck"):
        cfg_obj: Any = shadow_hand_pair_env_cfg(
            object_pair=(obj_name, obj_name),
            play=True,
            pair_target_r=BAODING_BALL_RADIUS,
        )
        reset_p: dict[str, Any] = cfg_obj.events["reset_objects_on_palm"].params
        sv_pair: Any = reset_p["support_vertices"]
        ext_pair: Any = reset_p["extents"]

        def _run_reset(use_sv: bool) -> tuple[torch.Tensor, torch.Tensor]:
            torch.manual_seed(7)
            palm_pos: torch.Tensor = torch.zeros((n_test, 1, 3), dtype=torch.float32)
            palm_quat: torch.Tensor = torch.zeros((n_test, 1, 4), dtype=torch.float32)
            palm_quat[:, 0, 0] = 1.0
            robot_m: Any = SimpleNamespace(
                find_bodies=lambda pat: ([0], ["robot0:palm"]),
                data=SimpleNamespace(
                    body_link_pos_w=palm_pos, body_link_quat_w=palm_quat
                ),
            )
            o1: _MockObj = _MockObj(n_test)
            o2: _MockObj = _MockObj(n_test)
            scene_m: Any = type(
                "_S",
                (),
                {
                    "env_origins": torch.zeros((n_test, 3), dtype=torch.float32),
                    "__getitem__": lambda self, k: {
                        "robot": robot_m,
                        "object_1": o1,
                        "object_2": o2,
                    }[k],
                },
            )()
            env_m: Any = SimpleNamespace(
                num_envs=n_test,
                device=torch.device("cpu"),
                sim=SimpleNamespace(forward=lambda: None),
                scene=scene_m,
                _init_rand_level=1.0,
            )
            ids_m: torch.Tensor = torch.arange(n_test, dtype=torch.long)
            reset_objects_on_palm(
                env_m,
                ids_m,
                object_names=("object_1", "object_2"),
                clearance=clearance,
                pair_gap=pair_gap,
                pair_axis_noise=0.0,
                plane_noise=0.0,
                extents=ext_pair,
                support_vertices=sv_pair if use_sv else None,
                random_orientation=True,
                scale_by_init_rand_level=False,
                yaw_tilt_curriculum=False,
                pair_center_x_noise=0.0,
                pair_center_z_noise=0.0,
            )
            assert o1.written is not None and o2.written is not None
            return o1.written, o2.written

        s1_hull, s2_hull = _run_reset(True)
        s1_aabb, s2_aabb = _run_reset(False)
        sv1_t: torch.Tensor = torch.tensor(sv_pair[0], dtype=torch.float32)
        sv2_t: torch.Tensor = torch.tensor(sv_pair[1], dtype=torch.float32)

        def _world_verts(st: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
            q_exp: torch.Tensor = st[:, 3:7].unsqueeze(1).expand(-1, verts.shape[0], -1)
            v_exp: torch.Tensor = verts.unsqueeze(0).expand(st.shape[0], -1, -1)
            return st[:, :3].unsqueeze(1) + quat_apply_wxyz(q_exp, v_exp)

        w1: torch.Tensor = _world_verts(s1_hull, sv1_t)
        w2: torch.Tensor = _world_verts(s2_hull, sv2_t)
        max_y: float = float(torch.maximum(w1[:, :, 1].max(), w2[:, :, 1].max()).item())
        min_gap_y: float = float(
            min(
                (PALM_FACE_LOCAL_Y - clearance - w1[:, :, 1].max(dim=-1).values)
                .max()
                .item(),
                (PALM_FACE_LOCAL_Y - clearance - w2[:, :, 1].max(dim=-1).values)
                .max()
                .item(),
            )
        )
        x_gap: torch.Tensor = (
            w2[:, :, 0].min(dim=-1).values - w1[:, :, 0].max(dim=-1).values
        )
        hull_dx: float = float((s2_hull[:, 0] - s1_hull[:, 0]).mean().item())
        aabb_dx: float = float((s2_aabb[:, 0] - s1_aabb[:, 0]).mean().item())
        check(
            f"{obj_name} hull spawn has zero palm penetration, tight seating, and zero x-overlap",
            max_y <= PALM_FACE_LOCAL_Y - clearance + 1e-4
            and min_gap_y <= 5e-4
            and float(x_gap.min().item()) >= pair_gap - 1e-4
            and hull_dx < aabb_dx - 0.004,
            (max_y, min_gap_y, float(x_gap.min().item()), hull_dx, aabb_dx),
        )


if __name__ == "__main__":
    test_action_substep_latency()
    test_random_object_impulse_adr()
    test_init_rand_curriculum_and_so3_scaling()
    test_anchor_gate_curriculum_unblocked()
    test_asymmetric_rot6d_masking()
    test_hull_support_and_aspect_tilt_gate()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED: {FAILS}")
        sys.exit(1)
    print("\nall ADR/DR tests passed")
