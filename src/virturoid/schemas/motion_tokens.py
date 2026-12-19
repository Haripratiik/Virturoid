"""Motion clips and tokenizer scores: the records behind the joint-token action model (docs/joint_token_action_model_plan.md).

A ``MotionClipMeta`` describes one recorded rollout: which body, which controller, the joints in the order every
array uses, the rate the targets were issued at, the PD gains that tracked them, and the verdict physics gave the
rollout. The arrays live beside it in an npz written by ``services/trajectory_store``. This module stays pure
Python so the schema layer never imports numpy; ``CLIP_ARRAYS`` names the arrays and their shapes so the store can
check them.

A ``TokenizerScore`` is one row of the tokenizer bake-off: how many tokens a tokenizer spends per joint-second,
how far its reconstruction lands from the original targets, and whether the decoded targets still walk the body
when they are replayed through the same harness that verified the original.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from virturoid.schemas.base import ValidationResult, VersionedEntity, require_non_empty

MOTION_CLIP_SCHEMA = "motion_clip/v1"

#: The arrays every clip carries. ``T`` = control ticks recorded, ``N`` = actuated joints, in token order
#: (``morph_graph.encode_robot``). Each row is the state the controller acted from and the target it issued.
CLIP_ARRAYS: dict[str, tuple] = {
    "targets": ("T", "N"),        # PD position targets issued at the tick, held for one control period (rad)
    "joint_pos": ("T", "N"),      # joint positions at the tick, before the new target applies (rad)
    "joint_vel": ("T", "N"),      # joint velocities at the tick (rad/s)
    "base_pos": ("T", 3),         # free-joint position, world frame (m)
    "base_quat": ("T", 4),        # free-joint orientation, w x y z
    "base_linvel": ("T", 3),      # free-joint linear velocity, world frame (MuJoCo qvel[0:3])
    "base_angvel": ("T", 3),      # free-joint angular velocity, body frame (MuJoCo qvel[3:6])
    "body_static": ("N", 14),     # morph_graph static token features (MorphGraph.STATIC_DIM)
    "parent": ("N",),             # parent token index, -1 = attached to the base
}

#: Where a clip's targets came from. ``program`` = a control program driven live; ``replay`` = a target table
#: played back (for example decoded tokens); ``policy`` = a learned policy (Phase 2 onward).
CLIP_SOURCES = ("program", "replay", "policy")


@dataclass
class MotionClipMeta(VersionedEntity):
    schema: str = MOTION_CLIP_SCHEMA
    body_id: str = ""                         # stable id of the body (same body -> same id across clips)
    body_label: str = ""                      # what the body was composed from, for people reading a report
    controller: str = ""                      # control law, e.g. "crawl_wave_gait"
    source: str = "program"                   # one of CLIP_SOURCES
    joint_names: list[str] = field(default_factory=list)       # token order, the order of every (.., N) array
    default_pose: list[float] = field(default_factory=list)    # rest pose the targets are relative to (rad)
    position_limits: list[list[float]] = field(default_factory=list)   # [lo, hi] per joint (rad)
    control_hz: float = 50.0
    control_period_steps: int = 10            # physics steps each target is held for
    physics_dt: float = 0.002
    kp: float = 0.0                           # PD gains that tracked the targets
    kd: float = 0.0
    horizon_steps: int = 0                    # physics steps requested
    n_ticks: int = 0                          # control ticks recorded (fewer than requested if the body fell)
    program: dict = field(default_factory=dict)        # controller parameters (enough to re-run the clip)
    operating_point: dict = field(default_factory=dict)
    verdict: str = ""                         # gait_quality.classify on this rollout
    metrics: dict = field(default_factory=dict)        # scalar metrics only, never the qpos trace
    achieved_cmd: list[float] = field(default_factory=list)   # [vx, vy, wz] measured over the clip
    parent_clip: str = ""                     # for a replay: the clip whose targets were decoded and replayed
    notes: list[str] = field(default_factory=list)

    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    @property
    def credible(self) -> bool:
        return str(self.verdict).startswith("CREDIBLE")

    def validate(self) -> ValidationResult:
        result = super().validate()
        if self.schema != MOTION_CLIP_SCHEMA:
            result.add("schema", f"expected schema {MOTION_CLIP_SCHEMA}, got {self.schema!r}", "schema")
        require_non_empty(result, self.body_id, "body_id", "A clip must name the body it was recorded on.")
        require_non_empty(result, self.controller, "controller", "A clip must name the control law that drove it.")
        if self.source not in CLIP_SOURCES:
            result.add("source", f"source must be one of {CLIP_SOURCES}, got {self.source!r}", "source")
        require_non_empty(result, self.joint_names, "joint_names", "A clip needs at least one actuated joint.")
        n = len(self.joint_names)
        if len(set(self.joint_names)) != n:
            result.add("joint_names", "joint names must be unique", "joint_names")
        if len(self.default_pose) != n:
            result.add("default_pose", f"default_pose has {len(self.default_pose)} entries for {n} joints",
                       "default_pose")
        if len(self.position_limits) != n:
            result.add("position_limits", f"position_limits has {len(self.position_limits)} entries for {n} joints",
                       "position_limits")
        else:
            for name, lim in zip(self.joint_names, self.position_limits):
                if len(lim) != 2 or not all(_finite(v) for v in lim) or not float(lim[0]) < float(lim[1]):
                    result.add("position_limits", f"joint {name!r} limits must be finite [lo, hi] with lo < hi",
                               "position_limits")
                    break
        if not all(_finite(v) for v in self.default_pose):
            result.add("default_pose", "default_pose must be finite", "default_pose")
        if not (_finite(self.control_hz) and self.control_hz > 0):
            result.add("control_hz", "control_hz must be a positive number", "control_hz")
        if not (_finite(self.physics_dt) and self.physics_dt > 0):
            result.add("physics_dt", "physics_dt must be a positive number", "physics_dt")
        if int(self.control_period_steps) < 1:
            result.add("control_period_steps", "control_period_steps must be >= 1", "control_period_steps")
        if not (_finite(self.kp) and self.kp > 0 and _finite(self.kd) and self.kd >= 0):
            result.add("pd_gains", "kp must be > 0 and kd >= 0", "kp")
        if int(self.n_ticks) < 1:
            result.add("n_ticks", "a clip must hold at least one control tick", "n_ticks")
        if int(self.horizon_steps) < int(self.n_ticks):
            result.add("horizon_steps", "horizon_steps cannot be shorter than the ticks recorded", "horizon_steps")
        if self.source == "replay" and not self.parent_clip:
            result.add("parent_clip", "a replay must name the clip it replays", "parent_clip")
        if self.achieved_cmd and len(self.achieved_cmd) != 3:
            result.add("achieved_cmd", "achieved_cmd is [vx, vy, wz]", "achieved_cmd")
        if any(isinstance(v, (list, tuple, dict)) for v in self.metrics.values()):
            result.add("metrics", "metrics holds scalars only; traces belong in the clip arrays", "metrics",
                       severity="warning")
        return result


@dataclass
class TokenizerScore:
    """One tokenizer measured on held-out clips. Reconstruction numbers are on the targets in radians."""
    tokenizer: str
    params: dict = field(default_factory=dict)
    vocab_size: int = 0
    fixed_length: bool = True                 # same token count for every chunk (one-pass parallel decoding)
    tokens_per_joint_second: float = 0.0
    rmse_rad: float = 0.0
    max_abs_rad: float = 0.0
    n_clips: int = 0
    n_bodies: int = 0
    n_credible: int = 0                       # held-out clips that were CREDIBLE WALK before tokenizing
    credible_kept: int = 0                    # ...and still were after replaying the decoded targets
    forward_ratio_median: float = 0.0         # replayed forward / original forward, credible clips
    notes: list[str] = field(default_factory=list)

    @property
    def credible_kept_frac(self) -> float:
        return self.credible_kept / self.n_credible if self.n_credible else 0.0

    def validate(self) -> ValidationResult:
        result = ValidationResult()
        require_non_empty(result, self.tokenizer, "tokenizer", "A score must name its tokenizer.")
        if self.vocab_size < 1:
            result.add("vocab_size", "vocab_size must be >= 1", "vocab_size")
        for name in ("tokens_per_joint_second", "rmse_rad", "max_abs_rad"):
            v = getattr(self, name)
            if not (_finite(v) and v >= 0):
                result.add(name, f"{name} must be a finite non-negative number", name)
        if not 0 <= self.credible_kept <= self.n_credible <= self.n_clips:
            result.add("credible_kept", "need 0 <= credible_kept <= n_credible <= n_clips", "credible_kept")
        return result


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False
