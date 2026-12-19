"""Record what a controller did to a body, one control tick at a time (Phase 0 of the joint-token action model).

The recorder has no rollout loop of its own. It drives ``gene_build._run_exported_controller``, the harness that
verifies every shipped control program, and listens at each control tick through its ``on_tick`` hook. So a clip
is measured by the same code that measures an export: the same rest-keyframe reset, the same rate decimation, the
same PD law and torque clamps, the same verdict. A second loop would drift from the first; this one cannot.

Replays go through that harness too. ``REPLAY_CONTROLLER_SOURCE`` is a controller with the shipped
``GaitController`` interface that plays back a table of targets, clamped to the joint limits the way the crawl
controller clamps them. Replaying a clip's own targets reproduces the clip exactly; replaying targets decoded from
tokens measures what tokenizing cost the body, in physics rather than in radians.
"""

from __future__ import annotations

import hashlib
import json
import math

from virturoid.schemas.motion_tokens import MotionClipMeta

#: Plays back a recorded target table at the rate it was recorded at. Same interface as the shipped controllers,
#: so ``_run_exported_controller`` runs it unchanged. Holds the last row if asked past the end of the table.
REPLAY_CONTROLLER_SOURCE = '''"""Plays back a table of joint position targets at the control period it was recorded at."""


class GaitController:
    def __init__(self, params):
        self.joint_names = list(params["joint_names"])
        self.limits = params["position_limits"]
        self.rows = params["replay_targets"]
        self.period_s = float(params["replay_period_s"])

    def infer(self, t_seconds):
        i = int(round(float(t_seconds) / self.period_s))
        row = self.rows[min(max(i, 0), len(self.rows) - 1)]
        return {name: max(lim[0], min(lim[1], float(v)))
                for name, v, lim in zip(self.joint_names, row, self.limits)}
'''

#: Scalar metrics copied from the harness result into the clip. The qpos trace stays out of the metadata.
_METRIC_KEYS = ("forward", "height_ratio", "alive", "survived", "speed", "cadence", "upright_frac", "support_frac",
                "n_feet", "steps", "inverted_at_step", "inverted_frac", "tilt_max_deg", "flipped_over")


def body_fingerprint(gene) -> str:
    """A stable id for the physical body: the hash of the MJCF the simulator compiles. Two genes that compile to
    the same model are the same body as far as a clip is concerned."""
    from virturoid.services.morph_policy import robot_mjcf
    return "body_" + hashlib.sha256(robot_mjcf(gene).encode("utf-8")).hexdigest()[:16]


class _TickLog:
    """Collects one row per control tick from inside the harness. Reads only."""

    def __init__(self):
        self.rows: dict[str, list] = {k: [] for k in ("targets", "joint_pos", "joint_vel", "base_pos", "base_quat",
                                                      "base_linvel", "base_angvel")}
        self.ticks: list[int] = []
        self.layout = None

    def __call__(self, t, data, tgt, graph) -> None:
        import numpy as np
        if self.layout is None:
            import mujoco
            model = data.model
            names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[int(u), 0]))
                     for u in graph.act_u]
            self.layout = {
                "qadr": np.asarray(graph.qadr, dtype=int), "vadr": np.asarray(graph.vadr, dtype=int),
                "bq": int(graph.base_qadr), "bv": int(model.jnt_dofadr[int(graph.base_jid)]),
                "names": names, "dt": float(model.opt.timestep),
                "static": np.asarray(graph.static, dtype=float).copy(),
                "parent": np.asarray(graph.parent, dtype=int).copy(),
            }
        lay = self.layout
        bq, bv = lay["bq"], lay["bv"]
        self.ticks.append(int(t))
        self.rows["targets"].append(np.array(tgt, dtype=float, copy=True))
        self.rows["joint_pos"].append(data.qpos[lay["qadr"]].copy())
        self.rows["joint_vel"].append(data.qvel[lay["vadr"]].copy())
        self.rows["base_pos"].append(data.qpos[bq:bq + 3].copy())
        self.rows["base_quat"].append(data.qpos[bq + 3:bq + 7].copy())
        self.rows["base_linvel"].append(data.qvel[bv:bv + 3].copy())
        self.rows["base_angvel"].append(data.qvel[bv + 3:bv + 6].copy())

    def arrays(self) -> dict:
        import numpy as np
        out = {k: np.asarray(v, dtype=float) for k, v in self.rows.items()}
        out["body_static"] = self.layout["static"]
        out["parent"] = self.layout["parent"]
        return out


def _scalar_metrics(r: dict) -> dict:
    from virturoid.services.gait_quality import course_summary, settling
    m = {k: r[k] for k in _METRIC_KEYS if k in r and isinstance(r[k], (bool, int, float, str))}
    course = course_summary(r)
    if course:
        m.update({f"course_{k}": v for k, v in course.items() if isinstance(v, (bool, int, float, str))})
    s = settling(r)
    if s:
        m["settling_holds_rate"] = bool(s["holds_rate"])
    return m


def _yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def achieved_command(base_pos, base_quat, duration_s: float) -> list[float]:
    """The command this clip actually carried out: [vx, vy] in the frame of the heading it started on, and the mean
    yaw rate. Hindsight relabelling, so a clip recorded under an open-loop gait can train a command-conditioned
    model with the command it fulfilled."""
    import numpy as np
    if len(base_pos) < 2 or duration_s <= 0:
        return [0.0, 0.0, 0.0]
    yaw = np.array([_yaw(q) for q in base_quat])
    dyaw = float(np.sum((np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi))     # unwrapped heading change
    dx, dy = (np.asarray(base_pos[-1][:2]) - np.asarray(base_pos[0][:2])).tolist()
    c, s = math.cos(yaw[0]), math.sin(yaw[0])
    return [round((c * dx + s * dy) / duration_s, 4), round((-s * dx + c * dy) / duration_s, 4),
            round(dyaw / duration_s, 4)]


def _clip_id(meta_core: dict, targets) -> str:
    h = hashlib.sha256(json.dumps(meta_core, sort_keys=True, default=str).encode("utf-8"))
    h.update(targets.tobytes())
    return "clip_" + h.hexdigest()[:16]


def _controller_source_for(program: dict) -> str:
    from virturoid.services import gene_build as GB
    law = program.get("policy_type")
    if law == "crawl_wave_gait":
        return GB._CRAWL_CONTROLLER_SOURCE
    if law == "trot_cpg_gait":
        return GB._GAIT_CONTROLLER_SOURCE
    raise ValueError(f"no shipped controller source for policy_type {law!r}; pass controller_source")


def _run(gene, program: dict, source: str, *, steps: int, control_hz: float):
    from virturoid.services import gene_build as GB
    log = _TickLog()
    r = GB._run_exported_controller(gene, program, source, steps=int(steps), control_hz=float(control_hz),
                                    on_tick=log)
    if log.layout is None or not log.ticks:
        raise ValueError("the harness recorded no control ticks")
    return log, r


def _meta(*, log: _TickLog, r: dict, body_id: str, body_label: str, controller: str, source: str, program: dict,
          default_pose, position_limits, control_hz: float, kp: float, kd: float, steps: int,
          operating_point: dict | None, parent_clip: str, notes) -> tuple[MotionClipMeta, dict]:
    arrays = log.arrays()
    lay = log.layout
    n_ticks = len(log.ticks)
    dec = log.ticks[1] - log.ticks[0] if n_ticks > 1 else max(1, int(round(1.0 / (control_hz * lay["dt"]))))
    alive = int(r.get("alive", steps))
    core = {"body_id": body_id, "controller": controller, "source": source, "parent_clip": parent_clip,
            "steps": int(steps), "control_hz": float(control_hz), "kp": float(kp), "kd": float(kd),
            "program": {k: v for k, v in program.items() if k != "replay_targets"}}
    meta = MotionClipMeta(
        id=_clip_id(core, arrays["targets"]), body_id=body_id, body_label=body_label, controller=controller,
        source=source, joint_names=list(lay["names"]), default_pose=[float(v) for v in default_pose],
        position_limits=[[float(lo), float(hi)] for lo, hi in position_limits], control_hz=float(control_hz),
        control_period_steps=int(dec), physics_dt=float(lay["dt"]), kp=float(kp), kd=float(kd),
        horizon_steps=int(steps), n_ticks=n_ticks,
        program={k: v for k, v in program.items() if k != "replay_targets"},
        operating_point=dict(operating_point or {}), verdict=str(r.get("verdict", "")),
        metrics=_scalar_metrics(r),
        achieved_cmd=achieved_command(arrays["base_pos"], arrays["base_quat"], max(1, alive) * lay["dt"]),
        parent_clip=parent_clip, notes=list(notes or []))
    return meta, arrays


def _token_order(values, program_names, token_names):
    """Re-order a per-joint list from the program's joint order into token order (they agree today; by name, so a
    disagreement can never put one joint's value on another)."""
    by_name = dict(zip(program_names, values))
    missing = [n for n in token_names if n not in by_name]
    if missing:
        raise ValueError(f"program does not cover joints {missing[:4]}")
    return [by_name[n] for n in token_names]


def record_program_clip(gene, program: dict, *, steps: int = 1200, control_hz: float | None = None,
                        controller_source: str | None = None, body_id: str = "", body_label: str = "",
                        notes=()) -> tuple[MotionClipMeta, dict, dict]:
    """Drive ``program`` on ``gene`` through the export harness and record every control tick.

    Returns ``(meta, arrays, r)``: the clip metadata, the per-tick arrays named in ``motion_tokens.CLIP_ARRAYS``
    (all in token order), and the harness's own result dict (with the qpos trace and verdict). ``program`` is a
    control-program dict as ``extract_crawl_gait_params`` returns it, or as ``software/control_program.json``
    holds it.
    """
    from virturoid.services import gene_build as GB
    source = controller_source or _controller_source_for(program)
    hz = float(control_hz or program.get("control_frequency_hz") or GB._EXPORT_CONTROL_HZ)
    log, r = _run(gene, program, source, steps=steps, control_hz=hz)
    names = log.layout["names"]
    kp = float(program.get("kp", GB._EXPORT_PD_KP)); kd = float(program.get("kd", GB._EXPORT_PD_KD))
    meta, arrays = _meta(
        log=log, r=r, body_id=body_id or body_fingerprint(gene), body_label=body_label,
        controller=str(program.get("policy_type") or "unknown"), source="program", program=program,
        default_pose=_token_order(program["default_pose"], program["joint_names"], names),
        position_limits=_token_order(program["position_limits"], program["joint_names"], names),
        control_hz=hz, kp=kp, kd=kd, steps=steps, operating_point=program.get("operating_point"),
        parent_clip="", notes=notes)
    return meta, arrays, r


def replay_targets(gene, clip: MotionClipMeta, targets, *, steps: int | None = None, tag: str = "",
                   notes=()) -> tuple[MotionClipMeta, dict, dict]:
    """Play ``targets`` (``(T, N)`` in the clip's token order) back on ``gene`` through the same harness, at the
    clip's control rate and PD gains, and record the result as a replay clip of ``clip``.

    With ``targets`` equal to the clip's own recorded targets this reproduces the clip exactly. With targets
    decoded from tokens it measures what the tokenizer cost the body.
    """
    import numpy as np
    tab = np.asarray(targets, dtype=float)
    if tab.ndim != 2 or tab.shape[1] != clip.n_joints:
        raise ValueError(f"targets must be (T, {clip.n_joints}); got {tab.shape}")
    program = {
        "policy_type": "replay", "joint_names": list(clip.joint_names),
        "position_limits": [list(lim) for lim in clip.position_limits],
        "replay_targets": tab.tolist(), "replay_period_s": clip.control_period_steps * clip.physics_dt,
        "kp": clip.kp, "kd": clip.kd, "replay_of": clip.id, "replay_tag": tag,
    }
    horizon = int(steps or clip.horizon_steps)
    log, r = _run(gene, program, REPLAY_CONTROLLER_SOURCE, steps=horizon, control_hz=clip.control_hz)
    meta, arrays = _meta(
        log=log, r=r, body_id=clip.body_id, body_label=clip.body_label, controller=clip.controller,
        source="replay", program=program, default_pose=clip.default_pose, position_limits=clip.position_limits,
        control_hz=clip.control_hz, kp=clip.kp, kd=clip.kd, steps=horizon, operating_point=clip.operating_point,
        parent_clip=clip.id, notes=notes)
    return meta, arrays, r
