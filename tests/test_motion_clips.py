"""Phase 0 of the joint-token action model: motion clips, their store, and the recorder behind them.

The recorder's one promise is that a clip is measured by the code that verifies shipped controllers, so the
physics tests here check relationships, not numbers: recording a program gives exactly what the export harness
gives, listening changes nothing, and replaying a clip's own targets reproduces the clip bit for bit.
"""
from __future__ import annotations

import numpy as np
import pytest

from virturoid.schemas.motion_tokens import CLIP_ARRAYS, MotionClipMeta, TokenizerScore
from virturoid.services.trajectory_store import TrajectoryStore, check_arrays


def _meta(**over) -> MotionClipMeta:
    base = dict(id="clip_test", body_id="body_x", controller="crawl_wave_gait", source="program",
                joint_names=["hip", "knee"], default_pose=[0.0, 0.5], position_limits=[[-1.0, 1.0], [0.0, 1.5]],
                control_hz=50.0, control_period_steps=10, physics_dt=0.002, kp=30.0, kd=1.5, horizon_steps=40,
                n_ticks=4, verdict="CREDIBLE WALK", metrics={"forward": 0.4})
    base.update(over)
    return MotionClipMeta(**base)


def _arrays(t: int = 4, n: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, spec in CLIP_ARRAYS.items():
        shape = tuple({"T": t, "N": n}.get(d, d) for d in spec)
        out[name] = rng.normal(size=shape) if name != "parent" else -np.ones(shape, dtype=int)
    return out


# ---------------------------------------------------------------- schema
def test_a_well_formed_clip_validates():
    m = _meta()
    assert m.validate().ok
    assert m.credible and m.n_joints == 2


@pytest.mark.parametrize("over, code", [
    ({"default_pose": [0.0]}, "default_pose"),
    ({"position_limits": [[-1.0, 1.0], [1.0, 0.0]]}, "position_limits"),
    ({"joint_names": ["hip", "hip"]}, "joint_names"),
    ({"source": "replay"}, "parent_clip"),
    ({"source": "dream"}, "source"),
    ({"kp": 0.0}, "pd_gains"),
    ({"n_ticks": 0}, "n_ticks"),
    ({"horizon_steps": 2}, "horizon_steps"),
    ({"achieved_cmd": [0.1, 0.0]}, "achieved_cmd"),
])
def test_a_clip_that_contradicts_itself_is_rejected(over, code):
    issues = _meta(**over).validate().issues
    assert any(i.code == code and i.severity == "error" for i in issues), issues


def test_a_tokenizer_score_cannot_keep_more_walks_than_it_had():
    s = TokenizerScore(tokenizer="bin", vocab_size=256, n_clips=4, n_credible=2, credible_kept=3)
    assert not s.validate().ok
    ok = TokenizerScore(tokenizer="bin", vocab_size=256, n_clips=4, n_credible=2, credible_kept=2)
    assert ok.validate().ok and ok.credible_kept_frac == 1.0


# ---------------------------------------------------------------- store
def test_the_store_needs_an_explicit_root():
    with pytest.raises(ValueError):
        TrajectoryStore("")


def test_a_clip_round_trips_and_a_second_add_writes_nothing(tmp_path):
    store = TrajectoryStore(tmp_path / "traj")
    m, a = _meta(), _arrays()
    assert store.add(m, a) == m.id
    index = (tmp_path / "traj" / "index.jsonl").read_text(encoding="utf-8")
    store.add(m, a)
    assert (tmp_path / "traj" / "index.jsonl").read_text(encoding="utf-8") == index
    fresh = TrajectoryStore(tmp_path / "traj")                   # a new reader sees what the writer wrote
    got_meta, got = fresh.load(m.id)
    assert got_meta.to_dict() == m.to_dict()
    for k in CLIP_ARRAYS:
        assert np.array_equal(got[k], a[k]), k
    assert fresh.body_ids() == ["body_x"]
    assert [x.id for x in fresh.metas(credible=True)] == [m.id]
    assert fresh.metas(credible=False) == []


def test_arrays_that_disagree_with_their_metadata_are_refused(tmp_path):
    store = TrajectoryStore(tmp_path / "traj")
    a = _arrays(t=5)                                             # metadata says 4 ticks
    assert any("targets" in p for p in check_arrays(_meta(), a))
    with pytest.raises(ValueError):
        store.add(_meta(), a)
    a = _arrays()
    a["joint_pos"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        store.add(_meta(), a)


# ---------------------------------------------------------------- recorder (physics)
@pytest.fixture(scope="module")
def walker():
    pytest.importorskip("mujoco")
    from virturoid.services.morph_policy import extract_crawl_gait_params
    from virturoid.services.morphology_composer import compose_robot
    gene = compose_robot("a simple four-legged walking robot", llm=None, ensure_walkable=True)
    plan = extract_crawl_gait_params(gene)
    if not plan:
        pytest.skip("this body has no verified crawl program")
    return gene, {"control_frequency_hz": 50.0, **plan}


_KEYS = ("forward", "height_ratio", "alive", "survived", "cadence", "upright_frac", "support_frac", "verdict")


def test_recording_is_the_export_harness_and_listening_changes_nothing(walker):
    from virturoid.services import gene_build as GB
    from virturoid.services.motion_recorder import record_program_clip
    gene, program = walker
    plain = GB._run_exported_controller(gene, program, GB._CRAWL_CONTROLLER_SOURCE, steps=800)
    meta, arrays, r = record_program_clip(gene, program, steps=800)
    assert {k: r[k] for k in _KEYS} == {k: plain[k] for k in _KEYS}
    assert all(np.array_equal(x, y) for x, y in zip(r["qpos_frames"], plain["qpos_frames"]))
    assert meta.verdict == plain["verdict"] and meta.metrics["forward"] == plain["forward"]
    # one row per control tick: 800 steps at 50 Hz on a 500 Hz simulator is a target every 10 steps
    assert meta.control_period_steps == 10 and meta.n_ticks == 80
    assert meta.validate().ok and check_arrays(meta, arrays) == []
    # the recorded targets are the shipped controller's own output, joint by joint
    ns: dict = {}
    exec(compile(GB._CRAWL_CONTROLLER_SOURCE, "<controller>", "exec"), ns)  # noqa: S102
    ctl = ns["GaitController"](program)
    for tick in (0, 17, 79):
        out = ctl.infer(tick * meta.control_period_steps * meta.physics_dt)
        assert np.array_equal(arrays["targets"][tick], [out[n] for n in meta.joint_names])


def test_replaying_a_clips_own_targets_reproduces_it_exactly(walker, tmp_path):
    from virturoid.services.motion_recorder import record_program_clip, replay_targets
    gene, program = walker
    meta, arrays, r = record_program_clip(gene, program, steps=800)
    rmeta, rarrays, rr = replay_targets(gene, meta, arrays["targets"], tag="identity")
    assert {k: rr[k] for k in _KEYS} == {k: r[k] for k in _KEYS}
    for k in ("targets", "joint_pos", "joint_vel", "base_pos", "base_quat"):
        assert np.array_equal(rarrays[k], arrays[k]), k
    assert rmeta.source == "replay" and rmeta.parent_clip == meta.id and rmeta.id != meta.id
    store = TrajectoryStore(tmp_path / "traj")
    store.add(meta, arrays)
    store.add(rmeta, rarrays)
    assert [m.id for m in store.metas(source="replay")] == [rmeta.id]


def test_a_replayed_target_is_clamped_to_the_joint_limits_like_the_shipped_controller(walker):
    from virturoid.services.motion_recorder import record_program_clip, replay_targets
    gene, program = walker
    meta, arrays, _ = record_program_clip(gene, program, steps=200)
    wild = arrays["targets"] + 50.0                               # far outside every joint's range
    _, rarrays, _ = replay_targets(gene, meta, wild)
    hi = np.asarray([lim[1] for lim in meta.position_limits])
    assert np.allclose(rarrays["targets"], np.broadcast_to(hi, rarrays["targets"].shape))
