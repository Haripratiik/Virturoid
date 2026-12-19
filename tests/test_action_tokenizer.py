"""Phase 1 of the joint-token action model: the action tokenizers and the bake-off that scores them.

Each tokenizer is held to the error bound its construction promises, on signals shaped like gait targets, and to
decoding whatever a model might emit (too few tokens, too many, garbage) into a series of the right length.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from virturoid.services import action_tokenizer as AT
from virturoid.services.tokenizer_bakeoff import split_bodies


def _gaits(n: int, seed: int, t: int = 300) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        f, a, ph = rng.uniform(0.8, 3.0), rng.uniform(0.2, 0.9), rng.uniform(0, 2 * math.pi)
        s = a * np.cos(2 * math.pi * f * np.arange(t) / 50.0 + ph) + 0.05 * np.cumsum(rng.normal(size=t)) / 10
        out.append(np.clip(s, -1.0, 1.0))
    return out


TRAIN, TEST = _gaits(200, 0), _gaits(12, 1)


def test_the_dct_matrix_is_orthonormal():
    d = AT.dct_matrix(10)
    assert np.allclose(d @ d.T, np.eye(10))


def test_joint_scale_maps_a_joints_range_onto_minus_one_to_one():
    mid, half = AT.joint_scale([[-0.5, 1.5], [-np.inf, np.inf], [0.2, 0.2]], [0.1, 0.3, 0.2])
    u = AT.normalize([[-0.5, 0.3, 0.2], [1.5, 0.3, 0.2]], mid, half)
    assert np.allclose(u[:, 0], [-1.0, 1.0])
    assert half[1] == pytest.approx(math.pi) and mid[1] == pytest.approx(0.3)   # unlimited: pi around rest
    assert half[2] == pytest.approx(math.pi)                                    # zero range: same rule
    assert np.allclose(AT.denormalize(u, mid, half)[:, 0], [-0.5, 1.5])


def test_binning_error_never_exceeds_half_a_bin():
    tok = AT.BinTokenizer(256)
    for s in TEST:
        assert np.max(np.abs(tok.decode(tok.encode(s), len(s)) - s)) <= 1.0 / 256 + 1e-12


def test_the_streaming_delta_coder_does_not_accumulate_error():
    pytest.importorskip("tokenizers")
    tok = AT.DeltaBpeTokenizer(step=2.0 / 256, chunk=10, vocab=512).fit(TRAIN)
    for s in TEST:
        back = tok.decode(tok.encode(s), len(s))
        # the bound holds at the END of the stream as well as the start: error is against the decoder's own state
        assert np.max(np.abs(back - s)) <= 1.0 / 256 + 1e-9


def test_dct_keeping_every_coefficient_is_only_binning_error():
    tok = AT.DctTopKTokenizer(chunk=10, keep=10, n_bins=4096).fit(TRAIN)
    for s in TEST:
        assert np.max(np.abs(tok.decode(tok.encode(s), len(s)) - s)) < 0.01


def test_fewer_dct_coefficients_cost_accuracy_and_save_tokens():
    full = AT.DctTopKTokenizer(chunk=10, keep=6).fit(TRAIN)
    few = AT.DctTopKTokenizer(chunk=10, keep=2).fit(TRAIN)
    err = lambda tok: np.mean([np.sqrt(np.mean((tok.decode(tok.encode(s), len(s)) - s) ** 2)) for s in TEST])  # noqa: E731
    assert err(few) > err(full)
    assert len(few.encode(TEST[0])) < len(full.encode(TEST[0]))


def test_fast_style_bpe_compresses_and_round_trips():
    pytest.importorskip("tokenizers")
    tok = AT.DctBpeTokenizer(chunk=10, scale=10.0, vocab=512).fit(TRAIN)
    s = TEST[0]
    ids = tok.encode(s)
    n_chunks = math.ceil(len(s) / 10)
    assert ids.count(tok.delimiter) == n_chunks
    assert len(ids) < 10 * n_chunks                 # fewer tokens than one per coefficient
    back = tok.decode(ids, len(s))
    # rounding each orthonormal coefficient to 1/scale bounds the per-sample error by sqrt(chunk) * 0.5 / scale
    assert np.max(np.abs(back - s)) <= math.sqrt(10) * 0.5 / 10.0 + 1e-9
    assert tok.encode(s) == ids                     # deterministic


def test_rvq_tokens_have_a_fixed_count_and_their_own_ids_per_stage():
    tok = AT.RvqTokenizer(chunk=10, stages=2, codebook=32).fit(TRAIN)
    ids = tok.encode(TEST[0])
    assert len(ids) == 2 * math.ceil(len(TEST[0]) / 10)
    assert all(i < 32 for i in ids[0::2]) and all(32 <= i < 64 for i in ids[1::2])
    single = AT.RvqTokenizer(chunk=10, stages=1, codebook=32).fit(TRAIN)
    one = np.sqrt(np.mean((single.decode(single.encode(TEST[0]), 300) - TEST[0]) ** 2))
    two = np.sqrt(np.mean((tok.decode(ids, 300) - TEST[0]) ** 2))
    assert two < one                                # the second stage codes what the first left


@pytest.mark.parametrize("make", [
    lambda: AT.BinTokenizer(256),
    lambda: AT.DctTopKTokenizer(chunk=10, keep=4),
    lambda: AT.RvqTokenizer(chunk=10, stages=2, codebook=16),
    lambda: AT.DctBpeTokenizer(chunk=10, vocab=300),
    lambda: AT.DeltaBpeTokenizer(chunk=10, vocab=600),
])
def test_any_token_sequence_decodes_to_the_requested_length(make):
    tok = make()
    if "Bpe" in type(tok).__name__:
        pytest.importorskip("tokenizers")
    tok.fit(TRAIN)
    good = tok.encode(TEST[0])
    for tokens in (good, good[:3], good + good, [], [0] * 7):
        out = tok.decode(tokens, 300)
        assert out.shape == (300,) and np.all(np.isfinite(out))


def test_the_body_split_is_disjoint_deterministic_and_never_empty():
    ids = [f"body_{i}" for i in range(13)]
    train, held = split_bodies(ids, held_out_frac=0.25, seed=0)
    assert set(train).isdisjoint(held) and set(train) | set(held) == set(ids)
    assert len(held) == 3 and split_bodies(ids, held_out_frac=0.25, seed=0) == (train, held)
    assert split_bodies(ids, held_out_frac=0.25, seed=1) != (train, held)
    assert split_bodies(["a", "b"], held_out_frac=0.01)[1] and split_bodies(["a", "b"], held_out_frac=0.99)[0]
    with pytest.raises(ValueError):
        split_bodies(["only"])


@pytest.mark.slow
def test_an_exact_round_trip_keeps_every_walk_in_physics(tmp_path):
    """The bake-off's replay check, end to end on two real bodies: with no quantization at all, every held-out
    CREDIBLE clip must still be CREDIBLE and travel exactly as far. If this fails, the harness is broken, not the
    tokenizer."""
    pytest.importorskip("mujoco")
    from virturoid.services.morph_policy import extract_crawl_gait_params
    from virturoid.services.morphology_composer import compose_robot
    from virturoid.services.motion_recorder import body_fingerprint, record_program_clip
    from virturoid.services.tokenizer_bakeoff import _Exact, evaluate, summarize
    from virturoid.services.trajectory_store import TrajectoryStore
    store = TrajectoryStore(tmp_path / "traj")
    metas = []
    for prompt in ("a simple four-legged walking robot", "a six-legged hexapod robot"):
        gene = compose_robot(prompt, llm=None, ensure_walkable=True)
        plan = extract_crawl_gait_params(gene)
        if not plan:
            continue
        bid = body_fingerprint(gene)
        store.add_body(bid, gene, label=prompt)
        meta, arrays, _ = record_program_clip(gene, {"control_frequency_hz": 50.0, **plan}, steps=1200,
                                              body_id=bid, body_label=prompt)
        store.add(meta, arrays)
        metas.append(meta)
    if not any(m.credible for m in metas):
        pytest.skip("neither body walks under its crawl program")
    rows = evaluate(_Exact(), store, metas, replay=True)
    score = summarize(_Exact(), rows)
    assert score.credible_kept == score.n_credible
    assert all(r["forward_after"] == r["forward_before"] and r["verdict_after"] == r["verdict_before"]
               for r in rows)
