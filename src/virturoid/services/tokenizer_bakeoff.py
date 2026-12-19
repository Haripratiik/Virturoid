"""The Phase 1 tokenizer bake-off: fit each action tokenizer on some bodies, score it on bodies it never saw.

Three measures per tokenizer, all on held-out bodies:

* tokens per joint-second, the sequence-length cost a model pays;
* reconstruction error on the targets, in radians;
* whether the decoded targets still walk the body. Each held-out clip's targets are encoded, decoded, and replayed
  through the export harness (``motion_recorder.replay_targets``). A clip that was a CREDIBLE WALK before must
  still be one after. Radians are a proxy; the verdict is what the plan gates on.

Splits are by BODY, never by clip: variants of one body share a gait family, so a clip-level split would score a
tokenizer on motions it has effectively seen. With ``folds`` > 1 every body is held out exactly once and each
tokenizer is fitted afresh per fold, so every clip in the store is scored by a tokenizer that never saw its body.

Two reference rows sit beside the tokenizers. ``exact`` replays the original targets and must keep every walk; if
it does not, the harness is broken. ``jitter`` adds Gaussian noise far smaller than any tokenizer's error: it
measures how often a perturbation that small flips a verdict on its own, because a rollout near a verdict
threshold is chaotic and no tokenizer can be held to a stricter standard than that floor.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import time

import numpy as np

from virturoid.schemas.motion_tokens import TokenizerScore
from virturoid.services.action_tokenizer import (ActionTokenizer, decode_clip, default_tokenizers, denormalize,
                                                 encode_clip, joint_scale, normalize)

#: The plan's gate: at least this share of held-out CREDIBLE clips must stay CREDIBLE after a token round trip.
KEEP_GATE = 0.95


def _rank(body_ids, seed: int) -> list[str]:
    return sorted(set(body_ids), key=lambda b: hashlib.sha256(f"{seed}:{b}".encode()).hexdigest())


def split_bodies(body_ids, *, held_out_frac: float = 0.25, seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministic body-level split. Returns ``(train, held_out)``, neither empty."""
    ids = sorted(set(body_ids))
    if len(ids) < 2:
        raise ValueError("a held-out split needs at least two bodies")
    k = min(len(ids) - 1, max(1, round(held_out_frac * len(ids))))
    held = sorted(_rank(ids, seed)[:k])
    return sorted(set(ids) - set(held)), held


def fold_bodies(body_ids, *, folds: int = 4, seed: int = 0) -> list[list[str]]:
    """``folds`` disjoint held-out sets covering every body once."""
    ids = _rank(body_ids, seed)
    if len(ids) < 2 or folds < 2:
        raise ValueError("k-fold needs at least two bodies and two folds")
    folds = min(folds, len(ids))
    return [sorted(ids[i::folds]) for i in range(folds)]


def clip_normalized(meta, arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mid, half = joint_scale(meta.position_limits, meta.default_pose)
    return normalize(arrays["targets"], mid, half), mid, half


def fit_tokenizers(tokenizers, store, train_metas) -> list[ActionTokenizer]:
    series = []
    for m in train_metas:
        _, arrays = store.load(m.id)
        u, _, _ = clip_normalized(m, arrays)
        series.extend(u[:, j] for j in range(u.shape[1]))
    for tok in tokenizers:
        tok.fit(series)
    return list(tokenizers)


class _Exact(ActionTokenizer):
    """No quantization at all. Its replay must reproduce every clip exactly, which checks the harness itself."""
    name = "exact"

    def encode(self, u):
        return [float(v) for v in np.asarray(u).reshape(-1)]

    def decode(self, tokens, length):
        return np.asarray(list(tokens)[:length], dtype=float)

    def perturb(self, targets, rng):
        return np.asarray(targets, dtype=float)

    @property
    def vocab_size(self):
        return 1


class _Jitter(_Exact):
    """The original targets plus Gaussian noise of ``sigma_rad``: the verdict-flip floor."""
    name = "jitter"

    def __init__(self, sigma_rad: float = 1e-4):
        self.sigma_rad = float(sigma_rad)

    def perturb(self, targets, rng):
        t = np.asarray(targets, dtype=float)
        return t + rng.normal(0.0, self.sigma_rad, size=t.shape)

    def params(self):
        return {"sigma_rad": self.sigma_rad}


def evaluate(tok: ActionTokenizer, store, test_metas, *, replay: bool = True, genes: dict | None = None,
             seed: int = 0) -> list[dict]:
    """One row per clip: reconstruction error, token count, and (with ``replay``) the verdict after a round trip."""
    from virturoid.services.motion_recorder import replay_targets
    genes = {} if genes is None else genes
    rng = np.random.default_rng(seed)
    rows = []
    for m in test_metas:
        _, arrays = store.load(m.id)
        u, mid, half = clip_normalized(m, arrays)
        if isinstance(tok, _Exact):                                 # reference rows: no normalise round trip
            x = tok.perturb(arrays["targets"], rng)
            n_tok = 0
        else:
            toks = encode_clip(tok, u)
            x = denormalize(decode_clip(tok, toks, u.shape[0]), mid, half)
            n_tok = sum(len(t) for t in toks)
        err = x - arrays["targets"]
        row = {"clip": m.id, "body": m.body_id, "label": m.body_label, "verdict_before": m.verdict,
               "forward_before": m.metrics.get("forward"), "sq_err": float(np.sum(err ** 2)),
               "n_vals": int(err.size), "max_abs_rad": float(np.max(np.abs(err))), "tokens": int(n_tok),
               "joint_seconds": u.shape[1] * u.shape[0] / float(m.control_hz)}
        if replay:
            if m.body_id not in genes:
                genes[m.body_id] = store.load_gene(m.body_id)
            rm, _, r = replay_targets(genes[m.body_id], m, x, tag=tok.label())
            row.update({"verdict_after": rm.verdict, "forward_after": r.get("forward")})
        rows.append(row)
    return rows


def summarize(tok: ActionTokenizer, rows: list[dict], *, replay: bool = True) -> TokenizerScore:
    credible = [r for r in rows if str(r["verdict_before"]).startswith("CREDIBLE")]
    kept = [r for r in credible if str(r.get("verdict_after", "")).startswith("CREDIBLE")]
    ratios = [float(r["forward_after"]) / float(r["forward_before"]) for r in credible
              if replay and r.get("forward_before") and float(r["forward_before"]) > 0]
    n_vals = sum(r["n_vals"] for r in rows)
    joint_secs = sum(r["joint_seconds"] for r in rows)
    lost_bodies = sorted({r["label"] for r in credible if r not in kept})
    return TokenizerScore(
        tokenizer=tok.label(), params=tok.params(), vocab_size=int(tok.vocab_size), fixed_length=tok.fixed_length,
        tokens_per_joint_second=round(sum(r["tokens"] for r in rows) / max(joint_secs, 1e-9), 2),
        rmse_rad=round(math.sqrt(sum(r["sq_err"] for r in rows) / max(1, n_vals)), 5),
        max_abs_rad=round(max((r["max_abs_rad"] for r in rows), default=0.0), 5),
        n_clips=len(rows), n_bodies=len({r["body"] for r in rows}), n_credible=len(credible),
        credible_kept=len(kept) if replay else 0,
        forward_ratio_median=round(statistics.median(ratios), 4) if ratios else 0.0,
        notes=([f"lost walks on: {', '.join(lost_bodies)}"] if replay and lost_bodies else []))


def run_bakeoff(store, *, make_tokenizers=default_tokenizers, folds: int = 4, seed: int = 0, replay: bool = True,
                source: str = "program", jitter_rad: float = 1e-4, progress=print) -> dict:
    metas = store.metas(source=source)
    held_sets = fold_bodies({m.body_id for m in metas}, folds=folds, seed=seed)
    genes: dict = {}
    names: list[str] = []
    all_rows: dict[str, list[dict]] = {}
    prototypes: dict[str, ActionTokenizer] = {}
    for i, held in enumerate(held_sets):
        held_set = set(held)
        train = [m for m in metas if m.body_id not in held_set]
        test = [m for m in metas if m.body_id in held_set]
        toks = [_Exact(), _Jitter(jitter_rad)] + list(make_tokenizers())
        t0 = time.time()
        fit_tokenizers(toks, store, train)
        progress(f"fold {i + 1}/{len(held_sets)}: fitted on {len(train)} clips, scoring {len(test)} clips on "
                 f"{len(held)} held-out bodies ({time.time() - t0:.1f}s to fit)")
        for k, tok in enumerate(toks):
            key = tok.label()
            if key not in all_rows:
                names.append(key)
                all_rows[key] = []
                prototypes[key] = tok
            all_rows[key].extend(evaluate(tok, store, test, replay=replay, genes=genes, seed=seed + 1000 * i + k))
    scores = [summarize(prototypes[k], all_rows[k], replay=replay) for k in names]
    for s in scores:
        progress(f"  {s.tokenizer:48s} {s.tokens_per_joint_second:6.1f} tok/joint-s  rmse {s.rmse_rad:.4f} rad  "
                 f"kept {s.credible_kept}/{s.n_credible}")
    credible_bodies = sorted({m.body_label for m in metas if m.credible})
    return {"folds": len(held_sets), "seed": seed, "source": source, "replay": replay, "keep_gate": KEEP_GATE,
            "n_clips": len(metas), "n_bodies": len({m.body_id for m in metas}),
            "n_credible": sum(m.credible for m in metas), "credible_bodies": credible_bodies,
            "held_out_sets": held_sets,
            "scores": [dict(s.__dict__, credible_kept_frac=round(s.credible_kept_frac, 4)) for s in scores],
            "per_clip": all_rows}


def report_markdown(report: dict, *, title: str = "Tokenizer bake-off") -> str:
    lines = [f"# {title}", "",
             f"{report['n_clips']} clips on {report['n_bodies']} bodies, {report['folds']}-fold by body: every clip "
             f"is scored by tokenizers fitted without its body. {report['n_credible']} clips were CREDIBLE WALK "
             f"before tokenizing, on {len(report['credible_bodies'])} bodies. Gate: at least "
             f"{report['keep_gate']:.0%} of them stay CREDIBLE after a token round trip replayed in physics. "
             "`exact` replays the original targets; `jitter` adds noise far below any tokenizer's error, so its "
             "row is the floor no tokenizer can beat.", "",
             "| tokenizer | fixed length | vocab | tokens / joint-s | RMSE (rad) | max err (rad) | credible kept |"
             " median forward ratio |",
             "|---|---|---|---|---|---|---|---|"]
    for s in report["scores"]:
        kept = f"{s['credible_kept']}/{s['n_credible']}" if report["replay"] else "not run"
        if report["replay"] and s["n_credible"]:
            kept += f" ({s['credible_kept_frac']:.0%})"
        tps = "n/a" if s["tokenizer"].startswith(("exact", "jitter")) else f"{s['tokens_per_joint_second']:.1f}"
        lines.append(f"| {s['tokenizer']} | {'yes' if s['fixed_length'] else 'no'} | {s['vocab_size']} | "
                     f"{tps} | {s['rmse_rad']:.4f} | {s['max_abs_rad']:.4f} | {kept} | "
                     f"{s['forward_ratio_median']:.3f} |")
    lost = [(s["tokenizer"], s["notes"][0]) for s in report["scores"] if s.get("notes")]
    if lost:
        lines += ["", "Walks lost, by tokenizer:", ""] + [f"- {t}: {n.split(': ', 1)[1]}" for t, n in lost]
    return "\n".join(lines) + "\n"
