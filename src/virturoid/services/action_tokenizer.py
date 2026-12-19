"""Action tokenizers for the joint-token action model (Phase 1 of docs/joint_token_action_model_plan.md).

Every tokenizer here works on ONE joint's target stream at a time: a 1-D series of PD position targets, normalised
to [-1, 1] over the joint's own position range. That matches the model the plan describes, one token stream per
joint, so the same tokenizer serves a 6-joint arm and an 18-joint hexapod without knowing either.

Four families, after the published ones:

* ``BinTokenizer``: one token per control tick, uniform bins (RT-2 / OpenVLA style).
* ``DctTopKTokenizer``: a chunk of ticks, its low-frequency DCT coefficients, each binned. Fixed length per chunk.
* ``DctBpeTokenizer``: a chunk, all its DCT coefficients rounded to integers, compressed with BPE (FAST style).
* ``DeltaBpeTokenizer``: each tick quantized against the DECODER's previous reconstruction, so error never
  accumulates (the streaming idea behind ActionCodec), with BPE over the residual symbols.
* ``RvqTokenizer``: a chunk as one vector, residual vector quantization with k-means codebooks.

Fixed-length tokenizers give every joint the same number of tokens per chunk, so a model can predict all joints in
one parallel pass. Variable-length ones (the two BPE families) need a delimiter per chunk and decode
autoregressively; their token counts here include that delimiter.

BPE uses the HuggingFace ``tokenizers`` package, imported only when a BPE tokenizer is fitted.
"""

from __future__ import annotations

import math

import numpy as np

#: First code point for integer symbols handed to BPE. CJK Unified Ideographs: tens of thousands of printable,
#: non-whitespace characters, so no symbol collides with anything a pre-tokenizer would split on.
_SYMBOL_BASE = 0x4E00


# ---------------------------------------------------------------------------------------------- normalisation
def joint_scale(position_limits, default_pose) -> tuple[np.ndarray, np.ndarray]:
    """``(mid, half)`` per joint, so ``u = (target - mid) / half`` spans [-1, 1] over the joint's range.

    The crawl controller clamps every target to the joint's limits, so for a limited joint [-1, 1] covers every
    target it can issue. A joint with no usable range (unlimited, or wider than a half-turn either side) is
    scaled by pi around its rest pose instead."""
    lim = np.asarray(position_limits, dtype=float).reshape(-1, 2)
    lo, hi = lim[:, 0], lim[:, 1]
    with np.errstate(invalid="ignore"):                # an unlimited joint is (-inf, inf): handled below
        mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    bad = ~np.isfinite(half) | (half <= 1e-9) | (half > math.pi)
    default = np.asarray(default_pose, dtype=float).reshape(-1)
    return np.where(bad, default, mid), np.where(bad, math.pi, half)


def normalize(targets, mid, half) -> np.ndarray:
    return np.clip((np.asarray(targets, dtype=float) - mid) / half, -1.0, 1.0)


def denormalize(u, mid, half) -> np.ndarray:
    return np.asarray(mid) + np.asarray(half) * np.asarray(u, dtype=float)


def dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II as an ``(n, n)`` matrix: ``c = D @ x`` and ``x = D.T @ c``."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    d = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    d[0] /= math.sqrt(2.0)
    return d


def _chunks(u: np.ndarray, h: int) -> np.ndarray:
    """``(T,)`` -> ``(ceil(T/h), h)``, padding the last chunk with its final value."""
    u = np.asarray(u, dtype=float).reshape(-1)
    m = max(1, math.ceil(len(u) / h))
    pad = m * h - len(u)
    if pad:
        u = np.concatenate([u, np.full(pad, u[-1] if len(u) else 0.0)])
    return u.reshape(m, h)


# ---------------------------------------------------------------------------------------------- base class
class ActionTokenizer:
    name = "base"
    fixed_length = True

    def fit(self, series) -> "ActionTokenizer":
        """``series``: an iterable of 1-D normalised target streams (one per joint per clip)."""
        return self

    def encode(self, u) -> list[int]:
        raise NotImplementedError

    def decode(self, tokens, length: int) -> np.ndarray:
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def label(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in self.params().items())
        return f"{self.name}({p})"


# ---------------------------------------------------------------------------------------------- binning
class BinTokenizer(ActionTokenizer):
    name = "bin"

    def __init__(self, n_bins: int = 256):
        self.n_bins = int(n_bins)

    def encode(self, u) -> list[int]:
        u = np.asarray(u, dtype=float).reshape(-1)
        return np.clip(np.floor((u + 1.0) / 2.0 * self.n_bins), 0, self.n_bins - 1).astype(int).tolist()

    def decode(self, tokens, length: int) -> np.ndarray:
        t = np.asarray(list(tokens)[:length], dtype=float)
        out = -1.0 + (t + 0.5) * 2.0 / self.n_bins
        if len(out) < length:
            out = np.concatenate([out, np.full(length - len(out), out[-1] if len(out) else 0.0)])
        return out

    @property
    def vocab_size(self) -> int:
        return self.n_bins

    def params(self) -> dict:
        return {"n_bins": self.n_bins}


# ---------------------------------------------------------------------------------------------- DCT, top-K, binned
class DctTopKTokenizer(ActionTokenizer):
    """Each chunk of ``chunk`` ticks keeps its ``keep`` lowest DCT coefficients, each binned over the range seen in
    training. ``keep`` tokens per chunk, always."""
    name = "dct_topk"

    def __init__(self, chunk: int = 10, keep: int = 4, n_bins: int = 256):
        self.chunk, self.keep, self.n_bins = int(chunk), int(keep), int(n_bins)
        self._d = dct_matrix(self.chunk)
        bound = math.sqrt(self.chunk)                    # |c_k| <= sqrt(chunk) for |u| <= 1 (orthonormal DCT)
        self.lo = np.full(self.keep, -bound)
        self.hi = np.full(self.keep, bound)

    def _coef(self, u) -> np.ndarray:
        return _chunks(u, self.chunk) @ self._d.T          # (M, chunk)

    def fit(self, series) -> "DctTopKTokenizer":
        c = np.concatenate([self._coef(s)[:, :self.keep] for s in series], axis=0)
        span = np.maximum(c.max(axis=0) - c.min(axis=0), 1e-6)
        self.lo = c.min(axis=0) - 0.02 * span
        self.hi = c.max(axis=0) + 0.02 * span
        return self

    def encode(self, u) -> list[int]:
        c = self._coef(u)[:, :self.keep]
        b = np.floor((c - self.lo) / (self.hi - self.lo) * self.n_bins)
        return np.clip(b, 0, self.n_bins - 1).astype(int).reshape(-1).tolist()

    def decode(self, tokens, length: int) -> np.ndarray:
        m = max(1, math.ceil(length / self.chunk))
        t = np.asarray(list(tokens), dtype=float)
        t = np.resize(t, m * self.keep) if len(t) else np.zeros(m * self.keep)
        b = t.reshape(m, self.keep)
        c = np.zeros((m, self.chunk))
        c[:, :self.keep] = self.lo + (b + 0.5) / self.n_bins * (self.hi - self.lo)
        return (c @ self._d).reshape(-1)[:length]

    @property
    def vocab_size(self) -> int:
        return self.n_bins

    def params(self) -> dict:
        return {"chunk": self.chunk, "keep": self.keep, "n_bins": self.n_bins}


# ---------------------------------------------------------------------------------------------- BPE helpers
class _Bpe:
    """BPE over chunks of small integers. Each chunk is one word; words never merge across a chunk boundary."""

    def __init__(self, lo: int, hi: int, vocab: int):
        self.lo, self.hi, self.vocab = int(lo), int(hi), int(vocab)
        self.tok = None

    def _word(self, ints) -> str:
        return "".join(chr(_SYMBOL_BASE + int(v) - self.lo) for v in ints)

    def fit(self, words_ints) -> None:
        from tokenizers import Tokenizer, models, trainers
        alphabet = [chr(_SYMBOL_BASE + i) for i in range(self.hi - self.lo + 1)]
        self.tok = Tokenizer(models.BPE())
        trainer = trainers.BpeTrainer(vocab_size=max(self.vocab, len(alphabet)), min_frequency=2,
                                      show_progress=False, initial_alphabet=alphabet, special_tokens=[])
        self.tok.train_from_iterator([self._word(w) for w in words_ints], trainer=trainer)

    def encode(self, words_ints) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch([self._word(w) for w in words_ints],
                                                     add_special_tokens=False)]

    def decode_word(self, ids) -> list[int]:
        s = "".join(self.tok.id_to_token(int(i)) or "" for i in ids)
        return [ord(ch) - _SYMBOL_BASE + self.lo for ch in s]

    @property
    def size(self) -> int:
        return int(self.tok.get_vocab_size())


def _split_on(tokens, delim: int) -> list[list[int]]:
    words, cur = [], []
    for t in tokens:
        if int(t) == delim:
            words.append(cur)
            cur = []
        else:
            cur.append(int(t))
    if cur:
        words.append(cur)
    return words


def _fit_word(ints, n: int) -> list[int]:
    ints = list(ints)[:n]
    return ints + [0] * (n - len(ints))


# ---------------------------------------------------------------------------------------------- DCT + BPE (FAST-like)
class DctBpeTokenizer(ActionTokenizer):
    """FAST-style: every chunk's DCT coefficients, scaled and rounded to integers, low frequency first, then BPE.
    One delimiter token closes each chunk."""
    name = "dct_bpe"
    fixed_length = False

    def __init__(self, chunk: int = 10, scale: float = 10.0, vocab: int = 1024):
        self.chunk, self.scale, self.vocab = int(chunk), float(scale), int(vocab)
        self._d = dct_matrix(self.chunk)
        self.q = int(math.ceil(math.sqrt(self.chunk) * self.scale)) + 1
        self._bpe = _Bpe(-self.q, self.q, self.vocab)

    def _ints(self, u) -> np.ndarray:
        c = _chunks(u, self.chunk) @ self._d.T
        return np.clip(np.round(c * self.scale), -self.q, self.q).astype(int)

    def fit(self, series) -> "DctBpeTokenizer":
        words = [w for s in series for w in self._ints(s)]
        self._bpe.fit(words)
        return self

    @property
    def delimiter(self) -> int:
        return self._bpe.size

    def encode(self, u) -> list[int]:
        out = []
        for ids in self._bpe.encode(list(self._ints(u))):
            out.extend(ids)
            out.append(self.delimiter)
        return out

    def decode(self, tokens, length: int) -> np.ndarray:
        m = max(1, math.ceil(length / self.chunk))
        words = _split_on(tokens, self.delimiter)[:m]
        words += [[]] * (m - len(words))
        c = np.asarray([_fit_word(self._bpe.decode_word(w), self.chunk) for w in words], dtype=float) / self.scale
        return (c @ self._d).reshape(-1)[:length]

    @property
    def vocab_size(self) -> int:
        return self._bpe.size + 1

    def params(self) -> dict:
        return {"chunk": self.chunk, "scale": self.scale, "vocab": self.vocab}


# ---------------------------------------------------------------------------------------------- streaming delta + BPE
class DeltaBpeTokenizer(ActionTokenizer):
    """Each tick is coded as an integer step from the DECODER's last reconstruction, not from the true previous
    target, so the reconstruction error stays under ``step / 2`` for the whole stream instead of accumulating.
    The step symbols are grouped into chunks and compressed with BPE; one delimiter closes each chunk."""
    name = "delta_bpe"
    fixed_length = False

    def __init__(self, step: float = 2.0 / 256, chunk: int = 10, vocab: int = 1024):
        self.step, self.chunk, self.vocab = float(step), int(chunk), int(vocab)
        self.e = int(math.ceil(2.0 / self.step))         # largest jump [-1, 1] can ask for, so nothing is clipped
        self._bpe = _Bpe(-self.e, self.e, self.vocab)

    def _symbols(self, u) -> list[int]:
        xhat, out = 0.0, []
        for v in np.asarray(u, dtype=float).reshape(-1):
            k = max(-self.e, min(self.e, int(round((float(v) - xhat) / self.step))))
            xhat += k * self.step
            out.append(k)
        return out

    def _words(self, syms) -> list[list[int]]:
        return [syms[i:i + self.chunk] for i in range(0, len(syms), self.chunk)] or [[]]

    def fit(self, series) -> "DeltaBpeTokenizer":
        words = [w for s in series for w in self._words(self._symbols(s))]
        self._bpe.fit(words)
        return self

    @property
    def delimiter(self) -> int:
        return self._bpe.size

    def encode(self, u) -> list[int]:
        out = []
        for ids in self._bpe.encode(self._words(self._symbols(u))):
            out.extend(ids)
            out.append(self.delimiter)
        return out

    def decode(self, tokens, length: int) -> np.ndarray:
        syms = []
        for w in _split_on(tokens, self.delimiter):
            syms.extend(self._bpe.decode_word(w))
        syms = (syms + [0] * length)[:length]
        xhat, out = 0.0, np.empty(length)
        for i, k in enumerate(syms):
            xhat += k * self.step
            out[i] = xhat
        return out

    @property
    def vocab_size(self) -> int:
        return self._bpe.size + 1

    def params(self) -> dict:
        return {"step": round(self.step, 6), "chunk": self.chunk, "vocab": self.vocab}


# ---------------------------------------------------------------------------------------------- residual VQ
def kmeans(x: np.ndarray, k: int, *, iters: int = 25, seed: int = 0, sample: int = 20000) -> np.ndarray:
    """Plain Lloyd k-means with k-means++ seeding, deterministic for a seed. Returns ``(k, dim)`` centres."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) > sample:
        x = x[rng.choice(len(x), sample, replace=False)]
    k = min(int(k), len(x))
    centres = np.empty((k, x.shape[1]))
    centres[0] = x[rng.integers(len(x))]
    d2 = np.sum((x - centres[0]) ** 2, axis=1)
    for i in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        centres[i] = x[rng.choice(len(x), p=p)]
        d2 = np.minimum(d2, np.sum((x - centres[i]) ** 2, axis=1))
    for _ in range(int(iters)):
        a = _nearest(x, centres)
        for j in range(k):
            members = x[a == j]
            centres[j] = members.mean(axis=0) if len(members) else x[rng.integers(len(x))]
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    d = (x * x).sum(axis=1)[:, None] - 2.0 * x @ centres.T + (centres * centres).sum(axis=1)[None, :]
    return np.argmin(d, axis=1)


class RvqTokenizer(ActionTokenizer):
    """A chunk of ``chunk`` ticks as one vector, coded by ``stages`` k-means codebooks in turn, each on what the
    previous ones left. ``stages`` tokens per chunk, always; stage ``s`` uses ids ``[s*codebook, (s+1)*codebook)``."""
    name = "rvq"

    def __init__(self, chunk: int = 10, stages: int = 2, codebook: int = 256, seed: int = 0):
        self.chunk, self.stages, self.codebook, self.seed = int(chunk), int(stages), int(codebook), int(seed)
        self.books: list[np.ndarray] = []

    def fit(self, series) -> "RvqTokenizer":
        x = np.concatenate([_chunks(s, self.chunk) for s in series], axis=0)
        self.books = []
        for s in range(self.stages):
            c = kmeans(x, self.codebook, seed=self.seed + s)
            self.books.append(c)
            x = x - c[_nearest(x, c)]
        return self

    def encode(self, u) -> list[int]:
        x = _chunks(u, self.chunk)
        ids = np.empty((len(x), self.stages), dtype=int)
        for s, c in enumerate(self.books):
            a = _nearest(x, c)
            ids[:, s] = a + s * self.codebook
            x = x - c[a]
        return ids.reshape(-1).tolist()

    def decode(self, tokens, length: int) -> np.ndarray:
        m = max(1, math.ceil(length / self.chunk))
        t = np.asarray(list(tokens), dtype=int)
        t = np.resize(t, m * self.stages) if len(t) else np.zeros(m * self.stages, dtype=int)
        t = t.reshape(m, self.stages)
        out = np.zeros((m, self.chunk))
        for s, c in enumerate(self.books):
            out += c[np.clip(t[:, s] - s * self.codebook, 0, len(c) - 1)]
        return out.reshape(-1)[:length]

    @property
    def vocab_size(self) -> int:
        return self.stages * self.codebook

    def params(self) -> dict:
        return {"chunk": self.chunk, "stages": self.stages, "codebook": self.codebook}


# ---------------------------------------------------------------------------------------------- whole clips
def encode_clip(tok: ActionTokenizer, u) -> list[list[int]]:
    """``u``: ``(T, N)`` normalised targets. One token list per joint."""
    u = np.asarray(u, dtype=float)
    return [tok.encode(u[:, j]) for j in range(u.shape[1])]


def decode_clip(tok: ActionTokenizer, tokens_per_joint, length: int) -> np.ndarray:
    return np.stack([tok.decode(t, length) for t in tokens_per_joint], axis=1)


def default_tokenizers() -> list[ActionTokenizer]:
    """The bake-off line-up. Parameters are the published defaults where one exists (256 bins; FAST's scale 10 and
    1024-entry BPE vocabulary), a 0.2 s chunk (10 ticks at 50 Hz) to match the plan's re-plan period, and
    a step for the delta coder equal to one 256-bin width so its error bound matches binning's."""
    return [BinTokenizer(256), DctTopKTokenizer(chunk=10, keep=4, n_bins=256),
            DctTopKTokenizer(chunk=10, keep=3, n_bins=256), DctBpeTokenizer(chunk=10, scale=10.0, vocab=1024),
            DeltaBpeTokenizer(step=2.0 / 256, chunk=10, vocab=1024), RvqTokenizer(chunk=10, stages=2, codebook=256)]
