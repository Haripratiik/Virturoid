"""The MOTION VECTOR DATABASE and imagination over it.

  entry      one known motion: which frozen policy, the command (gait, four knobs, leg), the body, its measured
             motion vector (motion_vec.KEYS) and its words (motion_bands.caption: the meanings it satisfies)
  search     by meaning: the entries whose motion is nearest a target region (shortfall per key, in each key's
             own scale); by words alone: the entry whose caption's sentence vector is nearest the command's
  imagine    per policy, a Gaussian process (linear + RBF + noise) from command and body to the whole motion vector,
             fitted on that policy's practice only. From a known entry it proposes the smallest command change it is
             confident moves the motion into the target region on THIS body; a miss on the body conditions the next.
"""
import os

import numpy as np

from motion_bands import p_region, shortfall
from motion_vec import KEYS, as_array

GAITS = ("trot", "pace", "bound", "walk", "pronk", "bend")
# VDB_KNOBS5=1: five knobs, speed down to -0.5 (backing up) and a yaw rate (rad/s, + = left, for a policy with the yaw
# input); each skill's imagination keeps to the box its own practice covered (Imagination.lo/hi). Unset: as before.
KNOBS5 = os.environ.get("VDB_KNOBS5") == "1"
KNOB_NAMES = ("v", "f", "duty", "swing") + (("yaw",) if KNOBS5 else ())
BOX = {"v": (-0.5 if KNOBS5 else 0.0, 1.0), "f": (0.5, 5.0), "duty": (0.2, 0.9), "swing": (0.05, 0.40), "yaw": (-1.0, 1.0)}
LO = np.asarray([BOX[k][0] for k in KNOB_NAMES])
HI = np.asarray([BOX[k][1] for k in KNOB_NAMES])
D = len(KNOB_NAMES)
BINARY = np.asarray([k in ("credible", "credible_any") or k.startswith("pattern_") for k in KEYS])
MOVE_GAIT_COST, MOVE_LEG_COST = 0.3, 0.3


def to_x(k):
    k = list(k) + [0.0] * (D - len(k))                  # a 4-knob command has yaw 0
    return (np.asarray(k, float) - LO) / (HI - LO)


def from_x(x):
    return LO + np.clip(x, 0.0, 1.0) * (HI - LO)


def feats(gait, x, leg, desc):
    g = np.zeros(len(GAITS))
    g[GAITS.index(gait)] = 1.0
    lg = np.zeros(4)
    if gait == "bend" and leg is not None:
        lg[int(leg)] = 1.0
    return np.concatenate([g, np.asarray(x, float), lg, np.asarray(desc, float)])


NCMD = len(GAITS) + D + 4


class Imagination:
    LOCAL = 400
    FIT = 300
    PCS = 8

    def __init__(self, rows, seed=0):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, DotProduct, WhiteKernel
        X = np.asarray([feats(r["gait"], to_x(r["knobs"]), r["leg"], r["desc"]) for r in rows])
        Y = np.asarray([as_array(r["motion"]) for r in rows])
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.xm[:NCMD], self.xs[:NCMD] = 0.0, 1.0
        self.X, self.Y = (X - self.xm) / self.xs, Y
        self.ym = Y.mean(0)
        self.ys = np.where(BINARY, 0.5, Y.std(0) + 1e-6)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), min(len(X), self.FIT), replace=False)
        k = (ConstantKernel(0.1, (1e-4, 1e2)) * DotProduct(1.0, (1e-3, 1e2))
             + ConstantKernel(1.0, (1e-3, 1e2)) * RBF(np.full(X.shape[1], 1.0), (0.3, 1e2)) + WhiteKernel(0.1, (1e-2, 1.0)))
        # the kernel's settings are fitted on the vector's PCA directions (the 8 strongest, each scaled to unit
        # variance): fitting them on all 65 outputs costs ~65/8 times more per step for nearly the same settings.
        # Prediction then uses that kernel on every output.
        Yn = (Y[idx] - self.ym) / self.ys
        _, _, Vt = np.linalg.svd(Yn - Yn.mean(0), full_matrices=False)
        Z = Yn @ Vt[:self.PCS].T
        Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
        gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0, random_state=seed)
        gp.fit(self.X[idx], Z)
        self.kernel = gp.kernel_
        self.n = len(rows)
        Xk = np.asarray([to_x(r["knobs"]) for r in rows])
        self.lo, self.hi = Xk.min(0), Xk.max(0)                # the command box this skill's practice covered

    def condition(self, gait0, x0, leg0, extra_X=(), extra_Y=()):
        from sklearn.gaussian_process import GaussianProcessRegressor
        cmd0 = feats(gait0, x0, leg0, np.zeros(self.X.shape[1] - NCMD))[:NCMD]
        dist = np.linalg.norm(self.X[:, :NCMD] - cmd0, axis=1)
        idx = np.argsort(dist)[:self.LOCAL]
        Xc, Yc = self.X[idx], self.Y[idx]
        if len(extra_X):
            Xc = np.concatenate([Xc, (np.asarray(extra_X) - self.xm) / self.xs])
            Yc = np.concatenate([Yc, np.asarray(extra_Y)])
        gp = GaussianProcessRegressor(self.kernel, optimizer=None, normalize_y=False).fit(Xc, (Yc - self.ym) / self.ys)

        def predict(F):
            mu, sd = gp.predict((np.asarray(F) - self.xm) / self.xs, return_std=True)
            sd = sd if sd.ndim == 2 else np.repeat(sd[:, None], mu.shape[1], 1)
            return mu * self.ys + self.ym, sd * self.ys
        return predict


def imagine(predict, reg, gait0, x0, leg0, desc, rng, n=1500, move_cost=0.05, gaits=GAITS, lo=None, hi=None):
    """The command most likely to land in ``reg`` (small moves preferred); when nothing reaches 5%, the command whose
    boldest reading comes closest. Returns (gait, x, leg, P, mu, sd). ``lo``/``hi`` (x units, per knob) keep the
    candidates inside the box the skill's practice covered (a knob it never varied stays where it was)."""
    cands = []
    xv0 = float(to_x([0.0])[0])                          # speed 0 (a bend does not travel)
    for g in gaits:
        legs = range(4) if g == "bend" else [None]
        for lg in legs:
            same = g == gait0 and (lg == leg0 or g != "bend")
            m = n if same else n // 4
            local = np.clip(x0 + rng.normal(0, 0.15, (m // 2, D)), 0, 1)
            wide = rng.uniform(0, 1, (m - m // 2, D))
            if lo is not None:
                local = np.clip(local, lo, hi)
                wide = lo + (hi - lo) * wide
            if g == "bend":
                local[:, 0] = wide[:, 0] = xv0
                if D > 4:
                    local[:, 4] = wide[:, 4] = float(to_x([0.0] * 4 + [0.0])[4])
            xs = np.concatenate([[x0] if same else np.zeros((0, D)), local, wide])
            cands += [(g, x, lg) for x in xs]
    F = np.stack([feats(g, x, lg, desc) for g, x, lg in cands])
    mu, sd = predict(F)
    P = p_region(reg, mu, sd)
    X = np.asarray([x for _, x, _ in cands])
    move = (np.linalg.norm(X - x0, axis=1) + MOVE_GAIT_COST * np.asarray([g != gait0 for g, _, _ in cands])
            + MOVE_LEG_COST * np.asarray([g == "bend" and lg != leg0 for g, _, lg in cands]))
    if P.max() >= 0.05:
        i = int(np.argmax(P - move_cost * move))
    else:
        i = int(np.argmin(shortfall(reg, mu, sd, bold=1.0) + move_cost * move))
    g, x, lg = cands[i]
    return g, x, lg, float(P[i]), mu[i], sd[i]


class MotionDB:
    def __init__(self, rows):
        self.rows = rows
        self.M = np.asarray([as_array(r["motion"]) for r in rows])
        self._T = None

    def add(self, row):
        self.rows.append(row)
        self.M = np.vstack([self.M, as_array(row["motion"])[None]])
        self._T = None

    def nearest(self, reg, k=3, distinct_policy=True):
        """Entries nearest the region, a credible or still motion first among equals; one per policy if asked."""
        sf = shortfall(reg, self.M) - 0.01 * self.M[:, KEYS.index("credible")]
        out, seen = [], set()
        for i in np.argsort(sf):
            p = self.rows[i]["policy"]
            if distinct_policy and p in seen:
                continue
            seen.add(p)
            out.append((int(i), float(sf[i])))
            if len(out) >= k:
                break
        return out

    def text_nearest(self, text):
        """Pure words route: the entry whose caption reads most like the command (sentence vectors)."""
        from motion_bands import caption_text
        from text_vec import encode
        if self._T is None:
            self._T = encode([caption_text(r["motion"]) for r in self.rows])
        q = encode([text])[0]
        return int(np.argmax(self._T @ q))
