"""The left-right mirror of a policy, folded into its weights. The generated quadrupeds are exactly
bilaterally symmetric (legs at +-y, identical joint axes: abduction about x, hip and knee about y), so reflecting the
world through the trunk's xz-plane maps every motion to a motion: a right turn to a left turn. Under that reflection
a rotation about x (in the mirror plane) changes sign and a rotation about y does not, so abduction angles flip and
hip and knee angles keep their sign; fl swaps with fr and hl with hr.

The observation (legs_core.observe, 71 numbers for a policy with the yaw input):
  0-2 gravity in the trunk frame (vector: y flips)     3-5 0.25 x angular velocity (pseudovector: x and z flip)
  6-8 trunk velocity (vector: y flips)                 9-20, 21-32, 33-44 joint angle, 0.05 x joint speed, last action
  45-48 sin of each leg's clock, 49-52 cos             53-56 each leg's intended contact
  57-60 v, f, duty, swing (unchanged)                  61-69 body description (unchanged)      70 yaw rate (flips)
The action is the 12 joint targets in joint order. Both maps are signed permutations, so the mirrored policy
P_a f(P_o x) is the same network with permuted, sign-flipped first-layer rows, normalizer and last-layer columns.
usage: python mirror_pol.py SRC.npz DST.npz      (writes the mirrored actor and checks it against the definition)"""
import json
import sys

import numpy as np

LEG_SWAP = (1, 0, 3, 2)                       # fl, fr, hl, hr -> fr, fl, hr, hl
JOINT_SIGN = (-1.0, 1.0, 1.0)                 # abduction, hip, knee


def _joint_block():
    perm, sign = [], []
    for leg in range(4):
        for k in range(3):
            perm.append(3 * LEG_SWAP[leg] + k)
            sign.append(JOINT_SIGN[k])
    return perm, sign


def maps(obs_dim=71):
    """(obs perm, obs sign, act perm, act sign): mirrored x[i] = sign[i] * x[perm[i]]."""
    jp, js = _joint_block()
    perm, sign = [], []

    def add(base, p, s):
        perm.extend(base + q for q in p)
        sign.extend(s)

    add(0, (0, 1, 2), (1.0, -1.0, 1.0))
    add(3, (0, 1, 2), (-1.0, 1.0, -1.0))
    add(6, (0, 1, 2), (1.0, -1.0, 1.0))
    for base in (9, 21, 33):
        add(base, jp, js)
    for base in (45, 49, 53):
        add(base, LEG_SWAP, (1.0,) * 4)
    add(57, range(4), (1.0,) * 4)
    add(61, range(9), (1.0,) * 9)
    assert len(perm) == 70
    if obs_dim > 70:
        add(70, (0,), (-1.0,))
    assert obs_dim == 71, "a prompted policy's extra inputs have no mirror rule here"
    return np.asarray(perm), np.asarray(sign), np.asarray(jp), np.asarray(js)


def mirror_obs(x):
    p, s, _, _ = maps(x.shape[-1])
    return x[..., p] * s


def mirror_act(a):
    _, _, p, s = maps()
    return a[..., p] * s


def mirror_npz(src, dst):
    z = np.load(src, allow_pickle=False)
    op, os_, ap, as_ = maps(len(z["obs_mean"]))
    inv = np.argsort(op)                      # input j feeds mirrored slot inv[j]
    out = {}
    # normalized_i = s_i (x_{p_i} - s_i mean_i) / std_i, so input j = p_i gets mean' = s_i mean_i, var' = var_i,
    # and the first layer's row for input j is s_i times row i.
    out["obs_mean"] = (os_ * z["obs_mean"])[inv].astype(np.float32)
    out["obs_var"] = z["obs_var"][inv].astype(np.float32)
    n = 0
    while f"aW{n}" in z.files:
        n += 1
    for i in range(n):
        W, b = z[f"aW{i}"].astype(np.float64), z[f"ab{i}"].astype(np.float64)
        if i == 0:
            W = (W * os_[:, None])[inv]
        if i == n - 1:
            W, b = W[:, ap] * as_, b[ap] * as_
        out[f"aW{i}"], out[f"ab{i}"] = W.astype(np.float32), b.astype(np.float32)
    if "logstd" in z.files:
        out["logstd"] = z["logstd"][ap]
    meta = json.loads(str(z["meta"]))
    meta["mirrored_from"] = str(src)
    out["meta"] = np.asarray(json.dumps(meta))
    np.savez(dst, **out)
    return dst


def check(src, dst, n=2000, seed=0):
    """The written file against the definition: act(mirror) == mirror_act(act(src, mirror_obs(x)))."""
    from eval_policy import act, load_policy
    a, b = load_policy(src), load_policy(dst)
    rng = np.random.default_rng(seed)
    x = a["mean"] + a["std"] * rng.standard_normal((n, len(a["mean"])))
    want = np.stack([mirror_act(act(a, mirror_obs(xi))) for xi in x])
    got = np.stack([act(b, xi) for xi in x])
    twice = np.stack([mirror_obs(mirror_obs(xi)) for xi in x])
    return float(np.abs(got - want).max()), float(np.abs(twice - x).max())


if __name__ == "__main__":
    mirror_npz(sys.argv[1], sys.argv[2])
    err, inv = check(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]}: max |mirrored - definition| {err:.2e}, mirror twice = identity to {inv:.1e}")
    assert err < 1e-4 and inv == 0.0
