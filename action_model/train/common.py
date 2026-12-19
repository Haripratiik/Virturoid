# ---- shared trainer code: body unpacking and one batched MJX model for a family of bodies (train/assemble.py puts it
# ---- at the top of every trainer) ----
import base64
import gzip
import json
import os
import subprocess
import sys
import time

T_START = time.time()


def sh(cmd, tail=4000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout + r.stderr)[-tail:]
    print(f"$ {cmd}\n{out}", flush=True)
    return r.returncode


def install():
    """Only with VRT_INSTALL=1 (a fresh rented GPU box): the exact versions the networks were trained with."""
    if os.environ.get("VRT_INSTALL") != "1":
        return
    t = time.time()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    rc = sh("pip install -q mujoco==3.9.0 mujoco-mjx==3.9.0 'jax[cuda12]==0.9.2' 2>&1 | grep -v -i warning | tail -5")
    print(f"install rc={rc} in {time.time() - t:.0f}s", flush=True)


def unpack(data_b64):
    return json.loads(gzip.decompress(base64.b64decode(data_b64)))


# Static (non-traced) numpy fields that may differ between bodies without changing the physics we run: keyframes
# (never used here) and the heightfield bounding radii (no heightfields in these models). Anything else differing
# in a static field is a real structural difference and raises.
SAFE_STATICS = {"key_qpos", "key_qvel", "key_act", "key_ctrl", "key_time", "key_mpos", "key_mquat",
                "geom_rbound_hfield"}


def unify_statics(x, x0, path="m"):
    import dataclasses
    import jax
    import numpy as np
    if dataclasses.is_dataclass(x):
        changes = {}
        for f in dataclasses.fields(x):
            v, v0 = getattr(x, f.name), getattr(x0, f.name)
            nv = unify_statics(v, v0, f"{path}.{f.name}")
            if nv is not v:
                changes[f.name] = nv
        return dataclasses.replace(x, **changes) if changes else x
    if isinstance(x, np.ndarray) and not isinstance(x, jax.Array):
        if x.shape == x0.shape and np.array_equal(x, x0):
            return x
        name = path.rsplit(".", 1)[-1]
        if name == "geom_rbound_hfield" and not path.startswith("m._impl"):
            raise ValueError(f"unexpected static field differs: {path}")
        if name not in SAFE_STATICS:
            raise ValueError(f"static field differs between bodies: {path}")
        return x0
    return x


def batched_model(models):
    """One MJX model for a family of same-topology bodies: the leaves that differ are stacked (B, ...); every
    other leaf is shared. Returns (shared mjx model, stacked leaves dict, in_axes builder)."""
    import jax
    import numpy as np
    from mujoco import mjx
    mxs = [mjx.put_model(m) for m in models]
    mxs = [mxs[0]] + [unify_statics(mx, mxs[0]) for mx in mxs[1:]]
    flat = [jax.tree_util.tree_flatten(mx) for mx in mxs]
    tdef = flat[0][1]
    for _, td in flat[1:]:
        assert td == tdef, "bodies differ in MJX model structure"
    leaves0 = flat[0][0]
    vary = []
    for i, l0 in enumerate(leaves0):
        a0 = np.asarray(l0)
        if any(not np.array_equal(np.asarray(f[0][i]), a0) for f in flat[1:]):
            vary.append(i)
    stacked = {i: np.stack([np.asarray(f[0][i]) for f in flat]) for i in vary}
    return mxs[0], tdef, leaves0, stacked


def per_env_model(tdef, leaves0, stacked, body_idx):
    """Model with leading env axis on the varying leaves; in_axes marks them for vmap."""
    import jax
    import jax.numpy as jp
    leaves = [jp.asarray(stacked[i])[body_idx] if i in stacked else l for i, l in enumerate(leaves0)]
    axes = [0 if i in stacked else None for i in range(len(leaves0))]
    return jax.tree_util.tree_unflatten(tdef, leaves), jax.tree_util.tree_unflatten(tdef, axes)
