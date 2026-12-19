# ---------------------------------------------------------------- GB-O: what the body network sees of one object
# (in development). GB-O is GB with one more command mode, "drive":
# move a named loose object at a commanded velocity. Its input is GB's 71 numbers followed by these 9, computed the
# same way on the CPU (xp = numpy) and in MJX (xp = jax.numpy).
GBO_EXTRA = 9             # drive flag, object present, its position (3) and velocity (3) in the trunk frame, its size
GBO_OBS_DIM = GB_OBS_DIM + GBO_EXTRA      # 80
N_MODES = 5               # 0 move, 1 posture, 2 reach, 3 stand still, 4 drive an object


def gbo_object_obs(xp, R, p_trunk, p_obj, v_obj, size, present, drive):
    """The 9 extra inputs for a batch. R (B, 3, 3): the trunk's rotation (columns are its axes in the world);
    p_trunk, p_obj, v_obj (B, 3) in the world; size (B,) the object's largest half extent or radius; present and drive
    (B,) 0 or 1. Position and velocity are in the trunk frame and read 0 when the object is not present."""
    rel = xp.einsum("bji,bj->bi", R, p_obj - p_trunk)
    vel = xp.einsum("bji,bj->bi", R, v_obj)
    pr = present[:, None]
    rel = xp.clip(rel, -3.0, 3.0) * pr
    vel = xp.clip(vel, -5.0, 5.0) * pr
    return xp.concatenate([drive[:, None], present[:, None], rel, vel, (size * present)[:, None]], 1)


def gbo_mirror_extra():
    """The left-right mirror of the 9 extra inputs as a signed permutation: the y components flip."""
    return list(range(GBO_EXTRA)), [1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]
