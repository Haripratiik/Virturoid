# ---- The merge that made nets/z.npz: one network learns, by DAgger, every teacher's own box of commands. A turning
# ---- box may be labelled by the left-right MIRROR of a teacher: a choice named m_<teacher> is that teacher
# ---- reflected through the trunk's xz-plane, folded into its weights (mirror_pol.py).
# This is the recipe as it ran (CPU, legs_core and the packed bodies put above it by train/assemble.py). It needs the
# teachers' checkpoints, which train_body.py makes and this repo does not carry: put them under TEACHERS_DIR.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # workers: one thread each (the trainer sets its own below)
os.environ.setdefault("MKL_NUM_THREADS", "1")
import hashlib
import json
import math
import sys
import time

import numpy as np

try:                                                 # run from a checkout: the modules; assembled: they are above
    from legs_core import (ACLIP, DECIM, DT_CTRL, G, GAITS, body_consts, leg_phases, mj_model, mlp, observe,
                           pd_torque, settle)
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
LOCAL = os.environ.get("R_LOCAL") == "1"
# teacher -> (run folder, run, checkpoint, first 16 hex of its sha256)
TEACHERS = {
    "h_new": ("h", "h_scratch_s1", "ckpt_00300.npz", "ee24e08805962f65"),
    "walk_r2": ("c", "walk_r2_slip", "ckpt_final.npz", "5111c49203094bff"),
    "k_run": ("k", "k_run_scr", "ckpt_final.npz", "494c6aebc8e476dc"),
    "bend": ("d", "bend_s0", "ckpt_final.npz", "22a14d2db3d2d294"),
    "q_jump_s1": ("q", "q_jump_s1", "ckpt_final.npz", "5177c8f02892a420"),
    "q_bound": ("q", "q_bound", "ckpt_final.npz", "08ca12ecfdfd2970"),
    "q_jt": ("q", "q_jt", "ckpt_final.npz", "4fcb768c5d14a001"),
    "q_jt_s1": ("q", "q_jt_s1", "ckpt_final.npz", "8b93e4baa4b52e23"),
    # candidates for the compositions and for stopping (RL fine-tunes of an earlier merged student)
    "s_held": ("s", "s_held", "ckpt_final.npz", "ff68589b1a4c1792"),
    "s_held_s1": ("s", "s_held_s1", "ckpt_final.npz", "0760df0e073763df"),
    "s_all": ("s", "s_all", "ckpt_final.npz", "56c8b41749df8b34"),
    "t_held": ("t", "t_held", "ckpt_final.npz", "c74470a43c88b190"),
    "t_all": ("t", "t_all", "ckpt_final.npz", "01494a89cd669dc8"),
}
# the teacher of each composition box and the stop teacher, chosen on spare bodies (never the test bodies); read
# from the file named by Y_CHOICE, train/z_choice.json here
CHOICE = None
if CHOICE is None:
    CHOICE = json.load(open(os.environ["Y_CHOICE"]))
B_KNOBS = {"f": (2.0, 3.5), "duty": (0.25, 0.5), "swing": (0.10, 0.25)}
R_KNOBS = {"f": (2.5, 4.0), "duty": (0.35, 0.5), "swing": (0.10, 0.25)}
W_KNOBS = {"f": (1.5, 3.0), "swing": (0.10, 0.25)}
J_KNOBS = {"f": (1.8, 3.0), "duty": (0.25, 0.5), "swing": (0.10, 0.25)}
# (teacher, footfall, box, share): each teacher labels only its own box, which its own training covered
BOXES = [
    ("h_new", "trot", dict(W_KNOBS, v=(-0.3, 0.4), duty=(0.55, 0.75), yaw=(-1.0, 1.0)), 0.30),
    ("walk_r2", "pace", dict(W_KNOBS, v=(0.0, 0.4), duty=(0.55, 0.75), yaw=(0.0, 0.0)), 0.075),
    ("walk_r2", "walk", dict(W_KNOBS, v=(0.0, 0.4), duty=(0.60, 0.80), yaw=(0.0, 0.0)), 0.075),
    ("k_run", "trot", {"v": (0.45, 0.9), "f": (2.5, 4.0), "duty": (0.35, 0.5), "swing": (0.10, 0.25),
                       "yaw": (0.0, 0.0)}, 0.10),
    ("q_bound", "bound", {"v": (0.4, 0.9), "f": (2.0, 3.5), "duty": (0.25, 0.5), "swing": (0.10, 0.25),
                          "yaw": (0.0, 0.0)}, 0.12),
    ("q_jump_s1", "pronk", dict(J_KNOBS, v=(0.0, 0.1), yaw=(0.0, 0.0)), 0.10),
    ("q_jt", "pronk", dict(J_KNOBS, v=(0.0, 0.1), yaw=(0.5, 1.2)), 0.065),
    ("q_jt_s1", "pronk", dict(J_KNOBS, v=(0.0, 0.1), yaw=(-1.2, -0.5)), 0.065),
    ("bend", "bend", {"v": (0.0, 0.0), "f": (0.8, 2.0), "duty": (0.4, 0.75), "swing": (0.10, 0.25),
                      "yaw": (0.0, 0.0)}, 0.10),
]
# the compositions, with the boxes and weights their teachers were trained on
NEW = [
    ("bound@tl", "bound", dict(B_KNOBS, v=(0.4, 0.9), yaw=(0.5, 1.0)), 1.0),
    ("bound@tr", "bound", dict(B_KNOBS, v=(0.4, 0.9), yaw=(-1.0, -0.5)), 1.0),
    ("walk@tl", "walk", dict(W_KNOBS, v=(0.1, 0.35), duty=(0.60, 0.80), yaw=(0.5, 1.0)), 0.75),
    ("walk@tr", "walk", dict(W_KNOBS, v=(0.1, 0.35), duty=(0.60, 0.80), yaw=(-1.0, -0.5)), 0.75),
    ("trot@rtl", "trot", dict(R_KNOBS, v=(0.45, 0.9), yaw=(0.4, 0.9)), 0.75),
    ("trot@rtr", "trot", dict(R_KNOBS, v=(0.45, 0.9), yaw=(-0.9, -0.4)), 0.75),
    ("pronk@fwd", "pronk", dict(J_KNOBS, v=(0.3, 0.7), yaw=(0.0, 0.0)), 1.0),
    ("pronk@ftl", "pronk", dict(J_KNOBS, v=(0.3, 0.6), yaw=(0.5, 1.0)), 0.5),
    ("pronk@ftr", "pronk", dict(J_KNOBS, v=(0.3, 0.6), yaw=(-1.0, -0.5)), 0.5),
]
OLD_SHARE, NEW_SHARE = 0.55, 0.45
_wo, _wn = sum(b[3] for b in BOXES), sum(b[3] for b in NEW)
BOXES = ([(t, g, box, w / _wo * OLD_SHARE) for t, g, box, w in BOXES]
         + [(CHOICE["boxes"][name], g, box, w / _wn * NEW_SHARE) for name, g, box, w in NEW])
SHARES = np.asarray([b[3] for b in BOXES]) / sum(b[3] for b in BOXES)
STOP_TEACHER = CHOICE["stop"]
FAST, P_STOP, REL = 0.45, 0.5, 100              # after a fast first command, the switch is a stop this often; 2 s
STOP_ID = len(BOXES)                            # the box id logged for states the stop teacher labels
BETAS = [1.0, 0.5, 0.25, 0.1, 0.0, 0.0]          # teacher-acts probability per collection round
NOISE = 0.1                                     # Gaussian noise on every executed action
EP_STEPS, SWITCH = 500, 250                     # 10 s at 50 Hz, the command redrawn at 5 s
PUSH_P, PUSH_V = 0.004, 0.25                    # as the teachers' training
SEED = 20261211


def find_teacher(key):
    run_dir, run, ck, sha = TEACHERS[key]
    path = os.path.join(os.environ.get("TEACHERS_DIR", "teachers"), run_dir, run, ck)
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    assert got == sha, f"teacher {key}: {path} has sha {got}, expected {sha}"
    return path


def load_pol(path):
    z = np.load(path, allow_pickle=False)
    layers, i = [], 0
    while f"aW{i}" in z.files:
        layers.append((z[f"aW{i}"].astype(np.float64), z[f"ab{i}"].astype(np.float64)))
        i += 1
    return {"layers": layers, "mean": z["obs_mean"].astype(np.float64),
            "std": np.sqrt(z["obs_var"].astype(np.float64) + 1e-8), "n_in": int(z["obs_mean"].shape[0])}


def act(pol, obs71):
    x = obs71[:pol["n_in"]]                          # a 70-input teacher reads all but the trailing turn rate
    x = np.clip((x - pol["mean"]) / pol["std"], -10.0, 10.0)
    return np.clip(mlp(np, pol["layers"], x[None])[0], -ACLIP, ACLIP)


# ------------------------------------------------------------------------------------------------ worker side
_W = {}


def _bodies():
    if "bodies" not in _W:
        if LOCAL:
            import base64
            import gzip
            data = open(os.path.join(HERE, "bodies_0_128.b64")).read().strip()
            _W["bodies"] = json.loads(gzip.decompress(base64.b64decode(data)))
        else:
            _W["bodies"] = unpack(BODY_DATA)        # noqa: F821  (train/common.py, above)
    return _W["bodies"]


def body(seed):
    key = ("body", seed)
    if key not in _W:
        b = _bodies()[str(seed)]
        m = mj_model(b["xml"])
        c = body_consts(m, b["p"])
        q0, z0 = settle(m, c)
        _W[key] = (m, c, q0, z0)
    return _W[key]


# The left-right mirror of a teacher (mirror_pol.py). The bodies are exactly bilaterally symmetric, so a teacher's
# right turn reflected through the trunk's xz-plane is a left turn. Observation and action are signed permutations:
# fl<->fr and hl<->hr, abduction (about x) flips and hip and knee (about y) keep their sign, the lateral parts of
# gravity and velocity flip, roll and yaw rates flip, and the commanded yaw rate flips.
_LEG_SWAP, _JSIGN = (1, 0, 3, 2), (-1.0, 1.0, 1.0)


def _mirror_maps():
    jp = [3 * _LEG_SWAP[leg] + k for leg in range(4) for k in range(3)]
    js = [_JSIGN[k] for leg in range(4) for k in range(3)]
    perm, sign = [], []
    for base, p, s in ((0, (0, 1, 2), (1., -1., 1.)), (3, (0, 1, 2), (-1., 1., -1.)), (6, (0, 1, 2), (1., -1., 1.)),
                       (9, jp, js), (21, jp, js), (33, jp, js), (45, _LEG_SWAP, (1.,) * 4),
                       (49, _LEG_SWAP, (1.,) * 4), (53, _LEG_SWAP, (1.,) * 4), (57, range(4), (1.,) * 4),
                       (61, range(9), (1.,) * 9), (70, (0,), (-1.,))):
        perm.extend(base + q for q in p)
        sign.extend(s)
    return np.asarray(perm), np.asarray(sign), np.asarray(jp), np.asarray(js)


def mirror_pol(pol):
    """act(mirror_pol(p), x) == mirror_act(act(p, mirror_obs(x))), with the maps folded into the weights."""
    assert pol["n_in"] == 71, "the mirror is defined for the 71-input (yaw) policies"
    op, os_, ap, as_ = _mirror_maps()
    inv = np.argsort(op)
    layers = [(W.copy(), b.copy()) for W, b in pol["layers"]]
    layers[0] = ((layers[0][0] * os_[:, None])[inv], layers[0][1])
    layers[-1] = (layers[-1][0][:, ap] * as_, layers[-1][1][ap] * as_)
    return {"layers": layers, "mean": (os_ * pol["mean"])[inv], "std": pol["std"][inv], "n_in": 71}


def teachers():
    if "teachers" not in _W:
        T = {k: load_pol(find_teacher(k)) for k in TEACHERS}
        for name in sorted(set(CHOICE["boxes"].values()) | {CHOICE["stop"]}):
            if name.startswith("m_"):
                T[name] = mirror_pol(T[name[2:]])
        _W["teachers"] = T
    return _W["teachers"]


def draw_cmd(rng, ib=None):
    """A 13-number command from box ib (drawn by share if None): v f duty swing, 4 offsets, 4 mask, yaw."""
    if ib is None:
        ib = int(rng.choice(len(BOXES), p=SHARES))
    _, gait, box, _ = BOXES[ib]
    val = {k: float(rng.uniform(*box[k])) for k in ("v", "f", "duty", "swing", "yaw")}
    if rng.uniform() < 0.1:                          # the teachers' trainer zeroed the speed 10% of the time
        val["v"] = 0.0
    if gait == "bend":
        off = list(rng.uniform(size=4))
        mask = [0.0] * 4
        mask[int(rng.integers(4))] = 1.0
    else:
        off, mask = list(GAITS[gait]), [1.0] * 4
    return ib, np.asarray([val["v"], val["f"], val["duty"], val["swing"], *off, *mask, val["yaw"]])


def episode(job):
    """One 10 s episode on a training body. Returns visited observations, teacher labels, box ids, stats."""
    import mujoco
    rnd, ep, student_path, beta = job
    rng = np.random.default_rng([SEED, rnd, ep])
    T = teachers()
    if student_path and _W.get("student_path") != student_path:
        _W["student"], _W["student_path"] = load_pol(student_path), student_path
    stu = _W.get("student") if student_path else None
    seed = int(rng.integers(0, 128))
    m, c, q0, z0 = body(seed)
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    s_scale = math.sqrt(G * z0)
    phase = float(rng.uniform())
    a_prev = np.zeros(12)
    ib, cmd = draw_cmd(rng)
    O, Y, B, S = [], [], [], []
    fell = None
    was_fast = False
    for k in range(EP_STEPS):
        if k == SWITCH:
            was_fast = abs(float(cmd[0])) >= FAST
            if was_fast and rng.uniform() < P_STOP:      # a stop: standing (half the time) or any trot@h command
                ib, cmd = draw_cmd(rng, 0)
                if rng.uniform() < 0.5:
                    cmd[0], cmd[12] = 0.0, 0.0
            else:
                ib, cmd = draw_cmd(rng)
        R = d.xmat[1].reshape(1, 3, 3)
        phi = leg_phases(np, np.asarray([phase]), cmd[None])
        obs = observe(np, R, d.qpos[None], d.qvel[None], a_prev[None], phi, cmd[None], c["desc"][None],
                      np.asarray([s_scale]))[0]
        if not np.all(np.isfinite(obs)):
            fell = ("nan", k, ib)
            break
        stopping = was_fast and ib == 0 and SWITCH <= k < SWITCH + REL
        teacher = T[STOP_TEACHER] if stopping else T[BOXES[ib][0]]
        y = act(teacher, obs)
        a_s = act(stu, obs) if stu is not None else None
        a = y if (a_s is None or rng.uniform() < beta) else a_s
        a = np.clip(a + NOISE * rng.standard_normal(12), -ACLIP, ACLIP)
        O.append(obs.astype(np.float32))
        Y.append(y.astype(np.float32))
        B.append(STOP_ID if stopping else ib)
        S.append(np.nan if a_s is None else float(np.mean((a_s - y) ** 2)))
        if rng.uniform() < PUSH_P:
            d.qvel[0:2] += PUSH_V * s_scale * rng.uniform(-1.0, 1.0, 2)
        for _ in range(DECIM):
            d.ctrl[:] = pd_torque(np, a, d.qpos[7:], d.qvel[6:], c["kp"], c["kd"], c["tau"])
            mujoco.mj_step(m, d)
        a_prev = a
        phase = (phase + float(cmd[1]) * DT_CTRL) % 1.0
        up = float(d.xmat[1][8])
        if not np.all(np.isfinite(d.qpos)) or float(d.qpos[2]) < 0.5 * z0 or up < 0.3:
            fell = ("fall", k, STOP_ID if stopping else ib)
            break
    n = len(O)
    return {"rnd": rnd, "ep": ep, "seed": seed, "n": n, "fell": fell,
            "O": np.asarray(O, np.float32).reshape(n, -1), "Y": np.asarray(Y, np.float32).reshape(n, 12),
            "B": np.asarray(B, np.int8), "S": np.asarray(S, np.float32)}


def _init_worker():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


# ------------------------------------------------------------------------------------------------ trainer side
def save_student(path, net, mean, var, meta):
    Ws = [l for l in net if hasattr(l, "weight")]
    arrs = {}
    for i, l in enumerate(Ws):
        arrs[f"aW{i}"] = l.weight.detach().cpu().numpy().T.astype(np.float32)
        arrs[f"ab{i}"] = l.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, obs_mean=mean.astype(np.float32), obs_var=var.astype(np.float32), meta=json.dumps(meta), **arrs)


def train(net, opt_state, X, Y, mean, std, steps, lr0, lr1, bs, log):
    import torch
    torch.manual_seed(len(X))
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
        for g in opt.param_groups:
            g["lr"] = lr0
    Xt = torch.from_numpy(np.clip((X - mean) / std, -10.0, 10.0).astype(np.float32))
    Yt = torch.from_numpy(Y)
    n = len(Xt)
    g = torch.Generator().manual_seed(n)
    run = 0.0
    for s in range(steps):
        lr = lr1 + 0.5 * (lr0 - lr1) * (1.0 + math.cos(math.pi * s / max(1, steps)))
        for gg in opt.param_groups:
            gg["lr"] = lr
        idx = torch.randint(0, n, (bs,), generator=g)
        loss = torch.mean((net(Xt[idx]) - Yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if (s + 1) % max(1, steps // 5) == 0:
            log(f"    step {s + 1}/{steps} lr {lr:.2e} loss {run:.4f}")
    return opt.state_dict()


def box_name(ib):
    return f"stop:{STOP_TEACHER}" if ib == STOP_ID else f"{BOXES[ib][0]}:{BOXES[ib][1]}"


def per_box(vals, B):
    out = {}
    for ib in range(len(BOXES) + 1):
        sel = B == ib
        if sel.any():
            out[f"{ib}:{box_name(ib)}"] = round(float(np.nanmean(vals[sel])), 4)
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "z_out")
    os.makedirs(out, exist_ok=True)
    E = int(os.environ.get("R_EPISODES", "1200"))
    rounds = int(os.environ.get("R_ROUNDS", str(len(BETAS))))
    steps0, steps = int(os.environ.get("R_STEPS0", "6000")), int(os.environ.get("R_STEPS", "3000"))
    procs = int(os.environ.get("R_PROCS", str(max(1, (os.cpu_count() or 2) - (1 if LOCAL else 0)))))
    budget = float(os.environ.get("R_BUDGET_S", str(10.5 * 3600)))
    t0 = time.time()
    logf = open(os.path.join(out, "dagger_log.jsonl"), "a")

    def log(msg):
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    shas = {k: find_teacher(k) for k in TEACHERS}   # fails fast if any teacher is missing or differs
    log(f"teachers verified: {json.dumps(shas)}")
    log(f"boxes: {[(i, box_name(i), round(float(SHARES[i]), 4)) for i in range(len(BOXES))]}; stop teacher {STOP_TEACHER}")
    T0, rng0 = teachers(), np.random.default_rng(0)
    op, os_, ap, as_ = _mirror_maps()
    for name in [n for n in T0 if n.startswith("m_")]:
        base = T0[name[2:]]
        xs = base["mean"] + base["std"] * rng0.standard_normal((64, 71))
        err = max(float(np.abs(act(T0[name], x) - act(base, x[op] * os_)[ap] * as_).max()) for x in xs)
        assert err < 1e-9, (name, err)
        log(f"mirror {name}: matches its definition to {err:.1e}")
    import multiprocessing as mp
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    pool = ctx.Pool(procs, initializer=_init_worker)  # forked BEFORE torch is imported
    _init_worker()                                   # the trainer runs below normal priority too
    import torch
    torch.set_num_threads(2 if LOCAL else max(1, os.cpu_count() or 1))
    net = torch.nn.Sequential(torch.nn.Linear(71, 1024), torch.nn.ELU(), torch.nn.Linear(1024, 512), torch.nn.ELU(),
                              torch.nn.Linear(512, 256), torch.nn.ELU(), torch.nn.Linear(256, 12))
    Xs, Ys, Bs, Vs = [], [], [], []
    mean = std = var = None
    opt_state, student_path = None, None
    for rnd in range(rounds + 1):                    # the last collection only diagnoses the final student
        beta = BETAS[rnd] if rnd < len(BETAS) else 0.0
        diag = rnd == rounds
        tc = time.time()
        res = pool.map(episode, [(rnd, ep, student_path, beta) for ep in range(E)], chunksize=4)
        O = np.concatenate([r["O"] for r in res])
        Y = np.concatenate([r["Y"] for r in res])
        B = np.concatenate([r["B"] for r in res])
        Smse = np.concatenate([r["S"] for r in res])
        val = np.concatenate([np.full(r["n"], r["ep"] % 20 == 0) for r in res])
        falls = {}
        for r in res:
            if r["fell"]:
                k = box_name(r["fell"][2])
                falls[k] = falls.get(k, 0) + 1
        rec = {"round": rnd, "beta": beta, "diagnostic_only": diag, "episodes": E, "samples": int(len(O)),
               "falls": falls, "fell_episodes": int(sum(1 for r in res if r["fell"])),
               "collect_s": round(time.time() - tc, 1),
               "student_vs_teacher_mse": per_box(Smse, B) if student_path else None}
        log(f"round {rnd} beta {beta}: {len(O)} samples from {E} episodes in {rec['collect_s']} s, "
            f"falls {rec['fell_episodes']} {falls}")
        if student_path:
            log(f"  student vs teacher MSE on its own visits: {rec['student_vs_teacher_mse']}")
        if diag:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            break
        Xs.append(O[~val])
        Ys.append(Y[~val])
        Bs.append(B[~val])
        Vs.append((O[val], Y[val], B[val]))
        if mean is None:
            mean, var = O.mean(0).astype(np.float64), O.var(0).astype(np.float64)
            std = np.sqrt(var + 1e-8)
        X, Yall = np.concatenate(Xs), np.concatenate(Ys)
        tt = time.time()
        first = rnd == 0
        opt_state = train(net, opt_state, X, Yall, mean, std, steps0 if first else steps,
                          1e-3 if first else 5e-4, 1e-4 if first else 5e-5, 1024, log)
        with torch.no_grad():
            vO = np.concatenate([v[0] for v in Vs])
            vY = np.concatenate([v[1] for v in Vs])
            vB = np.concatenate([v[2] for v in Vs])
            pred = net(torch.from_numpy(np.clip((vO - mean) / std, -10, 10).astype(np.float32))).numpy()
            vm = ((np.clip(pred, -ACLIP, ACLIP) - vY) ** 2).mean(1)
        rec.update(train_s=round(time.time() - tt, 1), train_samples=int(len(X)), val_mse=per_box(vm, vB),
                   val_mse_all=round(float(vm.mean()), 4))
        student_path = os.path.join(out, f"student_r{rnd + 1}.npz")
        save_student(student_path, net, mean, var, {"student": True, "round": rnd + 1, "teachers": TEACHERS,
                                                    "boxes": [[b[0], b[1], b[2], b[3]] for b in BOXES],
                                                    "betas": BETAS, "noise": NOISE, "choice": CHOICE,
                                                    "stop": [FAST, P_STOP, REL]})
        log(f"  trained {rec['train_s']} s on {len(X)} samples: held-out MSE {rec['val_mse_all']} {rec['val_mse']}")
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if time.time() - t0 > budget:
            log("time budget reached: stopping after this round")
            break
    pool.close()
    import shutil
    shutil.copy(student_path, os.path.join(out, "student_final.npz"))
    log(f"done: {student_path} -> student_final.npz")


if __name__ == "__main__":
    main()
