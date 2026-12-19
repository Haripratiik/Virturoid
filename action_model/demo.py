"""See the action layer work, on a laptop CPU: no GPU, no API key, no download. Well under a minute.

1. One network, many motions. Eight commands are sent to the same locked network on a body it was never trained on.
   Two motions are asked for at once by adding their numbers ("run" plus "turn left"). What the robot did is measured
   from the rollout: which feet move together, how far it went, how far it turned, how much of the time it was in the
   air, and whether it stayed up.
2. From words to a skill. "Go under the bar and come out the other side." Claude Haiku wrote the program and the check in
   examples/under_the_bar from those words, the room's layout and the reports of its own searches. The search tuned the
   program's free numbers in imagination. Here the tuned program runs from fresh starts and the referee, written by a
   separate agent that never saw the method, says pass or fail.

usage: python action_model/demo.py [--body 6164] [--tries 3] [--no-gif]     GIFs go to action_model/runs/demo/"""
import argparse
import json
import math
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import commands as C  # noqa: E402
import eval_policy as E  # noqa: E402
import gen_core as G  # noqa: E402

SECONDS = 6.0
# name, gait, speed (dimensionless), knobs, yaw rate (rad/s, + = left)
MOTIONS = [
    ("trot", "trot", 0.30, C.TROT, 0.0),
    ("turn left on the spot", "trot", 0.0, C.TROT, 0.8),
    ("back up", "trot", -0.30, C.TROT, 0.0),
    ("run", "trot", 0.675, C.RUN, 0.0),
    ("run + turn left", "trot", 0.675, C.RUN, 0.6),
    ("bound", "bound", 0.65, C.BOUND, 0.0),
    ("bound + turn right", "bound", 0.65, C.BOUND, -0.8),
    ("jump on the spot + turn left", "pronk", 0.05, C.JUMP, 0.85),
]


def _yaw(q):
    w, x, y, z = (float(v) for v in q[3:7])
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def measure(r):
    """Path length (signed: negative when it went backwards), total turn and the rest, from the recorded poses."""
    Q = np.asarray(r["qpos_frames"])
    yaw = np.unwrap([_yaw(q) for q in Q])
    d = np.diff(Q[:, :2], axis=0)
    ahead = float((d[:, 0] * np.cos(yaw[:-1]) + d[:, 1] * np.sin(yaw[:-1])).sum())
    return ahead, math.degrees(yaw[-1] - yaw[0])


def motions(body, gif=False):
    pol = C.pol()
    print(f"\n1. One network, eight commands, body {body} (trained on bodies 0 to 127 only), {SECONDS:g} s each\n")
    print(f"   {'asked for':<30}{'feet that move together':<26}{'travelled':>10}{'turned':>11}{'in the air':>12}{'':>4}")
    ok, kept = 0, []
    for name, gait, v, kn, yaw in MOTIONS:
        cmd = E.make_cmd(gait, v, kn["f"], kn["duty"], kn["swing"], yaw=yaw)
        r = E.rollout(pol, body, cmd, steps=int(SECONDS / 0.004), frame_every=5)
        ahead, turned = measure(r)
        ok += bool(r["survived"])
        kept.append((name, np.asarray(r["qpos_frames"])))
        print(f"   {name:<30}{str(r.get('pattern')):<26}{ahead:>8.2f} m{turned:>7.0f} deg"
              f"{100 * float(r.get('airborne_frac') or 0):>10.0f} %   {'up' if r['survived'] else 'FELL'}")
    if gif:
        print(f"   drawn: {grid(body, kept)}")
    return ok


def grid(body, kept, every=4, cols=4, size=(236, 176)):
    """The eight motions side by side, in real time, each followed by its own camera."""
    import mujoco
    from PIL import Image, ImageDraw
    w = G.world(body, {"objects": []})
    d = mujoco.MjData(w.m)
    ren = _renderer(w.m, size)
    font = _font(13)
    rows = math.ceil(len(kept) / cols)
    look, frames = [None] * len(kept), []
    for k in range(0, min(len(q) for _, q in kept), every):
        page = Image.new("RGB", (cols * (size[0] + 4) - 4, rows * (size[1] + 26) - 4), (13, 17, 23))
        dr = ImageDraw.Draw(page)
        for i, (name, Q) in enumerate(kept):
            d.qpos[:] = Q[k]
            mujoco.mj_forward(w.m, d)
            tgt = np.array([Q[k][0], Q[k][1], 0.2])
            look[i] = tgt if look[i] is None else 0.45 * look[i] + 0.55 * tgt
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look[i], 1.25, 125.0, -20.0
            ren.update_scene(d, cam)
            x, y = (i % cols) * (size[0] + 4), (i // cols) * (size[1] + 26)
            page.paste(Image.fromarray(ren.render()), (x, y + 22))
            dr.text((x + 6, y + 3), name, fill=(230, 237, 243), font=font)
        frames.append(page)
    return _save(frames, "eight_motions.gif", 20 * every)


def _renderer(m, size):
    """For the pictures only: a floor drawn without an edge, and enough light to see a dark robot on it."""
    import mujoco
    m.geom_size[m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE, :2] = 0.0
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.45, 0.55
    ren = mujoco.Renderer(m, size[1], size[0])
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
    return ren


def _font(px):
    from PIL import ImageFont
    for name in ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default()


def _save(frames, name, ms):
    from PIL import Image
    out = os.path.join(HERE, "runs", "demo")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    pal = frames[len(frames) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True)
    return path


def words(body, tries, gif):
    sys.path.insert(0, os.path.join(HERE, "heldout", "set_a"))
    import referees as RF
    task = "4"
    tuned = os.path.join(HERE, "examples", "under_the_bar", f"tuned_{body}.json")
    if not os.path.exists(tuned):
        tuned = os.path.join(HERE, "examples", "under_the_bar", "tuned_6164.json")
        print(f"   (no program tuned for body {body}: using body 6164's; tools/gen_search.py tunes one)")
    prog = json.load(open(tuned, encoding="utf-8"))
    prog.pop("_search", None)
    print(f'\n2. From words to a skill: "{RF.TASKS[task]}"\n')
    rng = np.random.default_rng(7)
    kept = []
    for i in range(tries):
        start = (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-3.0, 3.0)))
        rec = G.run(body, RF.ROOMS[task], prog, start=start, keep_q=True)
        q = rec.pop("q")
        good, why = RF.REFEREES[task](rec)
        kept.append((good, why, q))
        print(f"   try {i + 1}: {'PASS' if good else 'fail'}  the trunk's top came down to "
              f"{min(rec['trunk']['top']):.2f} m (the bar's underside is 0.20 m). Referee: {why}")
    if gif:
        print(f"   first try drawn: {render(G.world(body, RF.ROOMS[task]), kept[0][2], 'under_the_bar.gif')}")
    return sum(k[0] for k in kept)


def render(w, Q, name, every=4, size=(480, 320)):
    import mujoco
    from PIL import Image
    d = mujoco.MjData(w.m)
    ren = _renderer(w.m, size)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 1.3, 125.0, -18.0
    look, frames = None, []
    for k in range(0, len(Q), every):
        d.qpos[:] = Q[k]
        mujoco.mj_forward(w.m, d)
        tgt = np.array([Q[k][0], Q[k][1], 0.18])
        look = tgt if look is None else 0.85 * look + 0.15 * tgt
        cam.lookat[:] = look
        ren.update_scene(d, cam)
        frames.append(Image.fromarray(ren.render()))
    return _save(frames, name, 20 * every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", type=int, default=6164)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    up = motions(a.body, not a.no_gif)
    passed = words(a.body, a.tries, not a.no_gif)
    print(f"\n{up} of {len(MOTIONS)} motions stayed up; {passed} of {a.tries} tries passed. {time.time() - t0:.0f} s.")


if __name__ == "__main__":
    main()
