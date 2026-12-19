"""A GIF of judged tries of a held-out action (tools/gen_judge.py output): the true room in 3D following the robot,
the task's words, the body, the round, the try, and the frozen referee's verdict. Tries go side by side, and the
panels may come from different bodies and rounds.

usage: python tools/gen_gif.py --task K --panels BODY:JUDGE_DIR:TRY[,BODY:JUDGE_DIR:TRY...] --out OUT.gif
       python tools/gen_gif.py --body B --task K --judge DIR --tries 0,3 --out OUT.gif   [--every 2] [--ms 40]"""
import argparse
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(HERE, os.environ.get("VRT_GEN", os.path.join("heldout", "set_a")))     # which held-out set
for p in (HERE, os.path.join(HERE, "tools"), GEN):
    if p not in sys.path:
        sys.path.insert(0, p)
import gen_core as G  # noqa: E402
import referees as RF  # noqa: E402
from rt_gif3 import font  # noqa: E402

W, H, TOP = 440, 300, 96
INK, DIM, OK, BAD = (235, 235, 235), (170, 170, 170), (120, 220, 120), (240, 120, 110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--panels", default="")
    ap.add_argument("--body", type=int)
    ap.add_argument("--judge")
    ap.add_argument("--tries", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=0)  # 0: 2 (real time) for tries up to 12 s, else 4 (2x speed)
    ap.add_argument("--ms", type=int, default=40)
    ap.add_argument("--azimuth", type=float, default=125.0)
    a = ap.parse_args()
    import mujoco
    if a.panels:
        specs = []
        for s in a.panels.split(","):
            b, rest = s.split(":", 1)          # BODY first, TRY last; the directory may hold a drive colon
            jd, i = rest.rsplit(":", 1)
            specs.append((int(b), jd, int(i)))
    else:
        specs = [(a.body, a.judge, int(v)) for v in a.tries.split(",")]
    # one world, data and renderer per body, all kept alive to the end (freeing a renderer mid-run blanked panels)
    worlds, datas, rens = {}, {}, {}
    for b, _, _ in specs:
        if b not in worlds:
            worlds[b] = G.world(b, RF.ROOMS[a.task])
            datas[b] = mujoco.MjData(worlds[b].m)
            rens[b] = mujoco.Renderer(worlds[b].m, H, W)
    js, seqs, rounds = [], [], []
    for b, jd, i in specs:
        js.append(json.load(open(os.path.join(jd, "judge.json"), encoding="utf-8")))
        seqs.append(np.load(os.path.join(jd, "judge_q.npz"))[f"t{i}"])
        m = re.search(r"[\\/]r(\d+)[\\/]", jd.replace("\\", "/") + "/")
        rounds.append(f"round {m.group(1)}, " if m else "")
    fs, fm, fb = font(12), font(13), font(14, True)
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    def wrap(text, f, width, lines):
        out, cur = [], ""
        for word in text.split():
            nxt = (cur + " " + word).strip()
            if cur and probe.textlength(nxt, font=f) > width:
                out.append(cur)
                cur = word
            else:
                cur = nxt
        out.append(cur)
        if len(out) > lines:
            out = out[:lines]
            out[-1] = out[-1].rstrip(".,;") + " ..."
        return out
    words = wrap(f'task {a.task}: "{RF.TASKS[a.task]}"', fb, W - 16, 2)
    n = max(len(s) for s in seqs)
    every = a.every or (2 if n * 0.02 <= 12.0 else 4)
    speed = every * 0.02 / (a.ms / 1000.0)
    spd = "real time" if abs(speed - 1) < 1e-6 else f"{speed:g}x speed"
    frames, look = [], [None] * len(specs)
    for k in range(0, n, every):
        panels = []
        for j, ((b, jd, i), Q) in enumerate(zip(specs, seqs)):
            row = js[j]["rows"][i]
            q = Q[min(k, len(Q) - 1)]
            d = datas[b]
            d.qpos[:] = q
            mujoco.mj_forward(worlds[b].m, d)
            tgt = np.array([q[0], q[1], 0.18])
            look[j] = tgt if look[j] is None else 0.85 * look[j] + 0.15 * tgt
            cam = mujoco.MjvCamera()
            cam.lookat[:] = look[j]
            cam.distance, cam.azimuth, cam.elevation = 1.2, a.azimuth, -20.0
            rens[b].update_scene(d, cam)
            im = Image.new("RGB", (W, H + TOP), (28, 30, 34))
            im.paste(Image.fromarray(rens[b].render()), (0, TOP))
            dr = ImageDraw.Draw(im)
            for li, line in enumerate(words):
                dr.text((8, 4 + 18 * li), line, fill=INK, font=fb)
            dr.text((8, 44), f"body {b}, {rounds[j]}try {i + 1} of {js[j]['tries']}   "
                    f"t = {min(k, len(Q) - 1) * 0.02:4.1f} s   ({spd})", fill=DIM, font=fm)
            verdict = ("PASS: " if row["pass"] else ("FELL: " if row["fell"] else "fail: ")) + row["reason"]
            dr.text((8, 64), wrap("referee " + verdict, fs, W - 16, 1)[0], fill=OK if row["pass"] else BAD, font=fs)
            panels.append(im)
        canvas = Image.new("RGB", (W * len(panels) + 6 * (len(panels) - 1), H + TOP), (10, 10, 12))
        for j, im in enumerate(panels):
            canvas.paste(im, (j * (W + 6), 0))
        frames.append(canvas.quantize(colors=96, method=Image.Quantize.FASTOCTREE))
    durs = [a.ms] * len(frames)
    durs[-1] = 1500
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print(f"{a.out}: {len(frames)} frames, {os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
