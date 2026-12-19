"""Draw the two data figures in the READMEs, from a real run and from the result rows.

  assets/action_arithmetic.svg   four commands as their 13 numbers, beside the path the robot took for each (seen from
                                 above, 6 s in MuJoCo, body 6164, which the network never trained on)
  assets/action_reach.svg        what the locked network can do and where it stops (results/reach_map_z.json)

usage: python action_model/tools/draw_diagrams.py"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "src")]

import numpy as np  # noqa: E402

BG, CARD, LINE, INK, MUTED, FAINT = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#9aa4af", "#21262d"
BLUE, ORANGE = "#338ced", "#e76624"
FONT = "-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"


def text(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def svg(w, h, title, parts):
    return (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title}" '
            f'font-family="{FONT}">\n<rect width="{w}" height="{h}" rx="12" fill="{BG}"/>\n' + "\n".join(parts) + "\n</svg>\n")


def write(name, s):
    path = os.path.join(REPO, "assets", name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(s)
    print(path, len(s), "characters")


def arithmetic():
    import commands as C
    import eval_policy as E
    pol = C.pol()

    def ride(gait, v, kn, yaw):
        cmd = np.asarray(E.make_cmd(gait, v, kn["f"], kn["duty"], kn["swing"], yaw=yaw))
        q = np.asarray(E.rollout(pol, 6164, cmd, steps=1500, frame_every=5)["qpos_frames"])
        w, x, y, z = q[0, 3:7]
        a = -math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        p = q[:, :2] - q[0, :2]
        p = p @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        yaw_ = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return cmd, p, float(np.hypot(*np.diff(p[::10], axis=0).T).sum()), math.degrees(yaw_[-1] - yaw_[0])

    sets = [("run", "turn left", BLUE, ride("trot", 0.675, C.RUN, 0.0), ride("trot", 0.675, C.RUN, 0.6)),
            ("bound", "turn right", ORANGE, ride("bound", 0.65, C.BOUND, 0.0), ride("bound", 0.65, C.BOUND, -0.8))]
    out = [text(30, 42, "Motions add", 22, weight=700),
           text(30, 66, "The body network reads 13 numbers. Turning is one of them, so a run that turns is a run plus a turn.",
                14, MUTED)]
    x0, cw, ch = 132, 35, 30
    heads = [("speed", 1), ("rate", 1), ("duty", 1), ("swing", 1), ("when each foot lands", 4), ("legs in use", 4), ("turn", 1)]
    k = 0
    for h, n in heads:
        cx = x0 + (k + n / 2) * cw
        out.append(text(cx, 104, h, 11.5, MUTED, "middle"))
        if n > 1:
            out.append(f'<path d="M{x0 + k * cw + 4} 111 H{x0 + (k + n) * cw - 4}" stroke="{LINE}" stroke-width="1"/>')
        k += n
    fmt = lambda v: ("%g" % round(v, 3)).replace("0.", ".", 1) if abs(v) < 1 else "%g" % round(v, 2)  # noqa: E731
    y = 122
    for base, turn, col, b, s in sets:
        add = s[0] - b[0]
        for label, vec, strong in ((base, b[0], False), ("+ " + turn, add, False), ("= both", s[0], True)):
            out.append(text(x0 - 12, y + 20, label, 14, INK if strong else MUTED, "end", 700 if strong else 400))
            for i, v in enumerate(vec):
                zero = abs(v) < 1e-9
                hot = i == 12 and not zero
                fill = col if (strong and not zero) else (CARD if not hot else FAINT)
                op = ' fill-opacity="0.28"' if strong and not zero and not hot else ""
                out.append(f'<rect x="{x0 + i * cw + 1}" y="{y}" width="{cw - 2}" height="{ch}" rx="4" fill="{fill}"{op} '
                           f'stroke="{col if hot else LINE}" stroke-width="1"/>')
                out.append(text(x0 + (i + .5) * cw, y + 20, "0" if zero else fmt(float(v)).replace("-", "&#8722;"), 12.5,
                                "#6e7681" if zero else INK, "middle", 600 if strong and not zero else 400))
            y += ch + 6
        y += 26
    # the paths, seen from above
    px, py, sc = 640, 300, 38.0
    out.append(text(px - 12, 104, "where it went in 6 s, seen from above", 11.5, MUTED))
    for base, turn, col, b, s in sets:
        for (cmd, p, dist, deg), strong in ((b, False), (s, True)):
            d = "M" + " L".join(f"{px + q[0] * sc:.1f} {py - q[1] * sc:.1f}" for q in p[::6])
            dash = "" if strong else ' stroke-dasharray="3 5"'
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{3 if strong else 2}" '
                       f'stroke-linejoin="round" stroke-linecap="round"{dash}/>')
            ex, ey = px + p[-1][0] * sc, py - p[-1][1] * sc
            out.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4.5" fill="{col}" stroke="{BG}" stroke-width="2"/>')
            name = base if not strong else f"{base} + {turn}"
            if strong:
                up = turn == "turn left"
                out.append(text(ex + (0 if up else 14), ey + (-30 if up else 18), name, 13, INK, "middle" if up else "start", 600))
                out.append(text(ex + (0 if up else 14), ey + (-13 if up else 35), f"{dist:.1f} m, {abs(deg):.0f} degrees", 12,
                                MUTED, "middle" if up else "start"))
            else:
                out.append(text(ex + 2, ey + (22 if base == "run" else -12), f"{name} {dist:.1f} m", 12.5, INK, "end"))
            print(name, f"{dist:.2f} m {deg:.0f} deg end", np.round(p[-1], 2))
    out.append(f'<circle cx="{px}" cy="{py}" r="5" fill="{INK}" stroke="{BG}" stroke-width="2"/>')
    out.append(f'<path d="M892 424 h{sc:g}" stroke="{MUTED}" stroke-width="2"/>')
    out.append(text(892 + sc + 8, 428, "1 m", 12, MUTED))
    write("action_arithmetic.svg", svg(1000, 448, "A run plus a turn is a run that turns: the command numbers and the measured paths", out))


ROWS = [
    ("on the flat", [("P19", "0.3", "walk straight at 0.3 m/s"), ("P19", "0.675", "walk straight at 0.675 m/s"),
                     ("P8", "180", "turn half round on the spot"), ("P18", "shoves", "keep walking through three shoves")]),
    ("slopes", [("P2", "10", "down 10 degrees"), ("P2", "20", "down 20 degrees"), ("P1", "10", "up 10 degrees"),
                ("P1", "20", "up 20 degrees")]),
    ("steps", [("P4", "5", "down 5 cm"), ("P4", "10", "down 10 cm"), ("P3", "5", "up 5 cm"), ("P3", "10", "up 10 cm")]),
    ("rough ground", [("P6", "rough", "bumps of 1 to 4 cm"), ("P5", "pit", "down into a pit and out again")]),
    ("contact", [("P15", "0.5", "push a 0.5 kg box 0.8 m"), ("P15", "2.0", "push a 2 kg box 0.8 m"),
                 ("P16", "ramp", "push a block up a ramp"), ("P14", "falls", "get up after a fall")]),
]


def reach():
    data = {(r["probe"], r["variant"]): (r["pass"], r["tries"]) for r in
            json.load(open(os.path.join(HERE, "results", "reach_map_z.json"), encoding="utf-8"))["rows"]}
    x0, w, rh = 360, 500, 24
    out = [text(30, 42, "What the locked network can do, and where it stops", 22, weight=700),
           text(30, 66, "Share of tries passed on 12 bodies it never trained on, in simulation. The second half of this list is "
                "the next network's job.", 14, MUTED)]
    y = 92
    top = y
    for group, rows in ROWS:
        out.append(text(30, y + 15, group, 13, MUTED))
        for probe, var, label in rows:
            ok, n = data[(probe, var)]
            out.append(text(x0 - 14, y + 15, label, 13, INK, "end"))
            L = w * ok / n
            if ok:
                r = min(4, L / 2)
                out.append(f'<path d="M{x0} {y + 4} H{x0 + L - r:.1f} a{r:g} {r:g} 0 0 1 {r:g} {r:g} V{y + 18 - r:g} '
                           f'a{r:g} {r:g} 0 0 1 {-r:g} {r:g} H{x0} Z" fill="{BLUE}"/>')
            out.append(text(x0 + L + 8, y + 15.5, f"{ok} of {n}", 12.5, INK if ok else MUTED))
            y += rh
        y += 9
    out.insert(2, f'<path d="M{x0 - .5} {top} V{y - 9}" stroke="{LINE}" stroke-width="1"/>')
    write("action_reach.svg", svg(1000, y + 12, "Share of tries passed by the locked network on each body test", out))


if __name__ == "__main__":
    arithmetic()
    reach()
