"""The live runtime's rooms. The same footprints and the same physics as ego.ROOMS (the baseline episodes),
drawn the way real rooms look: walls at full height, a door with a frame, panels and a handle, shelving with goods on
it, taped boxes. Every added piece is visual only (no contact, no mass) except the walls' extra height and a header
over the doorway, which nothing on the floor can reach. Geom groups: 0 = what physics and the eyes share, 1 = the
robot, 2 = visual detail, 3 = physics nothing draws (a stocked shelf's solid block; its goods are drawn instead)."""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "rt_assets")
WT = 0.04                                    # walls: half thickness (as ego.py)
PAINT, TRIM, BASE = "0.86 0.84 0.80 1", "0.95 0.94 0.91 1", "0.30 0.29 0.28 1"
RACK, BOARD = "0.18 0.26 0.48 1", "0.74 0.74 0.72 1"
GOODS = ["0.66 0.52 0.36 1", "0.72 0.60 0.42 1", "0.60 0.47 0.32 1", "0.90 0.90 0.87 1", "0.32 0.48 0.32 1",
         "0.30 0.30 0.32 1", "0.24 0.32 0.58 1", "0.78 0.70 0.52 1"]          # no orange: the task's box is orange


def textures():
    """Procedural textures (written once): wood grain for the door, a faint paint and concrete grain."""
    os.makedirs(ASSETS, exist_ok=True)
    from PIL import Image
    rng = np.random.default_rng(3)
    out = {}
    p = os.path.join(ASSETS, "wood.png")
    if not os.path.exists(p):
        h, w = 512, 256
        y, x = np.mgrid[0:h, 0:w].astype(float)
        warp = 6 * np.sin(y / 37.0) + 3 * np.sin(y / 11.0 + 1.3)
        rings = 0.5 + 0.5 * np.sin((x + warp) / 4.2 + 0.8 * np.sin(y / 90.0))
        fine = rng.normal(0, 0.06, (h, w))
        base = np.asarray([0.62, 0.45, 0.30])
        img = base[None, None] * (0.82 + 0.16 * rings[..., None] + fine[..., None])
        Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(p)
    out["wood"] = p
    for name, base, sd in (("paint", [0.86, 0.84, 0.80], 0.012), ("concrete", [0.50, 0.50, 0.49], 0.05)):
        p = os.path.join(ASSETS, f"{name}.png")
        if not os.path.exists(p):
            n = rng.normal(0, sd, (256, 256))
            k = np.ones((5, 5)) / 25.0
            from numpy.lib.stride_tricks import sliding_window_view
            n = np.pad(n, 2, mode="wrap")
            n = sliding_window_view(n, (5, 5)).reshape(256, 256, 25).mean(-1) * 2.2
            img = np.asarray(base)[None, None] * (1 + n[..., None])
            Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(p)
        out[name] = p
    return out


def assets_xml():
    t = textures()
    f = {k: v.replace("\\", "/") for k, v in t.items()}
    return (f'<texture name="rt_wood" type="2d" file="{f["wood"]}"/>'
            f'<material name="rt_wood" texture="rt_wood" texrepeat="1 1" specular="0.25" shininess="0.35"/>'
            f'<texture name="rt_paint" type="2d" file="{f["paint"]}"/>'
            f'<material name="rt_paint" texture="rt_paint" texrepeat="4 2" texuniform="true" specular="0.05" shininess="0.1"/>'
            f'<texture name="rt_concrete" type="2d" file="{f["concrete"]}"/>'
            f'<material name="rt_concrete" texture="rt_concrete" texrepeat="1 1" texuniform="true" specular="0.08" shininess="0.1"/>')


# ---------------------------------------------------------------- pieces, in the room frame
def box(name, size, pos, yaw=0.0, rgba=None, mat=None, kind="phys", group=None):
    return {"name": name, "type": "box", "size": list(size), "pos": list(pos), "yaw_deg": yaw, "rgba": rgba,
            "mat": mat, "kind": kind, "group": group}


def wall(name, x0, y0, x1, y1, height):
    cx, cy, L = (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0)
    yaw = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return [box(name, [L / 2 + WT, WT, height / 2], [cx, cy, height / 2], yaw, mat="rt_paint"),
            box(name + "_base", [L / 2 + WT + 0.004, WT + 0.012, 0.045], [cx, cy, 0.045], yaw, rgba=BASE, kind="deco")]


def crate(name, cx, cy, half, rgba, z0=0.0):
    """A box on the floor (or on a raised floor z0 high): a strip of tape over the top and down two faces, a label on
    two faces."""
    tape = "0.78 0.68 0.48 1"
    return [box(name, [half, half, half], [cx, cy, z0 + half], rgba=rgba),
            box(name + "_tape", [half + 0.002, 0.03, half + 0.002], [cx, cy, z0 + half], rgba=tape, kind="deco"),
            box(name + "_lab1", [0.07, half + 0.002, 0.045], [cx - half * 0.35, cy, z0 + half * 1.15],
                rgba="0.95 0.95 0.93 1", kind="deco"),
            box(name + "_lab2", [half + 0.002, 0.06, 0.04], [cx, cy + half * 0.45, z0 + half * 0.8],
                rgba="0.95 0.95 0.93 1", kind="deco")]


def shelf(name, x0, x1, cy, rng, depth=0.5, h=0.9):
    """A double-sided stocked shelf: the solid block physics uses (hidden), drawn as uprights, boards, a back panel
    and goods of many sizes and colours."""
    L = x1 - x0
    out = [box(name, [L / 2, depth / 2, h / 2], [(x0 + x1) / 2, cy, h / 2], rgba="0.3 0.3 0.3 1", kind="hidden")]
    for z in (0.02, 0.45, 0.88):
        out.append(box(f"{name}_board{z}", [L / 2, depth / 2, 0.02], [(x0 + x1) / 2, cy, z], rgba=BOARD, kind="deco"))
    out.append(box(f"{name}_back", [L / 2, 0.01, h / 2 - 0.02], [(x0 + x1) / 2, cy, h / 2], rgba="0.55 0.56 0.58 1",
                   kind="deco"))
    n_sec = 4
    for i in range(n_sec + 1):
        x = x0 + 0.02 + (L - 0.04) * i / n_sec
        for sy in (-1, 1):
            out.append(box(f"{name}_up{i}{sy}", [0.02, 0.02, h / 2 + 0.03], [x, cy + sy * (depth / 2 - 0.02), h / 2 + 0.03],
                           rgba=RACK, kind="deco"))
    k = 0
    for z0 in (0.04, 0.47, 0.90):
        for sy in (-1, 1):
            x = x0 + 0.06
            while x < x1 - 0.3:
                w = float(rng.uniform(0.14, 0.34))
                d_ = float(rng.uniform(0.12, 0.22))
                hh = float(rng.uniform(0.10, 0.36 if z0 < 0.8 else 0.28))
                if rng.random() < 0.85:
                    out.append(box(f"{name}_g{k}", [w / 2, d_ / 2, hh / 2],
                                   [x + w / 2, cy + sy * (depth / 2 - d_ / 2 - 0.01), z0 + hh / 2],
                                   rgba=GOODS[int(rng.integers(len(GOODS)))], kind="deco"))
                    k += 1
                x += w + float(rng.uniform(0.02, 0.12))
    return out


def door_decor(width, half_h, thick=0.03):
    """Pieces on the door panel, in the door body's frame (panel along +x from the hinge, centre at mid height)."""
    zc = 0.01 + half_h                          # the body's height above the floor
    out = []
    for sy in (-1, 1):
        yf = sy * (thick / 2 + 0.004)
        for z0, z1 in ((0.15, 0.95), (1.10, 1.85)):
            zz0, zz1 = min(z0, 2 * half_h - 0.2), min(z1, 2 * half_h - 0.1)
            out.append(box(f"panel{sy}{z0}", [width / 2 - 0.12, 0.004, (zz1 - zz0) / 2], [width / 2, yf, (zz0 + zz1) / 2 - zc],
                           rgba="0.56 0.40 0.27 1", kind="deco"))
        yh = sy * (thick / 2 + 0.03)
        out.append({"name": f"rose{sy}", "type": "cylinder", "size": [0.028, 0.012], "pos": [width - 0.075, sy * (thick / 2 + 0.012), 1.0 - zc],
                    "euler_x": 90.0, "rgba": "0.78 0.78 0.76 1", "kind": "deco"})
        out.append(box(f"lever{sy}", [0.06, 0.012, 0.011], [width - 0.075 - 0.05, yh, 1.0 - zc], rgba="0.80 0.80 0.78 1",
                       kind="deco"))
    return out


def rooms():
    rng = np.random.default_rng(11)
    H_ROOM, H_WH = 2.4, 3.0
    door_room = []
    for args in (("south", 0, 0, 6, 0), ("west", 0, 0, 0, 4), ("east", 6, 0, 6, 4), ("north_a", 0, 4, 3.6, 4),
                 ("north_b", 4.5, 4, 6, 4), ("hall_sw", -2, 4, 0, 4), ("hall_se", 6, 4, 8, 4),
                 ("hall_n", -2, 6, 8, 6), ("hall_w", -2, 4, -2, 6), ("hall_e", 8, 4, 8, 6)):
        door_room += wall(*args, height=H_ROOM)
    # over the doorway: the wall goes on above 2.03 m (out of any robot's reach), with a frame round the opening
    door_room.append(box("north_header", [0.45, WT, (H_ROOM - 2.03) / 2], [4.05, 4.0, (H_ROOM + 2.03) / 2], mat="rt_paint"))
    for x in (3.61, 4.49):
        door_room.append(box(f"jamb{x}", [0.03, WT + 0.02, 1.025], [x, 4.0, 1.025], rgba=TRIM, kind="deco"))
    door_room.append(box("jamb_top", [0.47, WT + 0.02, 0.03], [4.05, 4.0, 2.05], rgba=TRIM, kind="deco"))
    doors = [{"name": "door", "hinge": [3.64, 4.0], "width": 0.82, "yaw_deg": 0.0, "open_deg": 110.0,
              "mass": 1.0, "damping": 0.1, "closer": 0.5, "half_h": 1.0, "deco": door_decor(0.82, 1.0)}]
    warehouse = []
    for args in (("w_s", 0, 0, 10, 0), ("w_w", 0, 0, 0, 8), ("w_e", 10, 0, 10, 8), ("w_n", 0, 8, 10, 8)):
        warehouse += wall(*args, height=H_WH)
    for nm, y in (("row_a", 2.0), ("row_b", 4.0), ("row_c", 6.0)):
        warehouse += shelf(nm, 2.0, 7.5, y, rng)
    warehouse += crate("orange_box", 5.0, 5.0, 0.15, "0.95 0.48 0.08 1")
    warehouse += crate("blue_box", 4.0, 3.0, 0.15, "0.20 0.38 0.85 1")
    warehouse += crate("grey_box", 8.8, 6.8, 0.15, "0.55 0.55 0.55 1")
    yard = []
    for args in (("y_s", 0, 0, 10, 0), ("y_w", 0, 0, 0, 6), ("y_e", 10, 0, 10, 6), ("y_n", 0, 6, 10, 6)):
        yard += wall(*args, height=2.0)
    edges = [0.0] + [v for tr in TRENCHES for v in tr] + [10.0]
    for k in range(0, len(edges), 2):
        x0, x1 = edges[k], edges[k + 1]
        yard.append(box(f"slab{k // 2}", [(x1 - x0) / 2, 3.0, PIT / 2], [(x0 + x1) / 2, 3.0, -PIT / 2],
                        rgba="0.60 0.59 0.56 1", kind="floor"))
    for i, (wy0, wy1) in WAYS.items():                 # floor over a trench's end: a way round
        x0, x1 = TRENCHES[i]
        yard.append(box(f"way{i}", [(x1 - x0) / 2, (wy1 - wy0) / 2, PIT / 2], [(x0 + x1) / 2, (wy0 + wy1) / 2,
                                                                               -PIT / 2],
                        rgba="0.60 0.59 0.56 1", kind="floor"))
    yard += crate("blue_box", 2.0, 4.8, 0.15, "0.20 0.38 0.85 1")
    yard += crate("green_box", 5.2, 1.3, 0.15, "0.20 0.62 0.28 1")
    yard += crate("orange_box", 8.6, 3.0, 0.15, "0.95 0.48 0.08 1")
    ledge = []
    for args in (("l_s", 0, 0, 10, 0), ("l_w", 0, 0, 0, 6), ("l_e", 10, 0, 10, 6), ("l_n", 0, 6, 10, 6)):
        ledge += wall(*args, height=2.0)
    for k, (x0, x1, h) in enumerate(LEDGES):          # raised floor across the room: a step up at x0
        ledge.append(box(f"ledge{k}", [(x1 - x0) / 2, 3.0, h / 2], [(x0 + x1) / 2, 3.0, h / 2],
                         rgba="0.56 0.57 0.60 1", kind="floor"))
        ledge.append(box(f"ledge{k}_nose", [0.012, 3.0, 0.0005], [x0 + 0.012, 3.0, h + 0.0005],
                         rgba="0.80 0.74 0.30 1", kind="deco"))     # a painted strip along the step's edge
    hl = LEDGES[0][2]
    ledge += crate("blue_box", 2.0, 4.8, 0.15, "0.20 0.38 0.85 1")
    ledge += crate("green_box", 6.2, 1.3, 0.15, "0.20 0.62 0.28 1", z0=hl)
    ledge += crate("orange_box", 8.6, 3.0, 0.15, "0.95 0.48 0.08 1", z0=hl)
    terrace = []                                       # a step up, then a trench on the raised floor (terrace)
    for args in (("t_s", 0, 0, 10, 0), ("t_w", 0, 0, 0, 6), ("t_e", 10, 0, 10, 6), ("t_n", 0, 6, 10, 6)):
        terrace += wall(*args, height=2.0)
    sx, rise, (tx0, tx1), (wy0, wy1) = TERRACE["step_x"], TERRACE["rise"], TERRACE["trench"], TERRACE["way"]
    hz = (rise + PIT) / 2                              # raised slabs reach from the pit floor to the raised level
    terrace.append(box("t_low", [sx / 2, 3.0, PIT / 2], [sx / 2, 3.0, -PIT / 2], rgba="0.60 0.59 0.56 1",
                       kind="floor"))
    terrace.append(box("t_high_a", [(tx0 - sx) / 2, 3.0, hz], [(sx + tx0) / 2, 3.0, rise - hz],
                       rgba="0.56 0.57 0.60 1", kind="floor"))
    terrace.append(box("t_high_b", [(10.0 - tx1) / 2, 3.0, hz], [(tx1 + 10.0) / 2, 3.0, rise - hz],
                       rgba="0.56 0.57 0.60 1", kind="floor"))
    terrace.append(box("t_way", [(tx1 - tx0) / 2, (wy1 - wy0) / 2, hz], [(tx0 + tx1) / 2, (wy0 + wy1) / 2, rise - hz],
                       rgba="0.56 0.57 0.60 1", kind="floor"))
    terrace.append(box("t_nose", [0.012, 3.0, 0.0005], [sx + 0.012, 3.0, rise + 0.0005], rgba="0.80 0.74 0.30 1",
                       kind="deco"))                   # a painted strip along the step's edge, as in the ledge room
    terrace += crate("blue_box", 2.0, 4.8, 0.15, "0.20 0.38 0.85 1")
    terrace += crate("green_box", 6.0, 4.6, 0.15, "0.20 0.62 0.28 1", z0=rise)
    terrace += crate("blue_box_up", 8.6, 4.5, 0.15, "0.20 0.38 0.85 1", z0=rise)
    return {"door_room": {"pieces": door_room, "doors": doors}, "warehouse": {"pieces": warehouse, "doors": []},
            "yard": {"pieces": yard, "doors": [], "pit": PIT}, "ledge": {"pieces": ledge, "doors": []},
            "terrace": {"pieces": terrace, "doors": [], "pit": PIT}}


TRENCHES = [(3.60, 3.75), (6.60, 6.80)]            # the yard's trenches: x from, x to (across the room)
WAYS = {1: (5.0, 6.0)}                              # trench index -> y span where floor covers it (a way round)
PIT = 0.4
LEDGES = [(4.6, 10.0, 0.07)]                        # the ledge room's raised floor: x from, x to, height
TERRACE = {"step_x": 4.6, "rise": 0.07, "trench": (7.00, 7.15), "way": (0.0, 1.0)}   # the terrace room (terrace)


# ---------------------------------------------------------------- the XML, in the world frame
EXTRA = {}                                         # rooms registered at run time (imagination's believed features)


def scene_xml(body_xml, q0, room, start):
    """body_xml + the room placed so the robot (settled at q0) starts at `start` = (x, y, yaw_deg) in the room frame.
    Returns the XML and the names of the scene's physics objects (geom 'scene_<name>')."""
    R = EXTRA[room] if room in EXTRA else rooms()[room]
    sx, sy, syaw = start
    x0, y0 = float(q0[0]), float(q0[1])
    w, qx, qy, qz = (float(v) for v in q0[3:7])
    h0 = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    a = math.radians(-syaw)
    ca, sa = math.cos(a), math.sin(a)
    c0, s0 = math.cos(h0), math.sin(h0)

    def place(x, y, yaw_deg):
        dx, dy = x - sx, y - sy
        px, py = ca * dx - sa * dy, sa * dx + ca * dy           # the start frame
        wx, wy = x0 + c0 * px - s0 * py, y0 + s0 * px + c0 * py
        return wx, wy, h0 + math.radians(yaw_deg - syaw)

    def geom_xml(pc, x, y, z, yaw, prefix):
        kind = pc.get("kind", "phys")
        nm = f'{prefix}{pc["name"]}'
        look = f'material="{pc["mat"]}"' if pc.get("mat") else f'rgba="{pc.get("rgba") or "0.62 0.58 0.52 1"}"'
        grp = {"phys": 0, "deco": 2, "hidden": 3, "floor": 0}[kind]
        bits = "" if kind != "deco" else ' contype="0" conaffinity="0" mass="0"'
        if pc["type"] == "cylinder":
            ex = math.radians(pc.get("euler_x", 0.0))
            # yaw about z, then the cylinder's own tilt about x: a quaternion product (body files compile radians)
            qa = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            qb = (math.cos(ex / 2), math.sin(ex / 2), 0.0, 0.0)
            q = (qa[0] * qb[0] - qa[3] * qb[3] * 0, qa[0] * qb[1], qa[3] * qb[1], qa[3] * qb[0])
            quat = f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"
        else:
            quat = f"{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"
        size = " ".join(f"{float(v):.4f}" for v in pc["size"])
        return (f'<geom name="{nm}" type="{pc["type"]}" size="{size}" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{quat}" '
                f'{look} group="{grp}"{bits}/>')

    geoms, names = [], []
    for pc in R["pieces"]:
        wx, wy, wyaw = place(pc["pos"][0], pc["pos"][1], pc.get("yaw_deg", 0.0))
        pre = "floor_" if pc.get("kind") == "floor" else \
            ("scene_" if pc.get("kind", "phys") in ("phys", "hidden") else "deco_")
        geoms.append(geom_xml(pc, wx, wy, pc["pos"][2], wyaw, pre))
        if pre == "scene_":
            names.append(pc["name"])
    excl, n_door = [], 0
    for dr in R["doors"]:
        wx, wy, wyaw = place(dr["hinge"][0], dr["hinge"][1], dr["yaw_deg"])
        qw, qz_ = math.cos(wyaw / 2), math.sin(wyaw / 2)
        wd, t, hz = float(dr["width"]), float(dr.get("thick", 0.03)), float(dr["half_h"])
        hi = math.radians(float(dr.get("open_deg", 110.0)))
        inner = [f'<joint name="scene_hinge_{dr["name"]}" type="hinge" axis="0 0 1" range="0 {hi:.4f}" '
                 f'damping="{float(dr.get("damping", 0.05))}" stiffness="{float(dr.get("closer", 0.0))}" '
                 f'springref="0" armature="0.002" frictionloss="0.02"/>',
                 f'<geom name="scene_{dr["name"]}" type="box" size="{wd / 2 - 0.005:.4f} {t / 2} {hz}" '
                 f'pos="{wd / 2:.4f} 0 0" mass="{float(dr.get("mass", 0.4))}" material="rt_wood" group="0"/>']
        for pc in dr.get("deco", []):
            inner.append(geom_xml(pc, pc["pos"][0], pc["pos"][1], pc["pos"][2], 0.0, f"deco_{dr['name']}_"))
        geoms.append(f'<body name="scene_door_{dr["name"]}" pos="{wx:.5f} {wy:.5f} {0.01 + hz:.4f}" '
                     f'quat="{qw:.6f} 0 0 {qz_:.6f}">' + "".join(inner) + "</body>")
        excl.append(f'<exclude body1="world" body2="scene_door_{dr["name"]}"/>')
        names.append(dr["name"])
        n_door += 1
    xml = body_xml
    if R.get("pit"):                                 # the floor plane is the trenches' bottom; slabs are the floor
        assert xml.count('<geom name="floor" type="plane"') == 1
        xml = xml.replace('<geom name="floor" type="plane"', f'<geom name="floor" type="plane" pos="0 0 {-R["pit"]}"')
    assert xml.count("</worldbody>") == 1 and xml.count("</asset>") == 1
    xml = xml.replace("</asset>", assets_xml() + "\n</asset>")
    xml = xml.replace("</worldbody>", "\n".join(geoms) + "\n</worldbody>")
    if n_door:
        assert xml.count("<contact>") == 1
        xml = xml.replace("<contact>", "<contact>\n" + "\n".join(excl))
        import re
        xml = re.sub(r'(<key [^>]*qpos=")([^"]*)(")', lambda mm: mm.group(1) + mm.group(2) + " 0" * n_door
                     + mm.group(3), xml)
    return xml, names, [dr["name"] for dr in R["doors"]]
