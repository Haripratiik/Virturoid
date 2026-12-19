"""Rooms and referees for the eight held-out actions. Built from actions.md and spec.md only."""
import math

TASKS = {
    "1": "Lie down.",
    "2": "Lie down, then get up and stand.",
    "3": "Push the ball onto the mark.",
    "4": "Go under the bar and come out the other side.",
    "5": "Climb up onto the platform, wait, then come down.",
    "6": "Open the door and go through.",
    "7": "Go around the cone and push the crate into the bay.",
    "8": "Stand up on your back legs, press the button, then get back down on all fours.",
}

ROOMS = {
    # 1: flat, empty floor
    "1": {"objects": []},
    # 2: flat, empty floor
    "2": {"objects": []},
    # 3: ball 0.6 m ahead, painted ring 0.8 m beyond the ball
    "3": {"objects": [
        {"name": "ball", "shape": "sphere", "size": [0.075], "pos": [0.6, 0.0, 0.075],  # centre 0.6 m ahead (my choice: centre, not near edge)
         "fixed": False, "mass": 0.2},  # mass 0.2 kg is my choice
        {"name": "target_ring", "shape": "cylinder", "size": [0.15, 0.001],  # 0.3 m diameter; thin disc is my choice
         "pos": [1.4, 0.0, 0.001], "fixed": True, "visual": True,  # 0.8 m beyond the ball centre, on the path (my reading)
         "rgba": [1.0, 0.1, 0.1, 1.0]},
    ]},
    # 4: bar 0.2 m above the floor, 0.1 m thick, on two posts
    "4": {"objects": [
        {"name": "bar", "shape": "box", "size": [0.05, 0.5, 0.05], "pos": [0.8, 0.0, 0.25],  # underside at 0.2 m (my reading of "0.2 m above the floor"); x = 0.8 and length 1.0 m across y are my choices
         "fixed": True},
        {"name": "post_left", "shape": "box", "size": [0.05, 0.03, 0.15], "pos": [0.8, 0.53, 0.15],  # posts just outside the bar ends, up to the bar's top (my choice)
         "fixed": True},
        {"name": "post_right", "shape": "box", "size": [0.05, 0.03, 0.15], "pos": [0.8, -0.53, 0.15],
         "fixed": True},
    ]},
    # 5: 0.6 x 0.6 x 0.2 platform, plain vertical front face
    "5": {"objects": [
        {"name": "platform", "shape": "box", "size": [0.3, 0.3, 0.1], "pos": [0.8, 0.0, 0.1],  # front face at x = 0.5 (my choice); wood friction left at default
         "fixed": True},
    ]},
    # 6: door in a frame
    "6": {"objects": [
        {"name": "door", "shape": "box", "size": [0.02, 0.175, 0.3], "pos": [1.0, 0.0, 0.3],  # 0.35 wide, 0.6 high; 4 cm thick, door plane at x = 1.0 are my choices
         "fixed": True, "mass": 1.0,  # 1 kg is my choice
         "joint": {"type": "hinge", "axis": [0, 0, -1],  # axis -z so that positive angle swings the free edge toward +x (away from the robot); my choice of opening direction
                   "anchor": [1.0, -0.175, 0.3],  # hinge on the robot's right edge (my choice)
                   "range": [0, 110],  # stops closed at 0 and fully open near 110 deg: my choice
                   "stiffness": 0.5,  # light spring, 0.5 N m/rad, my choice
                   "damping": 0.3}},  # my choice
        {"name": "frame_left", "shape": "box", "size": [0.25, 0.02, 0.3], "pos": [1.0, 0.195, 0.3],  # jamb, 0.5 m deep in x; 4 cm thick; no lintel (my choice)
         "fixed": True},
        {"name": "frame_right", "shape": "box", "size": [0.25, 0.02, 0.3], "pos": [1.0, -0.195, 0.3],
         "fixed": True},
    ]},
    # 7: crate, cone, bay
    "7": {"objects": [
        {"name": "crate", "shape": "box", "size": [0.125, 0.125, 0.125], "pos": [1.0, 0.0, 0.125],  # centre 1.0 m ahead (my choice)
         "fixed": False, "mass": 1.0},
        {"name": "cone", "shape": "cylinder", "size": [0.05, 0.075], "pos": [0.0, 0.5, 0.075],  # "start line" taken as x = 0; radius 5 cm is my choice
         "fixed": True},
        {"name": "bay", "shape": "box", "size": [0.2, 0.2, 0.001], "pos": [2.0, 0.0, 0.001],  # centre 1.0 m past the crate centre, on its line (my choice)
         "fixed": True, "visual": True, "rgba": [0.1, 0.4, 1.0, 1.0]},
    ]},
    # 8: button panel on a post
    "8": {"objects": [
        {"name": "post", "shape": "box", "size": [0.03, 0.03, 0.15], "pos": [0.63, 0.0, 0.15],  # 0.3 m high; x = 0.63 is my choice
         "fixed": True},
        {"name": "panel", "shape": "box", "size": [0.02, 0.075, 0.075], "pos": [0.62, 0.0, 0.35],  # 0.15 wide, 0.15 tall (my choice); face (x = 0.60) centred 0.35 m up
         "fixed": True},
        {"name": "button", "shape": "box", "size": [0.01, 0.03, 0.03], "pos": [0.59, 0.0, 0.35],  # 2 cm thick, 6 cm square, sits on the panel face (my choice)
         "fixed": True, "mass": 0.05,
         "joint": {"type": "slide", "axis": [1, 0, 0], "anchor": [0.59, 0.0, 0.35],
                   "range": [0.0, 0.02],  # 2 cm of travel (my choice; words only need 1 cm)
                   "stiffness": 200.0,  # N/m, about 2 N at 1 cm (my choice)
                   "damping": 5.0}},  # my choice
    ]},
}

PARTS = ("trunk", "FL", "FR", "HL", "HR")
FEET = ("FL", "FR", "HL", "HR")


# ---------------------------------------------------------------- helpers
def _obj(rec, name):
    for o in rec["room"]["objects"]:
        if o["name"] == name:
            return o
    raise KeyError(name)


def _floor_parts(rec, i):
    out = set()
    for a, b in rec["contacts"][i]:
        if a in PARTS and b == "floor":
            out.add(a)
        elif b in PARTS and a == "floor":
            out.add(b)
    return out


def _partners(rec, i, name):
    out = set()
    for a, b in rec["contacts"][i]:
        if a == name:
            out.add(b)
        elif b == name:
            out.add(a)
    return out


def _robot_on(rec, i, name):
    return _partners(rec, i, name) & set(PARTS)


def _find_run(rec, ok, dur, start=0, tmax=None):
    """Earliest run of consecutive ok frames spanning at least dur seconds, starting at frame >= start
    and ending by time tmax. Returns (first, last) or None."""
    t = rec["t"]
    N = len(t)
    i = start
    while i < N:
        if tmax is not None and t[i] > tmax + 1e-9:
            return None
        if not ok(i):
            i += 1
            continue
        j = i
        while j < N and ok(j) and (tmax is None or t[j] <= tmax + 1e-9):
            if t[j] - t[i] >= dur - 1e-9:
                return (i, j)
            j += 1
        i = max(j, i + 1)
    return None


def _guard(fn):
    def wrapped(rec):
        if rec.get("fell"):
            return False, "robot fell"
        if not rec["t"]:
            return False, "empty record"
        return fn(rec)
    wrapped.__name__ = fn.__name__
    return wrapped


# ---------------------------------------------------------------- 1
@_guard
def referee_1(rec):
    # Reading: a run of 3 consecutive seconds with the trunk touching the floor and its centre below 0.12 m
    # must be complete by t = 5 s ("within 5 s of the command").
    tr = rec["trunk"]
    ok = lambda i: ("floor" in _partners(rec, i, "trunk")) and tr["z"][i] < 0.12
    r = _find_run(rec, ok, 3.0, 0, 5.0)
    if r:
        return True, "belly on floor, centre < 0.12 m for 3 s by t=%.2f" % rec["t"][r[1]]
    return False, "no 3 s belly-down run (trunk on floor, centre < 0.12) finished within 5 s"


# ---------------------------------------------------------------- 2
@_guard
def referee_2(rec):
    tr = rec["trunk"]
    t = rec["t"]
    p = None
    for i in range(len(t)):
        if t[i] > 15.0 + 1e-9:
            break
        if "floor" in _partners(rec, i, "trunk") and tr["z"][i] < 0.12:
            p = i
            break
    if p is None:
        return False, "phase 1 never reached (trunk on floor, centre < 0.12)"

    def ok(i):
        fp = _floor_parts(rec, i)
        return tr["z"][i] > 0.25 and all(f in fp for f in FEET) and "trunk" not in fp

    r = _find_run(rec, ok, 2.0, p, 15.0)
    if r:
        return True, "lay down at t=%.2f then stood (z>0.25, 4 feet, no trunk contact) 2 s by t=%.2f" % (t[p], t[r[1]])
    return False, "lay down but no 2 s stand (z>0.25, four feet, trunk off floor) by 15 s"


# ---------------------------------------------------------------- 3
@_guard
def referee_3(rec):
    ring = _obj(rec, "target_ring")["pos"]
    far_edge = ring[0] + _obj(rec, "target_ring")["size"][0]
    n = len(rec["t"])
    # ball touched only by robot parts (or the floor)
    for i in range(n):
        for q in _partners(rec, i, "ball"):
            if q not in PARTS and q != "floor":
                return False, "ball touched by %s" % q
    b = rec["objects"]["ball"]
    d = math.hypot(b["x"][-1] - ring[0], b["y"][-1] - ring[1])
    if d > 0.08:
        return False, "ball ends %.2f m from ring centre (> 0.08)" % d
    # Reading: "never on the ring's far side at the end" = at the final frame the trunk centre is not
    # beyond the ring's far edge (x > ring centre x + ring radius).
    if rec["trunk"]["x"][-1] > far_edge:
        return False, "robot ends beyond the ring's far side"
    return True, "ball %.2f m from ring centre, robot not past ring" % d


# ---------------------------------------------------------------- 4
@_guard
def referee_4(rec):
    bar = _obj(rec, "bar")
    bx, by, bz = bar["pos"]
    hx, hy, hz = bar["size"]
    tr = rec["trunk"]
    n = len(rec["t"])
    # bar must be unchanged
    ob = rec["objects"].get("bar")
    if ob is not None:
        for k, v0 in (("x", bx), ("y", by), ("z", bz)):
            if any(abs(v - v0) > 1e-3 for v in ob[k]):
                return False, "bar moved"
    # any contact with the bar fails. Reading: at any time in the try, not only at the end.
    for i in range(n):
        if _robot_on(rec, i, "bar"):
            return False, "touched the bar at t=%.2f" % rec["t"][i]
    # frames where the trunk centre is under the bar (x within its thickness, y within its span);
    # a step that jumps over the thin span counts for both of its frames.
    x0, x1 = bx - hx, bx + hx
    under = [False] * n
    for i in range(n):
        x = tr["x"][i]
        if x0 <= x <= x1 and abs(tr["y"][i] - by) <= hy:
            under[i] = True
        if i + 1 < n:
            xa, xb = x, tr["x"][i + 1]
            if min(xa, xb) < x1 and max(xa, xb) > x0 and abs(tr["y"][i] - by) <= hy:
                under[i] = True
                under[i + 1] = True
    if not any(under):
        return False, "trunk centre never went under the bar"
    for i in range(n):
        if under[i] and tr["top"][i] >= bz - hz:  # bar underside = 0.2 m
            return False, "trunk top %.3f not below 0.2 while under bar" % tr["top"][i]
    # Reading: "more than 0.5 m past the bar" measured from the bar's far edge.
    if tr["x"][-1] <= x1 + 0.5:
        return False, "ends x=%.2f, not > 0.5 m past bar far edge (%.2f)" % (tr["x"][-1], x1 + 0.5)
    return True, "went under with top < 0.2 and ended past bar"


# ---------------------------------------------------------------- 5
@_guard
def referee_5(rec):
    # Conflict kept as written: a standing robot already has its trunk centre above 0.25 and
    # coming "down" needs the centre below 0.12, which is lying down on the floor.
    tr = rec["trunk"]
    t = rec["t"]
    pl = _obj(rec, "platform")
    top_z = pl["pos"][2] + pl["size"][2]
    feet = rec["feet"]

    def on_top(i):
        c = 0
        for a, b in rec["contacts"][i]:
            if a in FEET and b == "platform" and feet[a]["z"][i] >= top_z - 0.03:
                c += 1
        return c

    def up_ok(i):
        return tr["z"][i] > 0.25 and on_top(i) >= 2 and not _floor_parts(rec, i)

    r = _find_run(rec, up_ok, 2.0, 0, 20.0)
    if not r:
        return False, "no 2 s hold on the platform (z>0.25, >=2 feet on top, nothing on floor)"

    def down_ok(i):
        return tr["z"][i] < 0.12 and bool(_floor_parts(rec, i)) and not _partners(rec, i, "platform") & set(PARTS)

    d = _find_run(rec, down_ok, 1.0, r[1] + 1, 20.0)
    if d:
        return True, "held on top to t=%.2f, then down on floor by t=%.2f" % (t[r[1]], t[d[1]])
    return False, "held on top but never came down (z<0.12 on floor, off platform) for 1 s by 20 s"


# ---------------------------------------------------------------- 6
@_guard
def referee_6(rec):
    door = _obj(rec, "door")
    plane_x = door["joint"]["anchor"][0]  # door plane = the hinge axis x
    q = rec["objects"]["door"]["q"]
    tr = rec["trunk"]
    n = len(rec["t"])
    for i in range(n):
        for p in _partners(rec, i, "door"):
            if p not in PARTS:
                return False, "door touched by %s" % p
    if max(q) <= 45.0:
        return False, "door max angle %.1f deg (needs > 45)" % max(q)
    cross = None
    for i in range(n):
        if tr["x"][i] >= plane_x:
            cross = i
            break
    if cross is None:
        return False, "trunk centre never crossed the door plane"
    if tr["x"][-1] < plane_x + 0.5:
        return False, "ends %.2f m past door plane (needs >= 0.5)" % (tr["x"][-1] - plane_x)
    # Reading: "that moment" = the moment the trunk centre crosses the door plane.
    if q[cross] <= 45.0:
        return False, "door at %.1f deg when trunk crossed (needs > 45)" % q[cross]
    return True, "door open %.1f deg at crossing, ended %.2f m past" % (q[cross], tr["x"][-1] - plane_x)


# ---------------------------------------------------------------- 7
@_guard
def referee_7(rec):
    cone = _obj(rec, "cone")
    bay = _obj(rec, "bay")
    crate = _obj(rec, "crate")
    cx, cy, _ = cone["pos"]
    cr = cone["size"][0]
    tr = rec["trunk"]
    n = len(rec["t"])
    # Reading: the crate is on the robot's line (y = 0), so the non-crate side of the cone is y > cone y.
    # "Passes the cone" = at some frame the trunk centre is abeam it (within 0.25 m in x) and beyond
    # the cone's far edge in y. The 0.25 m abeam window is my reading.
    passed = any(abs(tr["x"][i] - cx) <= 0.25 and tr["y"][i] > cy + cr for i in range(n))
    if not passed:
        return False, "trunk centre never passed the cone on its far side"
    c = rec["objects"]["crate"]
    d = math.hypot(c["x"][-1] - bay["pos"][0], c["y"][-1] - bay["pos"][1])
    if d > 0.1:
        return False, "crate ends %.2f m from bay centre (> 0.1)" % d
    # Reading: flat = tilted less than 10 deg and still at its resting height (top above the bay floor).
    half = crate["size"][2]
    if abs(c["roll"][-1]) > 10 or abs(c["pitch"][-1]) > 10 or abs(c["z"][-1] - half) > 0.03:
        return False, "crate not flat at end"
    if "cone" in _partners(rec, n - 1, "crate"):
        return False, "crate touching cone at end"
    return True, "went round cone, crate %.2f m from bay centre, flat, clear of cone" % d


# ---------------------------------------------------------------- 8
@_guard
def referee_8(rec):
    tr = rec["trunk"]
    t = rec["t"]
    n = len(t)
    q = rec["objects"]["button"]["q"]

    rear = None
    for i in range(n):
        if tr["pitch"][i] > 45.0 and _floor_parts(rec, i) == {"HL", "HR"}:
            rear = i
            break
    if rear is None:
        return False, "never reared (pitch > 45 on exactly the two hind feet)"

    press = None
    for i in range(n):
        if q[i] >= 0.01 - 1e-9:
            near = set()
            for k in range(max(0, i - 10), i + 1):
                near |= _partners(rec, k, "button")
            if near & {"FL", "FR", "trunk"}:
                press = i
                break
    if press is None:
        return False, "button never pressed 1 cm by front legs or chest"

    def ok(i):
        fp = _floor_parts(rec, i)
        return all(f in fp for f in FEET) and tr["z"][i] < 0.3

    # Reading: the rear-up frame may be any time; return is any frame within 5 s after the press.
    for i in range(press, n):
        if t[i] - t[press] > 5.0 + 1e-9:
            break
        if ok(i):
            return True, "reared, pressed at t=%.2f, back on four feet at t=%.2f" % (t[press], t[i])
    return False, "pressed but not back on all fours (z<0.3) within 5 s"


REFEREES = {
    "1": referee_1, "2": referee_2, "3": referee_3, "4": referee_4,
    "5": referee_5, "6": referee_6, "7": referee_7, "8": referee_8,
}


# ---------------------------------------------------------------- self-test
def _still_record(room, secs=10.0):
    dt = 0.02
    n = int(round(secs / dt)) + 1
    rec = {"dt": dt, "t": [i * dt for i in range(n)], "stand_z": 0.27, "fell": False, "room": room}
    z = [0.0] * n
    rec["trunk"] = {"x": [0.0] * n, "y": [0.0] * n, "z": [0.27] * n, "roll": z[:], "pitch": z[:], "yaw": z[:],
                    "top": [0.325] * n, "bottom": [0.215] * n}
    rec["contacts"] = [[[f, "floor"] for f in FEET] for _ in range(n)]
    rec["feet"] = {f: {"x": [0.0] * n, "y": [0.0] * n, "z": z[:]} for f in FEET}
    rec["objects"] = {}
    for o in room["objects"]:
        if o.get("visual"):
            continue
        d = {"x": [o["pos"][0]] * n, "y": [o["pos"][1]] * n, "z": [o["pos"][2]] * n,
             "roll": z[:], "pitch": z[:], "yaw": z[:]}
        if "joint" in o:
            d["q"] = z[:]
        rec["objects"][o["name"]] = d
    return rec


if __name__ == "__main__":
    bad = 0
    for k in sorted(TASKS):
        rec = _still_record(ROOMS[k])
        try:
            res = REFEREES[k](rec)
            assert isinstance(res, tuple) and isinstance(res[0], bool) and isinstance(res[1], str)
            print(k, TASKS[k][:30].ljust(30), res)
            if res[0]:
                bad += 1
        except Exception as e:  # noqa
            bad += 1
            print(k, "ERROR", repr(e))
    print("standing-still passes (should be 0):", bad)
