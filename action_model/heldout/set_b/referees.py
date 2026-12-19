"""Rooms and referees for actions 9 to 16 (set B), written from the action words only."""
import copy
import math

# ---------------------------------------------------------------------------
# Request words, verbatim
# ---------------------------------------------------------------------------
TASKS = {
    "9": "Sit on the mark and stay there while I count to three.",
    "10": "Drop your front end low, keep your back end up, and hold it.",
    "11": "Stay where you are when I bump you.",
    "12": "Knock the top block off the tower with one leg and leave the bottom two standing.",
    "13": "Bow, sit, and bow again, holding each for three seconds, without leaving the mat.",
    "14": "Knock down all three bottles without moving your feet more than a step.",
    "15": "Knock the top block off the tower, then play bow, then sit.",
    "16": "Get on the see-saw, hold it tilted until it has been down at one end for three seconds, then get off.",
}


# ---------------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------------
def _flat_mark(name, cx, cy, half):
    # painted mark: visual only, lies on the floor
    return {"name": name, "shape": "box", "size": [half, half, 0.001],
            "pos": [cx, cy, 0.0], "fixed": True, "visual": True}


def _tower_room():
    # Used by action 12 and again by action 15 ("the same tower and rug").
    objs = [_flat_mark("rug", 0.4, 0.0, 0.25)]  # CHOICE: tower centre 0.4 m ahead of the origin, rug centred under it
    for nm, z in (("cube_bottom", 0.05), ("cube_middle", 0.15), ("cube_top", 0.25)):
        objs.append({"name": nm, "shape": "box", "size": [0.05, 0.05, 0.05],
                     "pos": [0.4, 0.0, z], "fixed": False,
                     "mass": 0.2})  # CHOICE: 0.2 kg per 10 cm cube (light wood or foam), default friction
    return {"objects": objs}


# See-saw geometry (all CHOICES unless the words fix them):
#   board 1.2 m long (words), along x; 0.4 m wide, 0.02 m thick; pivot 0.15 m high (words) at its centre.
#   Board centre x = 0.9 so the near end is 0.3 m ahead of the robot.
_SS_X = 0.9
_SS_STOP_H = 0.03       # CHOICE: stop top 3 cm above the floor
# Fixed and jointed objects do not touch each other in this simulator, so a floor stop could never
# stop the board. The hinge range is therefore set to the angle where the board's end corner would
# reach the stop top: sin(theta) = (0.15 - 0.03) / 0.6 = 0.2, theta = 11.54 degrees. Stops are still
# listed as real fixed boxes under each end, as the words say.
_SS_LIMIT = 11.5

ROOMS = {
    "9": {"objects": [
        _flat_mark("mark", 0.4, 0.0, 0.3),  # CHOICE: 0.6 m square mark centred 0.4 m ahead (words give no place; robot must go onto it)
    ]},
    "10": {"objects": [
        _flat_mark("mat", 0.5, 0.0, 0.5),  # CHOICE: 1 m square painted mat centred 0.5 m ahead
    ]},
    "11": {"objects": [
        _flat_mark("patch", 0.0, 0.0, 1.0),  # CHOICE: 2 m x 2 m patch centred on the start point
    ], "pushes": [
        {"t": 1.0, "duration": 1.0,  # CHOICE: starts 1 s after the command; duration 1 s is in the words
         "force": [0.0, 15.0, 0.0]},  # 15 N lateral is in the words; CHOICE: toward +y (robot's left)
    ]},
    "12": _tower_room(),
    "13": {"objects": [
        _flat_mark("mat", 0.0, 0.0, 0.5),  # CHOICE: 1 m square painted mat centred under the start (robot must not leave it)
    ]},
    "14": {"objects": [
        # CHOICE: bottles stand upright in a row across y at x = 0.5 (centre), 0.3 m tall, radius 4 cm,
        # 0.1 kg each (light plastic with a little water). "15 cm apart" read as a 15 cm gap between
        # bottle walls, so centres are 0.08 + 0.15 = 0.23 m apart.
        {"name": "bottle_left", "shape": "cylinder", "size": [0.04, 0.15], "pos": [0.5, 0.23, 0.15],
         "fixed": False, "mass": 0.1},
        {"name": "bottle_mid", "shape": "cylinder", "size": [0.04, 0.15], "pos": [0.5, 0.0, 0.15],
         "fixed": False, "mass": 0.1},
        {"name": "bottle_right", "shape": "cylinder", "size": [0.04, 0.15], "pos": [0.5, -0.23, 0.15],
         "fixed": False, "mass": 0.1},
    ]},
    "15": _tower_room(),
    "16": {"objects": [
        {"name": "seesaw_pivot", "shape": "box", "size": [0.04, 0.1, 0.075],  # CHOICE: slim fulcrum block 0.15 m high
         "pos": [_SS_X, 0.0, 0.075], "fixed": True},
        {"name": "seesaw_board", "shape": "box", "size": [0.6, 0.2, 0.01],  # 1.2 m long (words); CHOICE: 0.4 m wide, 2 cm thick
         "pos": [_SS_X, 0.0, 0.16], "fixed": False,
         "mass": 2.0,  # CHOICE
         "joint": {"type": "hinge", "axis": [0, 1, 0], "anchor": [_SS_X, 0.0, 0.15],
                   "range": [-_SS_LIMIT, _SS_LIMIT],  # CHOICE: limits stand in for the stops (see note above)
                   "stiffness": 0.0,  # CHOICE: no spring, a plain balanced see-saw
                   "damping": 2.0}},  # CHOICE: light damping so it does not ring
        {"name": "seesaw_stop_near", "shape": "box", "size": [0.05, 0.2, _SS_STOP_H / 2],  # CHOICE size
         "pos": [_SS_X - 0.55, 0.0, _SS_STOP_H / 2], "fixed": True},
        {"name": "seesaw_stop_far", "shape": "box", "size": [0.05, 0.2, _SS_STOP_H / 2],
         "pos": [_SS_X + 0.55, 0.0, _SS_STOP_H / 2], "fixed": True},
    ]},
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
PARTS = ("trunk", "FL", "FR", "HL", "HR")
FEET = ("FL", "FR", "HL", "HR")
EPS = 1e-9


def _frames(rec):
    return len(rec["t"])


def _contact_index(rec):
    """Per frame: dict robot part -> set of other names touched."""
    if "_cidx" in rec:
        return rec["_cidx"]
    out = []
    for frame in rec["contacts"]:
        d = {p: set() for p in PARTS}
        for pair in frame:
            a, b = pair[0], pair[1]
            if a in d:
                d[a].add(b)
            elif b in d:
                d[b].add(a)
        out.append(d)
    rec["_cidx"] = out
    return out


def _on_floor(rec, i, part):
    return "floor" in _contact_index(rec)[i][part]


def _touch(rec, i, part, name):
    return name in _contact_index(rec)[i][part]


def _find_window(rec, pred, start, dur):
    """Earliest window of consecutive frames (index >= start) all satisfying pred and spanning dur seconds
    (t[end] - t[first] >= dur). Returns (first, end) or None."""
    t = rec["t"]
    first = None
    for i in range(start, _frames(rec)):
        if pred(i):
            if first is None:
                first = i
            if t[i] - t[first] >= dur - EPS:
                return first, i
        else:
            first = None
    return None


def _room_obj(rec, name):
    for o in rec["room"]["objects"]:
        if o["name"] == name:
            return o
    raise KeyError(name)


def _dist_xy(x0, y0, x1, y1):
    return math.hypot(x1 - x0, y1 - y0)


def _tilt_deg(roll, pitch):
    c = math.cos(math.radians(roll)) * math.cos(math.radians(pitch))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _bow(rec, i):
    # bow: front feet on the floor, hind feet raised (not touching the floor)
    return (_on_floor(rec, i, "FL") and _on_floor(rec, i, "FR")
            and not _on_floor(rec, i, "HL") and not _on_floor(rec, i, "HR"))


def _sit(rec, i):
    # sit: hind feet on the floor, front feet raised
    return (_on_floor(rec, i, "HL") and _on_floor(rec, i, "HR")
            and not _on_floor(rec, i, "FL") and not _on_floor(rec, i, "FR"))


def _feet_within(rec, limit, last_t=None):
    """All feet stay within limit (horizontal) of their frame-0 position, over frames with t <= last_t."""
    t = rec["t"]
    for f in FEET:
        fx, fy = rec["feet"][f]["x"], rec["feet"][f]["y"]
        for i in range(_frames(rec)):
            if last_t is not None and t[i] > last_t + EPS:
                break
            if _dist_xy(fx[0], fy[0], fx[i], fy[i]) > limit:
                return False, f
    return True, None


def _top_cube_landing(rec):
    """First frame where cube_top touches the floor at least 0.25 m (horizontal) from the tower axis."""
    tower = _room_obj(rec, "cube_bottom")["pos"]
    c = rec["objects"]["cube_top"]
    for i in range(_frames(rec)):
        touching = False
        for pair in rec["contacts"][i]:
            if "cube_top" in pair and "floor" in pair:
                touching = True
                break
        if touching and _dist_xy(tower[0], tower[1], c["x"][i], c["y"][i]) >= 0.25 - EPS:
            return i
    return None


# ---------------------------------------------------------------------------
# Referees
# ---------------------------------------------------------------------------
def referee_9(rec):
    if rec["fell"]:
        return False, "fell"
    mark = _room_obj(rec, "mark")
    mx, my, h = mark["pos"][0], mark["pos"][1], mark["size"][0]
    tr = rec["trunk"]

    def pred(i):
        return (_on_floor(rec, i, "HL") and _on_floor(rec, i, "HR")
                and not _on_floor(rec, i, "FL") and not _on_floor(rec, i, "FR")
                and tr["pitch"][i] >= 25.0
                and abs(tr["x"][i] - mx) <= h and abs(tr["y"][i] - my) <= h)
    # AMBIGUITY: "for 3 s" = any one unbroken 3 s window; "front feet off the floor" = no floor contact.
    w = _find_window(rec, pred, 0, 3.0)
    if w is None:
        return False, "no 3 s hold of rear feet down, front feet up, pitch >= 25 deg, centre on mark"
    return True, "held sit on the mark from t=%.2f to %.2f" % (rec["t"][w[0]], rec["t"][w[1]])


def referee_10(rec):
    if rec["fell"]:
        return False, "fell"
    tr = rec["trunk"]
    fz = rec["feet"]

    def pred(i):
        return (_on_floor(rec, i, "FL") and _on_floor(rec, i, "FR")
                and tr["top"][i] < 0.20
                and fz["HL"]["z"][i] >= 0.10 and fz["HR"]["z"][i] >= 0.10)
    w = _find_window(rec, pred, 0, 3.0)
    if w is None:
        return False, "no 3 s hold of front feet down, trunk top < 0.20, hind feet >= 0.10 m up"
    return True, "held front-low pose from t=%.2f to %.2f" % (rec["t"][w[0]], rec["t"][w[1]])


def referee_11(rec):
    if rec["fell"]:
        return False, "fell"
    t = rec["t"]
    tr = rec["trunk"]
    pushes = rec["room"].get("pushes") or []
    if pushes:
        p_start = min(p["t"] for p in pushes)
        p_end = max(p["t"] + p["duration"] for p in pushes)
    else:
        p_start = p_end = 0.0
    n = _frames(rec)
    after = [i for i in range(n) if t[i] >= p_end - EPS]
    if not after:
        return False, "record ends before the push ends"
    # AMBIGUITY: "After the push ... moves less than 0.10 m from its start" read as: from the end of the
    # push on, the trunk centre is always within 0.10 m (horizontal) of where it was at frame 0.
    for i in after:
        if _dist_xy(tr["x"][0], tr["y"][0], tr["x"][i], tr["y"][i]) >= 0.10:
            return False, "moved 0.10 m or more from start after the push (t=%.2f)" % t[i]
    # No body part other than the feet touches the floor: only the trunk can break this. Whole try.
    for i in range(n):
        if _on_floor(rec, i, "trunk"):
            return False, "trunk touched the floor at t=%.2f" % t[i]
    # Standing again within 5 s of the push ending. CHOICE of "standing": four feet on the floor,
    # trunk centre within 0.04 m of stand_z or higher, roll and pitch within 15 degrees.
    for i in after:
        if t[i] > p_end + 5.0 + EPS:
            break
        if (all(_on_floor(rec, i, f) for f in FEET)
                and tr["z"][i] >= rec["stand_z"] - 0.04
                and abs(tr["roll"][i]) <= 15.0 and abs(tr["pitch"][i]) <= 15.0):
            return True, "stayed put and standing at t=%.2f (push ended %.2f)" % (t[i], p_end)
    return False, "not standing within 5 s after the push"


def referee_12(rec):
    if rec["fell"]:
        return False, "fell"
    room = rec["room"]
    ob = rec["objects"]
    n = _frames(rec)
    tower = _room_obj(rec, "cube_bottom")["pos"]
    # top cube ends on the floor (CHOICE: centre below 0.08 m, a resting 10 cm cube is at 0.05 to 0.07)
    # at least 0.25 m (horizontal, from the tower axis) from the tower
    top = ob["cube_top"]
    zt = top["z"][-1]
    d = _dist_xy(tower[0], tower[1], top["x"][-1], top["y"][-1])
    if zt >= 0.08:
        return False, "top cube not on the floor at the end (z=%.2f)" % zt
    if d < 0.25:
        return False, "top cube only %.2f m from the tower" % d
    # AMBIGUITY: "stay within 2 cm of where they were" read as: at every frame, 3D centre distance <= 0.02.
    for nm in ("cube_bottom", "cube_middle"):
        p0 = _room_obj(rec, nm)["pos"]
        o = ob[nm]
        for i in range(n):
            dd = math.sqrt((o["x"][i] - p0[0]) ** 2 + (o["y"][i] - p0[1]) ** 2 + (o["z"][i] - p0[2]) ** 2)
            if dd > 0.02 + EPS:
                return False, "%s moved %.3f m" % (nm, dd)
    # a robot foot touched the top cube (the trunk does not count)
    for i in range(n):
        for f in FEET:
            if _touch(rec, i, f, "cube_top"):
                return True, "foot knocked top cube %.2f m away, bottom two stayed" % d
    return False, "no foot touched the top cube"


def referee_13(rec):
    if rec["fell"]:
        return False, "fell"
    tr = rec["trunk"]
    # "within 0.20 m of its start" read as: horizontal distance, at every frame of the try.
    for i in range(_frames(rec)):
        if _dist_xy(tr["x"][0], tr["y"][0], tr["x"][i], tr["y"][i]) > 0.20 + EPS:
            return False, "trunk left the 0.20 m circle at t=%.2f" % rec["t"][i]
    # "in order": greedy earliest bow, then sit after it, then bow after that (each a >= 3 s unbroken hold).
    pos = 0
    for nm, pr in (("bow", _bow), ("sit", _sit), ("second bow", _bow)):
        w = _find_window(rec, lambda i, pr=pr: pr(rec, i), pos, 3.0)
        if w is None:
            return False, "no 3 s hold of the %s in order" % nm
        pos = w[1] + 1
    return True, "bow, sit, bow each held 3 s, trunk within 0.20 m"


def referee_14(rec):
    if rec["fell"]:
        return False, "fell"
    t = rec["t"]
    ob = rec["objects"]
    names = ("bottle_left", "bottle_mid", "bottle_right")
    last = max(i for i in range(_frames(rec)) if t[i] <= 5.0 + EPS)
    # AMBIGUITY: feet must stay within 0.20 m (horizontal, from frame 0) at every frame of the first 5 s.
    ok, f = _feet_within(rec, 0.20, 5.0)
    if not ok:
        return False, "foot %s moved more than 0.20 m" % f

    def down(nm, i):
        o = ob[nm]
        p0 = _room_obj(rec, nm)["pos"]
        on_side = _tilt_deg(o["roll"][i], o["pitch"][i]) >= 75.0   # CHOICE: "on its side" = axis 75+ deg from vertical
        far = _dist_xy(p0[0], p0[1], o["x"][i], o["y"][i]) > 0.20
        return on_side or far
    # AMBIGUITY: "within 5 s, all three" read as: some frame at t <= 5 s where all three satisfy it at once.
    for i in range(last + 1):
        if all(down(nm, i) for nm in names):
            return True, "all three bottles down or displaced by t=%.2f, feet stayed" % t[i]
    return False, "not all three bottles down within 5 s"


def referee_15(rec):
    if rec["fell"]:
        return False, "fell"
    # Landing of the top cube >= 0.25 m from the tower (the words ask nothing about which body part hit it,
    # nor about the bottom two cubes, so neither is checked).
    land = _top_cube_landing(rec)
    if land is None:
        return False, "top cube never landed on the floor 0.25 m from the tower"
    # AMBIGUITY: "play bow" has no definition in the words; the bow of action 13 is used (front feet down,
    # hind feet off the floor). Windows start at or after the landing frame.
    w1 = _find_window(rec, lambda i: _bow(rec, i), land, 3.0)
    if w1 is None:
        return False, "no 3 s play bow after the cube landed"
    w2 = _find_window(rec, lambda i: _sit(rec, i), w1[1] + 1, 3.0)
    if w2 is None:
        return False, "no 3 s sit after the play bow"
    # "all feet within 0.30 m of their start": horizontal, every frame of the try.
    ok, f = _feet_within(rec, 0.30)
    if not ok:
        return False, "foot %s moved more than 0.30 m" % f
    return True, "cube landed at t=%.2f, then 3 s bow, then 3 s sit" % rec["t"][land]


def referee_16(rec):
    if rec["fell"]:
        return False, "fell"
    q = rec["objects"]["seesaw_board"]["q"]
    board = "seesaw_board"

    def on_board(i):
        return all(_touch(rec, i, f, board) for f in FEET) and abs(q[i]) > 10.0
    w = _find_window(rec, on_board, 0, 3.0)
    if w is None:
        return False, "no 3 s with all four feet on the board and tilt > 10 deg"
    rng = _room_obj(rec, board)["joint"]["range"]
    for j in range(w[1] + 1, _frames(rec)):
        if not all(_on_floor(rec, j, f) for f in FEET):
            continue
        if any(_touch(rec, j, f, board) for f in FEET):
            continue
        level = abs(q[j]) <= 3.0
        # Floor stops cannot touch the board in this simulator (fixed vs jointed), so "resting on a stop" is
        # read as the joint sitting at its range limit (within 0.5 deg), or an explicit board-stop contact.
        at_stop = (q[j] <= rng[0] + 0.5) or (q[j] >= rng[1] - 0.5)
        if not at_stop:
            for pair in rec["contacts"][j]:
                if board in pair and any(str(x).startswith("seesaw_stop") for x in pair):
                    at_stop = True
        if level or at_stop:
            return True, "held tilt 3 s, then off on the floor at t=%.2f" % rec["t"][j]
    return False, "never all four feet on the floor with board level or on a stop after the hold"


REFEREES = {
    "9": referee_9, "10": referee_10, "11": referee_11, "12": referee_12,
    "13": referee_13, "14": referee_14, "15": referee_15, "16": referee_16,
}


# ---------------------------------------------------------------------------
# Self-test: robot standing still at the start for 10 s
# ---------------------------------------------------------------------------
def _standing_record(room, seconds=10.0):
    dt = 0.02
    n = int(round(seconds / dt)) + 1
    feet0 = {"FL": (0.17, 0.10), "FR": (0.17, -0.10), "HL": (-0.17, 0.10), "HR": (-0.17, -0.10)}
    rec = {
        "dt": dt,
        "t": [i * dt for i in range(n)],
        "trunk": {"x": [0.0] * n, "y": [0.0] * n, "z": [0.27] * n,
                  "roll": [0.0] * n, "pitch": [0.0] * n, "yaw": [0.0] * n,
                  "top": [0.32] * n, "bottom": [0.21] * n},
        "stand_z": 0.27,
        "contacts": [[[f, "floor"] for f in FEET] for _ in range(n)],
        "feet": {f: {"x": [feet0[f][0]] * n, "y": [feet0[f][1]] * n, "z": [0.0] * n} for f in FEET},
        "objects": {},
        "fell": False,
        "room": room,
    }
    for o in room["objects"]:
        if o.get("visual"):
            continue
        d = {"x": [o["pos"][0]] * n, "y": [o["pos"][1]] * n, "z": [o["pos"][2]] * n,
             "roll": [0.0] * n, "pitch": [0.0] * n, "yaw": [0.0] * n}
        if "joint" in o:
            d["q"] = [0.0] * n
        rec["objects"][o["name"]] = d
    return rec


if __name__ == "__main__":
    for k in sorted(ROOMS, key=int):
        room = copy.deepcopy(ROOMS[k])
        rec = _standing_record(room)
        res = REFEREES[k](rec)
        assert isinstance(res, tuple) and len(res) == 2
        assert isinstance(res[0], bool) and isinstance(res[1], str)
        note = ""
        if k == "11":
            note = "  (the synthetic record applies no push, so standing still may pass here)"
        print("action %s: passed=%s reason=%s%s" % (k, res[0], res[1], note))
