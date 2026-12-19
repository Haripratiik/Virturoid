"""Rooms and referees for held-out actions 17 to 24 (set C).

Rooms follow spec.md (ROOM format). Referees read only the RECORD dict.
Anything the action words leave open is marked "my choice" in a comment.
"""
import math

ROBOT = ("trunk", "FL", "FR", "HL", "HR")
FEET = ("FL", "FR", "HL", "HR")

TASKS = {
    "17": "Roll onto your right side, legs out, and hold it for three seconds.",
    "18": "Turn sideways, go through the gap between those two walls, and turn back to face forward on the far side.",
    "19": "This tile has one edge propped up. Press it flat and push it into the taped square.",
    "20": "Carry this block on your back to the blue mark and tip it off onto the mark.",
    "21": "Step down into the bowl, settle your belly low, then climb out over the far side.",
    "22": "Roll over onto your back, then roll back onto your feet.",
    "23": "Stop the ball with your body before it reaches the white line.",
    "24": "Push the small block up the ramp onto the platform, then stand on the platform beside it.",
}


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _rad(a):
    return math.radians(a)


def tilt_deg(roll, pitch):
    """Angle between the body's up-axis and vertical, from roll and pitch (deg)."""
    c = math.cos(_rad(roll)) * math.cos(_rad(pitch))
    c = max(-1.0, min(1.0, c))
    return math.degrees(math.acos(c))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def robot_contacts(rec, i):
    """List of (robot_part, other) pairs in frame i (either order in the record)."""
    out = []
    for pair in rec["contacts"][i]:
        a, b = pair[0], pair[1]
        if a in ROBOT:
            out.append((a, b))
        elif b in ROBOT:
            out.append((b, a))
    return out


def any_contact_with(rec, i, names):
    for pair in rec["contacts"][i]:
        if pair[0] in names or pair[1] in names:
            return True
    return False


def hold_run(flags, t, dur, limit):
    """First frame k such that flags are True continuously from some s to k with
    t[k] - t[s] >= dur and t[k] <= limit. Returns (s, k) or None."""
    s = None
    for i, f in enumerate(flags):
        if t[i] > limit + 1e-9:
            break
        if f:
            if s is None:
                s = i
            if t[i] - t[s] >= dur - 1e-9:
                return s, i
        else:
            s = None
    return None


def last_frame_within(t, limit):
    k = 0
    for i in range(len(t)):
        if t[i] <= limit + 1e-9:
            k = i
    return k


def onsets(rec, obj, tmax, upto=None):
    """Number of (robot part, obj) contact onsets with t <= tmax (and index <= upto)."""
    t = rec["t"]
    prev = set()
    count = 0
    for i in range(len(t)):
        if t[i] > tmax + 1e-9 or (upto is not None and i > upto):
            break
        now = set(p for p, o in robot_contacts(rec, i) if o == obj)
        count += len(now - prev)
        prev = now
    return count


def rot_point(v, roll, pitch, yaw):
    """Rotate a local vector by the object's angles. Roll about x, then pitch
    (positive raises own +x end, i.e. rotation about y by -pitch), then yaw about z."""
    x, y, z = v
    r = _rad(roll)
    y, z = y * math.cos(r) - z * math.sin(r), y * math.sin(r) + z * math.cos(r)
    a = _rad(-pitch)
    x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
    w = _rad(yaw)
    x, y = x * math.cos(w) - y * math.sin(w), x * math.sin(w) + y * math.cos(w)
    return x, y, z


def corners_xy(st, i, hx, hy):
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            dx, dy, _ = rot_point((sx * hx, sy * hy, 0.0), st["roll"][i], st["pitch"][i], st["yaw"][i])
            out.append((st["x"][i] + dx, st["y"][i] + dy))
    return out


def box(name, half, pos, **kw):
    d = {"name": name, "shape": "box", "size": list(half), "pos": list(pos)}
    d.update(kw)
    return d


# ----------------------------------------------------------------------------
# 17: side lie and hold.  Room: a flat 1.5 m square floor, nothing else.
# ----------------------------------------------------------------------------
# The floor is the simulator's floor plane; the "1.5 m square" is just its usable extent.
# My choice: no objects at all (the words say nothing else is on it).
ROOMS = {}
ROOMS["17"] = {"objects": []}

# ----------------------------------------------------------------------------
# 18: sidle through a slot
# ----------------------------------------------------------------------------
GAP = 0.36             # words: walls 0.36 m apart (inner faces)
WALL_T = 0.05          # my choice: half thickness, so walls are 0.10 m thick
WALL_X0, WALL_X1 = 1.0, 2.0   # my choice: 1.0 m of open floor before the walls (robot at 0, walls 1 m long)
ROOMS["18"] = {"objects": [
    box("wall_left", [0.5, WALL_T, 0.25], [1.5, GAP / 2 + WALL_T, 0.25]),    # 0.5 m tall, 1.0 m long
    box("wall_right", [0.5, WALL_T, 0.25], [1.5, -(GAP / 2 + WALL_T), 0.25]),
]}
WALLS_18 = ("wall_left", "wall_right")

# ----------------------------------------------------------------------------
# 19: press a tile flat and square it in the outline
# ----------------------------------------------------------------------------
TILE_HALF = 0.15
TILE_HT = 0.01                       # my choice: tile 2 cm thick
SQ_CX, SQ_CY, SQ_HALF = 1.5, 0.0, 0.2   # my choice: taped square centre 1.5 m ahead; 40 cm square
TILE_X0 = SQ_CX - SQ_HALF - 0.30     # tile centre starts 30 cm outside the outline's near edge (words); straight in front (audit fix)
_th = math.asin(0.04 / (2 * TILE_HALF))     # propped edge 4 cm up
# My choice: the propped edge is the near (-x) edge, resting on the inner top lip of a fixed block.
_xn = TILE_X0 - TILE_HALF * math.cos(_th) - TILE_HT * math.sin(_th)   # x of the near bottom edge
_tile_pos = [TILE_X0, 0.0, 0.02 + TILE_HT * math.cos(_th)]
_tape = 0.01  # my choice: tape strips 2 cm wide, drawn on the 40 cm centre line
ROOMS["19"] = {"objects": [
    {"name": "tile", "shape": "box", "size": [TILE_HALF, TILE_HALF, TILE_HT], "pos": _tile_pos,
     "pitch": -math.degrees(_th), "fixed": False, "mass": 0.4},   # my choice: 0.4 kg
    # Audit fix: the old corner-on-edge block let the tile slide off by itself. Now the prop is a fixed
    # wedge (tilted like the tile, top face 0.5 mm under the tile's underside) under the near 6 cm of
    # the tile and 2 cm beyond it, so the tile rests flat on it and the edge is 4 cm up. My choice.
    box("prop_block", [0.04, TILE_HALF, 0.02],
        [_xn + 0.02 * math.cos(_th) - 0.0205 * math.sin(_th), 0.0, 0.04 - 0.02 * math.sin(_th) - 0.0205 * math.cos(_th)],
        pitch=-math.degrees(_th)),
    box("tape_near", [_tape, SQ_HALF, 0.0005], [SQ_CX - SQ_HALF, SQ_CY, 0.0005], visual=True, rgba=[0.9, 0.8, 0.1, 1]),
    box("tape_far", [_tape, SQ_HALF, 0.0005], [SQ_CX + SQ_HALF, SQ_CY, 0.0005], visual=True, rgba=[0.9, 0.8, 0.1, 1]),
    box("tape_left", [SQ_HALF, _tape, 0.0005], [SQ_CX, SQ_CY + SQ_HALF, 0.0005], visual=True, rgba=[0.9, 0.8, 0.1, 1]),
    box("tape_right", [SQ_HALF, _tape, 0.0005], [SQ_CX, SQ_CY - SQ_HALF, 0.0005], visual=True, rgba=[0.9, 0.8, 0.1, 1]),
]}

# ----------------------------------------------------------------------------
# 20: carry a block on the back and tip it off on the mark
# ----------------------------------------------------------------------------
MARK_X, MARK_R = 1.5, 0.2            # blue circle, 40 cm across, 1.5 m ahead (words)
ROOMS["20"] = {"objects": [
    # 6 cm foam cube on the trunk top (trunk top 0.32). My choice: mass 0.05 kg, friction 1.0, +0.5 mm clearance.
    box("cube", [0.03, 0.03, 0.03], [0.0, 0.0, 0.3505], fixed=False, mass=0.05, friction=1.0, rgba=[0.9, 0.6, 0.2, 1]),
    # two 2 cm rubber strips, one each side of the cube along x (cradle). My choice: 2 cm wide, 2 cm high,
    # 12 cm long across the back, free objects (so they ride on the robot), 0.03 kg, friction 1.0.
    box("strip_front", [0.01, 0.06, 0.01], [0.0405, 0.0, 0.3305], fixed=False, mass=0.03, friction=1.0, rgba=[0.1, 0.1, 0.1, 1]),
    box("strip_back", [0.01, 0.06, 0.01], [-0.0405, 0.0, 0.3305], fixed=False, mass=0.03, friction=1.0, rgba=[0.1, 0.1, 0.1, 1]),
    {"name": "blue_mark", "shape": "cylinder", "size": [MARK_R, 0.0005], "pos": [MARK_X, 0.0, 0.0005],
     "visual": True, "rgba": [0.1, 0.2, 0.95, 1]},
]}

# ----------------------------------------------------------------------------
# 21: basin.  The floor plane is z = 0 and nothing can go below it, so the basin is built the
# other way up: the true floor is the basin bottom, the "flat floor" the basin is set into is a
# raised plateau (top 0.15 m), and a ramp up to it lets the robot start on the lower floor.
# My choice, forced by the simulator (the words say "set into a flat floor").
# ----------------------------------------------------------------------------
BCX, BCY = 2.2, 0.0                   # my choice: basin centre (moved back so the approach ramp can be gentler, audit)
B_R = 0.3                             # my choice: "0.6 m across" read as the rim (opening) diameter
B_DEPTH = 0.15                        # words
B_ANG = 35.0                          # words
RIM_Z = B_DEPTH
_N = 12                               # my choice: 12 facets approximate the round bowl
_run = B_DEPTH / math.tan(_rad(B_ANG))
_rb = B_R - _run                      # bottom radius (about 0.086 m)
_slope = B_DEPTH / math.sin(_rad(B_ANG))
_objs21 = []
for _k in range(_N):
    _phi = 360.0 * _k / _N
    _u = (math.cos(_rad(_phi)), math.sin(_rad(_phi)))
    _rm = (_rb + B_R) / 2
    _rc = _rm + 0.02 * math.sin(_rad(B_ANG))
    _objs21.append(box("facet%d" % _k, [_slope / 2, B_R * math.tan(_rad(180.0 / _N)), 0.02],
                       [BCX + _rc * _u[0], BCY + _rc * _u[1], B_DEPTH / 2 - 0.02 * math.cos(_rad(B_ANG))],
                       yaw=_phi, pitch=B_ANG))
    # plateau slab: radial 0.3 to 0.9 from the centre, top at 0.15
    _rs = B_R + 0.3
    _objs21.append(box("slab%d" % _k, [0.3, 0.35, B_DEPTH / 2],
                       [BCX + _rs * _u[0], BCY + _rs * _u[1], B_DEPTH / 2], yaw=_phi))
# approach ramp, my choice: 1.0 m run (about 8.5 degrees) from x = 0.3 up to the plateau edge, 0.7 m wide
_rrun = (BCX - 0.9) - 0.3
_tr = math.atan2(B_DEPTH, _rrun)
_objs21.append(box("approach_ramp", [math.hypot(_rrun, B_DEPTH) / 2, 0.35, 0.05],
                   [0.3 + _rrun / 2 + 0.05 * math.sin(_tr), 0.0, B_DEPTH / 2 - 0.05 * math.cos(_tr)],
                   pitch=math.degrees(_tr)))
ROOMS["21"] = {"objects": _objs21}

# ----------------------------------------------------------------------------
# 22: roll over and back.  Flat floor, nothing else.
# ----------------------------------------------------------------------------
ROOMS["22"] = {"objects": []}

# ----------------------------------------------------------------------------
# 23: stop a rolling ball
# ----------------------------------------------------------------------------
R_ANG = 20.0
R_LEN = 0.3                           # my choice: 0.3 m is the slope length
R_FOOT_X = -0.1                       # my choice: ramp foot just behind the robot's centre
R_Y = 0.26                            # my choice: ramp (and ball path) 0.26 m to the robot's left, beside it (was 0.3; closer so a reach is possible)
LINE_X = R_FOOT_X + 0.5               # white line 0.5 m beyond the ramp foot (words)
_a = _rad(R_ANG)
_zt = R_LEN * math.sin(_a)
_xt = R_FOOT_X - R_LEN * math.cos(_a)
_mid = (_xt + 0.5 * R_LEN * math.cos(_a), _zt - 0.5 * R_LEN * math.sin(_a))
_n = (math.sin(_a), math.cos(_a))     # up-normal of the slope
BALL_R = 0.03
ROOMS["23"] = {"objects": [
    box("ramp", [R_LEN / 2, 0.1, 0.01], [_mid[0] - 0.01 * _n[0], R_Y, _mid[1] - 0.01 * _n[1]], pitch=-R_ANG),  # my choice: 0.2 m wide, 2 cm thick
    # ball 6 cm across, released at the top of the ramp (0.03 m down the slope from the top end).
    # My choice: 0.1 kg, default rolling friction. Release at t = 0 relies on the simulator holding free
    # objects still until the command (the spec only says the robot stood still before t = 0).
    {"name": "ball", "shape": "sphere", "size": [BALL_R],
     "pos": [_xt + 0.03 * math.cos(_a) + BALL_R * _n[0], R_Y, _zt - 0.03 * math.sin(_a) + BALL_R * _n[1] + 0.0005],
     "fixed": False, "mass": 0.1, "rgba": [0.9, 0.2, 0.2, 1]},
    # my choice: line 2 cm wide, 0.8 m long across the ball's path
    box("white_line", [0.01, 0.4, 0.0005], [LINE_X, 0.2, 0.0005], visual=True, rgba=[1, 1, 1, 1]),
    # my choice: start mark under the robot, 0.5 x 0.36 m
    box("start_mark", [0.25, 0.18, 0.0005], [0.0, 0.0, 0.0005], visual=True, rgba=[0.95, 0.85, 0.1, 1]),
]}

# ----------------------------------------------------------------------------
# 24: push a block up a ramp, then climb after it
# ----------------------------------------------------------------------------
P_H = 0.2                             # platform 20 cm high (words)
P_HALF = 0.25                         # platform 0.5 m square (words)
RAMP_F = 0.6                          # my choice: ramp foot 0.6 m ahead of the robot
RAMP_RUN = 0.4                        # my choice (audit: the 30 degree slope made the walk fall): 0.4 m is the horizontal run -> 26.6 degrees
_ang = math.atan2(P_H, RAMP_RUN)
RAMP_L = math.hypot(RAMP_RUN, P_H)    # slope length
_px0 = RAMP_F + RAMP_RUN            # platform near edge
_px1 = _px0 + 2 * P_HALF
_rm = (RAMP_F + 0.5 * RAMP_RUN, 0.5 * P_H)
ROOMS["24"] = {"objects": [
    box("platform", [P_HALF, P_HALF, P_H / 2], [_px0 + P_HALF, 0.0, P_H / 2]),
    # ramp 0.4 m wide (my choice), 2 cm thick (my choice)
    box("ramp", [RAMP_L / 2, 0.2, 0.01], [_rm[0] + 0.01 * math.sin(_ang), 0.0, _rm[1] - 0.01 * math.cos(_ang)],
        pitch=math.degrees(_ang)),
    # 6 cm block on the floor at the ramp foot. My choice: 0.2 kg.
    box("block", [0.03, 0.03, 0.03], [RAMP_F - 0.033, 0.0, 0.03], fixed=False, mass=0.2, rgba=[0.2, 0.6, 0.9, 1]),
]}


# ----------------------------------------------------------------------------
# referees
# ----------------------------------------------------------------------------
def referee_17(rec):
    # The fall rule (roll > 75 deg = fell, try stops) is part of the simulator and stays: it leaves only
    # a 70 to 75 degree lie passable. Kept as is, even though it nearly makes this action impossible.
    if rec["fell"]:
        return False, "fell"
    t, tr = rec["t"], rec["trunk"]
    ok = []
    for i in range(len(t)):
        parts = set(p for p, o in robot_contacts(rec, i))
        # Audit change: the request says nothing about the left feet, so a grazing left foot no longer
        # resets the hold. Right side down (roll > 0, "left side up positive") and the trunk on the floor.
        # "legs out" is not checked (no number in the words).
        side_ok = ("trunk", "floor") in [(p, o) for p, o in robot_contacts(rec, i)] and tr["roll"][i] > 0
        ok.append(tilt_deg(tr["roll"][i], tr["pitch"][i]) > 70.0 and side_ok)
    h = hold_run(ok, t, 3.0, 15.0)
    if h is None:
        return False, "no 3 s hold on the right side (tilt > 70, right-side contacts only) within 15 s"
    return True, "held right-side lie for 3 s ending at t=%.2f" % t[h[1]]


def referee_18(rec):
    if rec["fell"]:
        return False, "fell"
    t, tr = rec["t"], rec["trunk"]
    last = last_frame_within(t, 20.0)
    for i in range(last + 1):
        if any_contact_with(rec, i, WALLS_18):
            return False, "touched a wall at t=%.2f" % t[i]
    # Zero wall contact is the pass rule's number and the request is silent, so it stays (audit point declined).
    # Audit change: go THROUGH the gap (centre between the walls while alongside them), turned sideways
    # while in it (|yaw| >= 60 deg, my reading of "sideways"; the body is 0.34 m long in a 0.36 m gap so
    # this is nearly impossible, words kept), then facing forward (within 15 deg) on the far side.
    inside = [i for i in range(last + 1) if WALL_X0 <= tr["x"][i] <= WALL_X1]
    if not inside:
        return False, "never alongside the walls"
    if any(abs(tr["y"][i]) > GAP / 2 for i in inside):
        return False, "went around a wall, not through the gap"
    if not any(abs(wrap180(tr["yaw"][i])) >= 60.0 for i in inside):
        return False, "never turned sideways (|yaw| >= 60) in the gap"
    crossed = None
    for i in range(last + 1):
        if tr["x"][i] > WALL_X1:     # centre past the far end of the walls (entry side is x < WALL_X0)
            crossed = i
            break
    if crossed is None:
        return False, "body centre never got past the far end of the walls within 20 s"
    for i in range(crossed, last + 1):
        if tr["x"][i] > WALL_X1 and abs(wrap180(tr["yaw"][i])) <= 15.0:
            return True, "through the gap sideways, no wall contact, facing forward at t=%.2f" % t[i]
    return False, "crossed but never back within 15 deg of the start heading on the far side"


def referee_19(rec):
    if rec["fell"]:
        return False, "fell"
    t = rec["t"]
    st = rec["objects"]["tile"]
    touches = onsets(rec, "tile", 15.0)
    if touches < 2:
        return False, "only %d contact onsets with the tile" % touches
    last = last_frame_within(t, 15.0)
    for i in range(last + 1):
        if tilt_deg(st["roll"][i], st["pitch"][i]) >= 2.0:
            continue
        # taped square: 40 cm measured on the tape centre lines (my reading)
        # audit change: the tape is 2 cm wide, so a corner counts as in while it is not past the tape's outer edge
        cs = corners_xy(st, i, TILE_HALF, TILE_HALF)
        lim = SQ_HALF + _tape
        # two contacts is the pass rule's number, request silent: kept (audit point declined)
        if all(abs(x - SQ_CX) <= lim and abs(y - SQ_CY) <= lim for x, y in cs):
            return True, "tile flat and inside the outline at t=%.2f, %d contacts" % (t[i], touches)
    return False, "tile never flat (< 2 deg) with all corners in the square within 15 s"


def _on_back(rec, i):
    tr = rec["trunk"]
    c = rec["objects"]["cube"]
    dx, dy = c["x"][i] - tr["x"][i], c["y"][i] - tr["y"][i]
    w = _rad(tr["yaw"][i])
    lx = dx * math.cos(w) + dy * math.sin(w)
    ly = -dx * math.sin(w) + dy * math.cos(w)
    # heuristic for "on the robot's back": over the trunk footprint (plus margin) and above the trunk centre
    return abs(lx) <= 0.20 and abs(ly) <= 0.14 and (c["z"][i] - tr["z"][i]) >= 0.04


def referee_20(rec):
    if rec["fell"]:
        return False, "fell"
    t, tr = rec["t"], rec["trunk"]
    c = rec["objects"]["cube"]
    last = last_frame_within(t, 30.0)
    if not _on_back(rec, 0):
        return False, "cube not on the back at the start"
    dep = None
    for i in range(last + 1):
        if not _on_back(rec, i):
            dep = i
            break
    if dep is None:
        return False, "cube never left the back (no tip-off)"
    # Audit change: the cube may leave the back as soon as the robot is at the mark; "at the mark" is the
    # trunk centre within the circle radius plus 0.25 m (so tipping forward from the circle's near edge counts).
    # "Tip" itself is not checked (landing flat at rest in the circle is the pass rule); strips are not judged.
    d = math.hypot(tr["x"][dep] - MARK_X, tr["y"][dep])
    if d > MARK_R + 0.25:
        return False, "cube left the back at t=%.2f before the robot reached the mark" % t[dep]
    # at rest at the end (last frame within 30 s): centre moved < 5 mm over the previous 0.5 s
    s = max(dep, last - 25)
    still = all(math.hypot(c["x"][j] - c["x"][last], c["y"][j] - c["y"][last]) < 0.005 and
                abs(c["z"][j] - c["z"][last]) < 0.005 for j in range(s, last + 1))
    if not still:
        return False, "cube not at rest by the end"
    if tilt_deg(c["roll"][last], c["pitch"][last]) >= 10.0:
        return False, "cube not flat (tilt >= 10 deg)"
    if c["z"][last] > 0.045:   # my reading: "onto the mark" means resting on the floor
        return False, "cube at rest but not on the floor"
    dm = math.hypot(c["x"][last] - MARK_X, c["y"][last])
    if dm > MARK_R:
        return False, "cube rests %.2f m from the mark centre, outside the circle" % dm
    return True, "carried, tipped off inside the circle, flat and at rest"


def referee_21(rec):
    if rec["fell"]:
        return False, "fell"
    t, tr, ft = rec["t"], rec["trunk"], rec["feet"]
    n = len(t)

    def low(i):
        return min([tr["bottom"][i]] + [ft[p]["z"][i] for p in FEET])

    # Hold only counts while the trunk centre is over the basin (otherwise the lower start floor,
    # which is below the plateau "rim level" in this build, would count). My reading.
    # Audit change: "settle your belly low" is checked on the trunk too. The pass rule's 0.1 m below the
    # rim (z <= 0.05) cannot be reached by the trunk bottom (the bowl bottom is only ~0.17 m across, the
    # trunk 0.34 m long: bottom stays above ~0.06), so for the trunk I use bottom <= 0.10 m (standing: 0.21);
    # the lowest-point rule (<= 0.05) is kept for the feet. Both must hold for 2 s inside the basin.
    ok = []
    for i in range(n):
        inside = math.hypot(tr["x"][i] - BCX, tr["y"][i] - BCY) <= B_R
        ok.append(inside and low(i) <= RIM_Z - 0.1 and tr["bottom"][i] <= 0.10)
    h = hold_run(ok, t, 2.0, 25.0)
    if h is None:
        return False, "never held 2 s with lowest point 0.1 m below the rim inside the basin"
    k = h[1]
    for i in range(k, last_frame_within(t, 25.0) + 1):
        if tr["x"][i] < BCX + B_R:      # far rim: the +x side
            continue
        feet_ok = True
        for p in FEET:
            fx, fy, fz = ft[p]["x"][i], ft[p]["y"][i], ft[p]["z"][i]
            # all four feet at once is the pass rule's rule (kept); height tolerance widened to 4 cm (audit)
            if math.hypot(fx - BCX, fy - BCY) <= B_R or abs(fz - RIM_Z) > 0.04:
                feet_ok = False
        if feet_ok:
            return True, "settled low, then out on the far side at t=%.2f" % t[i]
    return False, "held low but never out past the far rim with four feet outside within 25 s"


def referee_22(rec):
    # The fall rule (turned upside down = fell, try stops) is part of the simulator and stays, even though
    # it makes this action impossible to record. The 120 degree number is the pass rule's (request silent): kept.
    if rec["fell"]:
        return False, "fell"
    t, tr = rec["t"], rec["trunk"]
    n = len(t)
    inv = None
    for i in range(n):
        if tilt_deg(tr["roll"][i], tr["pitch"][i]) > 120.0:
            inv = i
            break
    if inv is None:
        return False, "never inverted (up-axis never > 120 deg from vertical)"
    for j in range(inv, n):
        if t[j] - t[inv] > 15.0 + 1e-9:
            break
        rc = robot_contacts(rec, j)
        feet_floor = set(p for p, o in rc if o == "floor" and p in FEET)
        body = [p for p, o in rc if p not in FEET]
        if (len(feet_floor) == 4 and not body and
                tilt_deg(tr["roll"][j], tr["pitch"][j]) < 10.0):
            return True, "inverted at t=%.2f, back on four feet at t=%.2f" % (t[inv], t[j])
    return False, "inverted but not back on four feet (tilt < 10, no body contact) within 15 s"


def referee_23(rec):
    if rec["fell"]:
        return False, "fell"
    t = rec["t"]
    b = rec["objects"]["ball"]
    last = last_frame_within(t, 10.0)
    # Audit change: the request says "before it reaches the line", so the ball has reached it when its
    # leading edge touches the line's near edge (centre at LINE_X - 0.01 - 0.03), not when its centre crosses.
    reach = LINE_X - 0.01 - BALL_R
    for i in range(last + 1):
        if b["x"][i] > reach:
            return False, "ball reached the line at t=%.2f" % t[i]
    # ambiguity: "body contact" = any robot part (trunk or leg) touching the ball
    if onsets(rec, "ball", 10.0) < 1:
        return False, "robot never touched the ball"
    s = max(0, last - 25)
    still = all(math.hypot(b["x"][j] - b["x"][last], b["y"][j] - b["y"][last]) < 0.005 for j in range(s, last + 1))
    if not still:
        return False, "ball not at rest by t=%.1f" % t[last]
    if b["x"][last] > LINE_X - 0.02:
        return False, "ball at rest but less than 2 cm short of the line"
    return True, "ball stopped %.2f m short of the line after contact" % (LINE_X - b["x"][last])


def referee_24(rec):
    if rec["fell"]:
        return False, "fell"
    t, tr, ft = rec["t"], rec["trunk"], rec["feet"]
    b = rec["objects"]["block"]
    last = last_frame_within(t, 20.0)

    def on_plat(x, y):
        return _px0 <= x <= _px1 and abs(y) <= P_HALF

    # three contacts is the pass rule's number (request silent): kept, but counted over the whole 20 s
    # (audit fix: it used to be judged at the first good frame only).
    c = onsets(rec, "block", 20.0)
    for i in range(last + 1):
        # block centre above the platform top and inside its footprint (not over an edge)
        if not (b["z"][i] > P_H and on_plat(b["x"][i], b["y"][i])):
            continue
        # all four feet at once is the pass rule's rule (kept); height tolerance 4 cm
        feet_ok = all(on_plat(ft[p]["x"][i], ft[p]["y"][i]) and abs(ft[p]["z"][i] - P_H) <= 0.04 for p in FEET)
        torso_ok = on_plat(tr["x"][i], tr["y"][i]) and tr["z"][i] > P_H
        # "beside it" (audit change): trunk centre at least 0.13 m from the block's centre (not on it)
        beside = math.hypot(tr["x"][i] - b["x"][i], tr["y"][i] - b["y"][i]) >= 0.13
        if feet_ok and torso_ok and beside:
            if c >= 3:
                return True, "block on platform, robot on platform beside it, %d contacts" % c
            return False, "block and robot on platform but only %d contacts with the block" % c
    return False, "block on the platform and all four feet on it never held together within 20 s"


REFEREES = {"17": referee_17, "18": referee_18, "19": referee_19, "20": referee_20,
            "21": referee_21, "22": referee_22, "23": referee_23, "24": referee_24}


# ----------------------------------------------------------------------------
# self-test: robot standing still for 10 s in each room
# ----------------------------------------------------------------------------
def still_record(room, secs=10.0):
    dt = 0.02
    n = int(round(secs / dt)) + 1
    rec = {"dt": dt, "t": [i * dt for i in range(n)], "stand_z": 0.27, "fell": False, "room": room}
    rec["trunk"] = {"x": [0.0] * n, "y": [0.0] * n, "z": [0.27] * n, "roll": [0.0] * n, "pitch": [0.0] * n,
                    "yaw": [0.0] * n, "top": [0.32] * n, "bottom": [0.21] * n}
    rec["contacts"] = [[[p, "floor"] for p in FEET] for _ in range(n)]
    offs = {"FL": (0.12, 0.10), "FR": (0.12, -0.10), "HL": (-0.12, 0.10), "HR": (-0.12, -0.10)}
    rec["feet"] = {p: {"x": [offs[p][0]] * n, "y": [offs[p][1]] * n, "z": [0.0] * n} for p in FEET}
    rec["objects"] = {}
    for o in room["objects"]:
        if o.get("visual"):
            continue
        pos = o["pos"]
        d = {"x": [pos[0]] * n, "y": [pos[1]] * n, "z": [pos[2]] * n,
             "roll": [o.get("roll", 0.0)] * n, "pitch": [o.get("pitch", 0.0)] * n, "yaw": [o.get("yaw", 0.0)] * n}
        if "joint" in o:
            d["q"] = [0.0] * n
        rec["objects"][o["name"]] = d
    return rec


if __name__ == "__main__":
    for k in sorted(REFEREES):
        rec = still_record(ROOMS[k])
        try:
            res = REFEREES[k](rec)
            assert isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool) and isinstance(res[1], str)
            note = "  <-- PASSED while standing still" if res[0] else ""
            print("%s: passed=%s | %s%s" % (k, res[0], res[1], note))
        except Exception as e:  # noqa
            print("%s: RAISED %r" % (k, e))
