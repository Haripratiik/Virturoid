"""The fast local layer between the LLM's sub-goals and the action network. Sub-goals persist until done,
until an issue in the path, or until imagination predicts one. Every tick (10 Hz) it
  plans a path on the lidar map (A* on a cost map: walls inflated by the body's half width, a soft cost near them),
  follows it (pure pursuit into a walking speed and a turn rate for the network),
  imagines the next seconds (the body's footprint along the path, and the circle a turn on the spot sweeps) against
  the map, and repairs a predicted collision itself when a short move clears it, else raises it,
  and watches for changes that matter (the target found or gone, the robot stuck, slipping, touching, fallen).
Sub-goals (one line each; several may be given at once, separated by ';'):
  go to #3 [stop 0.5] [through #1]     walk to an object (stop that far from its edge) or a waypoint; 'through'
                                       allows pushing that object (a door) on the way
  walk 2.0 [heading +30]               straight, that far, at that heading from where you face now
  back 0.5                             back up
  turn left 90 | turn right 45 | turn to #3
  mark A 2.0 at +30 | mark A 1.0 front #1 | mark A 1.0 behind #1 | mark A 1.0 past #1 | mark A at map 3.0 4.5
                                       place a waypoint (no motion): at a bearing from you; in front of or behind
                                       an object's long side; past it along your line of sight; on the map
  search orange box                    walk to floor the camera has not looked at until such an object is seen
  look around                          turn a full circle on the spot
  stand 2
  done                                 the task is complete"""
import heapq
import math
import re

import numpy as np
from scipy import ndimage

from rt_fusion import HALF, RES
import rt_skills as K
import skill_motion as SM  # a skill's own footfall offsets and joint motion, as imagined

CRES = 0.10                                    # cost-map cell (m)
V_WALK = 0.30                                  # command units (speed / sqrt(g h)); about 0.5 m/s on these bodies
YAW_MAX = 0.8                                  # rad/s command
NARROW_M, NARROW_COST = 0.20, 40.0             # clearance (beyond half the body's width) under which a cell is narrow
A_UP, A_DN, A_YAW = 0.6, 1.0, 2.0              # command change per second (as plan_exec's closed2)
STANCE_M = 0.03                                # a stance's front and sides keep this beyond imagination's body
REPAIR_MAX, REPAIR_WINDOW_S, REPAIR_NEAR_M = 4, 40.0, 1.0   # this many repairs, this recent, this near: stuck


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- sub-goal words
def parse(text, memory, pose, skills=None):
    goals = []
    named = set()                                   # waypoints marked earlier in this same list
    learning = set()                                # skills a 'learn' earlier in this same list will make
    searched = [False]                              # a search earlier in this list: 'it' is what it will find

    def known(ref):
        return memory.get(ref) is not None or ref.lstrip("#") in named or (ref == "it" and searched[0])

    def obj(ref):
        return memory.get(ref) is not None or (ref == "it" and searched[0])

    for part in [p.strip() for p in re.split(r"[;\n]", text) if p.strip()]:
        s = " ".join(part.lower().replace(",", " ").replace("[", " ").replace("]", " ").split())
        g = None
        m = re.fullmatch(r"go to (#?\w+)((?: \S+)*)", s)
        if m:
            ref = m.group(1)
            # clauses in any order: stop D | within D | across #T | with NAME | through/pushing #M [#M ...]
            cl = {"stopw": None, "val": None, "across": None, "skill": None, "through": []}
            toks, i_ = m.group(2).split(), 0
            while i_ < len(toks):
                tk = toks[i_]
                if tk in ("stop", "within") and i_ + 1 < len(toks) and re.fullmatch(r"[\d.]+", toks[i_ + 1]):
                    cl["stopw"], cl["val"] = tk, toks[i_ + 1]
                    i_ += 2
                elif tk == "across" and i_ + 1 < len(toks):
                    cl["across"] = toks[i_ + 1]
                    i_ += 2
                elif tk == "with" and i_ + 1 < len(toks):
                    cl["skill"] = toks[i_ + 1]
                    i_ += 2
                elif tk in ("through", "pushing") and i_ + 1 < len(toks):
                    i_ += 1
                    while i_ < len(toks) and toks[i_] not in ("stop", "within", "across", "with", "through",
                                                              "pushing"):
                        cl["through"].append(toks[i_])
                        i_ += 1
                else:
                    raise ValueError(f"'{part}': '{tk}' not understood here. go to #N|WAYPOINT [stop D|within D] "
                                     f"[across #T [with SKILL]] [through #M], the parts after the target in any order")
            if cl["skill"] is not None and cl["across"] is None:
                raise ValueError(f"'{part}': 'with SKILL' goes with 'across #T' (the trench it crosses)")
            if not known(ref):
                raise ValueError(f"'{part}': no object or waypoint called {ref}")
            tr_ = memory.get(ref)
            if tr_ is not None and getattr(tr_, "gone", False) and not tr_.virtual:
                raise ValueError(f"'{part}': {ref} was NOT THERE when last looked at (moved, or a false sighting): "
                                 f"search for it again, or mark a waypoint at map X Y to go where it was")
            through = list(cl["through"])
            for r in through:
                if not obj(r):
                    raise ValueError(f"'{part}': no object called {r}")
            across, skill, gt = cl["across"], cl["skill"], None
            if across is not None:
                gt = memory.get(across)
                if gt is None or gt.label not in ("trench", "step"):
                    raise ValueError(f"'{part}': {across} is not a trench or step you have seen (across names a "
                                     f"trench's or a step's id)")
                if skill is not None and skills is not None and skill not in skills and skill not in learning:
                    raise ValueError(f"'{part}': no skill called {skill} (you have: {', '.join(skills)})")
            val = float(cl["val"]) if cl["val"] else None
            if cl["stopw"] == "within" and not 0.1 <= val <= 5.0:
                raise ValueError(f"'{part}': within 0.1 to 5 m")
            g = {"kind": "goto", "ref": ref, "stop": val if cl["stopw"] == "stop" else None,
                 "within": val if cl["stopw"] == "within" else None,
                 "through": ["it" if r == "it" else memory.get(r).id for r in through],   # 'it': at its start
                 "across": None if gt is None else gt.id, "skill": skill}
        m = m or re.fullmatch(r"walk ([\d.]+)(?: heading ([+-]?[\d.]+))?", s)
        if g is None and m and s.startswith("walk"):
            d = float(m.group(1))
            if not 0.05 <= d <= 8:
                raise ValueError(f"'{part}': distance must be 0.05 to 8 m")
            g = {"kind": "walk", "dist": d, "heading": math.radians(float(m.group(2) or 0.0))}
        if g is None:
            m = re.fullmatch(r"back ([\d.]+)", s)
            if m:
                d = float(m.group(1))
                if not 0.05 <= d <= 2:
                    raise ValueError(f"'{part}': back up 0.05 to 2 m")
                g = {"kind": "back", "dist": d}
        if g is None:
            m = re.fullmatch(r"turn (left|right) ([\d.]+)", s)
            if m:
                a = float(m.group(2))
                if not 1 <= a <= 360:
                    raise ValueError(f"'{part}': turn 1 to 360 degrees")
                g = {"kind": "turn", "deg": a if m.group(1) == "left" else -a}
        if g is None:
            m = re.fullmatch(r"turn to (#?\w+)", s)
            if m:
                if not known(m.group(1)):
                    raise ValueError(f"'{part}': no object or waypoint called {m.group(1)}")
                g = {"kind": "turn_to", "ref": m.group(1)}
        if g is None:
            m = re.fullmatch(r"mark (\w+) (?:([\d.]+) at ([+-]?[\d.]+)|([\d.]+) (past|front|behind) (#?\w+)|at map ([+-]?[\d.]+) ([+-]?[\d.]+))", s)
            if m:
                g = {"kind": "mark", "name": m.group(1)}
                named.add(m.group(1))
                if m.group(2):
                    g.update(mode="rel", dist=float(m.group(2)), brg=math.radians(float(m.group(3))))
                elif m.group(4):
                    if not obj(m.group(6)):
                        raise ValueError(f"'{part}': no object called {m.group(6)}")
                    g.update(mode=m.group(5), dist=float(m.group(4)), ref=m.group(6))
                else:
                    g.update(mode="map", xy=(float(m.group(7)), float(m.group(8))))
        if g is None:
            m = re.fullmatch(r"search (.+)", s)
            if m:
                why = memory.check_words(m.group(1).strip()) if hasattr(memory, "check_words") else None
                if why:
                    raise ValueError(f"'{part}': {why}")
                g = {"kind": "search", "words": m.group(1).strip()}
                searched[0] = True
        if g is None:
            m = re.fullmatch(r"learn (\w+) from (\w+) for (#?\w+)(?: ?: ?(.+))?", s)
            if m:
                name, parent, ref = m.group(1), m.group(2), m.group(3)
                if skills is not None:
                    if parent not in skills:
                        raise ValueError(f"'{part}': no skill called {parent} to start from (you have: "
                                         f"{', '.join(skills)})")
                    if name in skills and skills[name].get("parent") is None:
                        raise ValueError(f"'{part}': {name} is a built-in skill; give the new one another name")
                gt = memory.get(ref)
                if gt is None or gt.label not in ("trench", "step"):
                    raise ValueError(f"'{part}': {ref} is not a trench or step you have seen (a skill is made for "
                                     f"a measured trench or step)")
                g = {"kind": "learn", "name": name, "parent": parent, "ref": gt.id,
                     "words": (m.group(4) or "").strip()}
                learning.add(name)
        if g is None and s == "look around":
            g = {"kind": "turn", "deg": 360.0, "look": True}
        if g is None:
            m = re.fullmatch(r"stand ([\d.]+)", s)
            if m:
                g = {"kind": "stand", "secs": min(10.0, float(m.group(1)))}
        if g is None and s == "done":
            g = {"kind": "done"}
        if g is None:
            raise ValueError(f"'{part}': not understood. Sub-goals: go to #N|WAYPOINT [stop D|within D] [across #T "
                             f"[with SKILL]] [through #M]; learn NAME from SKILL for #T: WORDS; walk D "
                             f"[heading A]; back D; turn left|right A; turn to #N; mark NAME D at A | mark NAME D past #N "
                             f"| mark NAME at map X Y; search WORDS; look around; stand S; done")
        g["text"] = part
        goals.append(g)
    if not goals:
        raise ValueError("no sub-goal given")
    if len(goals) > 10:
        raise ValueError("at most 10 sub-goals at once")
    return goals


# ---------------------------------------------------------------- cost map and A*
class CostMap:
    def __init__(self, occ, seen, half_w, foot=None, swing=()):
        """occ: obstacles at the map's resolution, with what the robot may push already taken out. foot: the
        body's (front, back, side) reach from its centre, legs included: a goal moved off an obstacle must leave
        that footprint clear, facing the way the robot walks there."""
        self.foot = foot
        self.occ_fine = occ                         # the footprint is checked on the lidar map's own cells
        n = occ.shape[0]
        k = int(round(CRES / RES))
        m = n // k
        self.occ = occ[:m * k, :m * k].reshape(m, k, m, k).max(axis=(1, 3))
        seen = seen[:m * k, :m * k].reshape(m, k, m, k).max(axis=(1, 3))
        self.m = m
        dist = ndimage.distance_transform_edt(~self.occ) * CRES
        self.half_w = half_w
        self.lethal = dist < half_w + 0.07
        self.cost = 1.0 + 15.0 * np.exp(-np.maximum(dist - half_w, 0.0) / 0.2) + np.where(seen, 0.0, 1.0)
        self.narrow = dist < half_w + NARROW_M
        self.cost = self.cost + NARROW_COST * self.narrow
        self.extra = np.zeros((m, m), bool)
        for (cx, cy, r, ux, uy) in swing:          # where a pushed door can swing: costly, not forbidden
            i0, i1 = max(0, int((cx - r + HALF) / CRES)), min(m, int((cx + r + HALF) / CRES) + 1)
            j0, j1 = max(0, int((cy - r + HALF) / CRES)), min(m, int((cy + r + HALF) / CRES) + 1)
            ii, jj = np.mgrid[i0:i1, j0:j1]
            px, py = (ii + 0.5) * CRES - HALF - cx, (jj + 0.5) * CRES - HALF - cy
            inside = (px * px + py * py < r * r) & (px * ux + py * uy > 0)
            self.cost[i0:i1, j0:j1] += 20.0 * inside
            self.extra[i0:i1, j0:j1] |= inside
        self.dist = dist

    def ij(self, xy):
        return int((xy[0] + HALF) / CRES), int((xy[1] + HALF) / CRES)

    def foot_clear(self, xy, hd):
        """No obstacle cell under the body's footprint at xy facing hd (lethal-only when no footprint is given)."""
        if self.foot is None:
            return not self.lethal[self.ij(xy)]
        front, back, side = self.foot
        c, s = math.cos(hd), math.sin(hd)
        for fx in np.unique(np.r_[np.arange(-back, front, 0.05), front]):      # the exact edges too
            for fy in np.unique(np.r_[np.arange(-side, side, 0.05), side]):
                px, py = xy[0] + fx * c - fy * s, xy[1] + fx * s + fy * c
                i, j = int((px + HALF) / RES), int((py + HALF) / RES)
                nf = self.occ_fine.shape[0]
                if not (0 <= i < nf and 0 <= j < nf) or self.occ_fine[i, j]:
                    return False
        return True

    def xy(self, ij):
        return ((ij[0] + 0.5) * CRES - HALF, (ij[1] + 0.5) * CRES - HALF)

    def nearest_free(self, ij, r=6):
        if not self.lethal[ij]:
            return ij
        best, bd = None, 1e9
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                a, b = ij[0] + di, ij[1] + dj
                if 0 <= a < self.m and 0 <= b < self.m and not self.lethal[a, b] and di * di + dj * dj < bd:
                    best, bd = (a, b), di * di + dj * dj
        return best

    def astar(self, start_xy, goal_xy, max_nodes=60000):
        si = self.ij(start_xy)
        if self.lethal[si]:                       # starting in a tight spot (a doorway): let it walk out
            r = 3
            sub = self.lethal[max(0, si[0] - r):si[0] + r + 1, max(0, si[1] - r):si[1] + r + 1]
            occ = self.occ[max(0, si[0] - r):si[0] + r + 1, max(0, si[1] - r):si[1] + r + 1]
            sub &= occ                            # only real obstacle cells stay blocked
        s = si
        gi = self.ij(goal_xy)
        exact = None
        if self.lethal[gi] and self.foot is not None:
            # a goal against an obstacle: the nearest stance toward the start whose footprint is clear, in 2.5 cm steps
            hd = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
            D = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
            for k in range(1, int(D / 0.025) + 1):
                q = (goal_xy[0] - k * 0.025 * math.cos(hd), goal_xy[1] - k * 0.025 * math.sin(hd))
                if self.foot_clear(q, hd):
                    if not self.lethal[self.ij(q)]:
                        exact, gi = q, self.ij(q)
                    break
        if self.lethal[gi]:                       # a goal against a wall: the nearest free cell toward the start
            n = int(max(abs(gi[0] - si[0]), abs(gi[1] - si[1])))
            hd = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
            first = None
            for k in range(1, n + 1):
                c = (gi[0] + round((si[0] - gi[0]) * k / n), gi[1] + round((si[1] - gi[1]) * k / n))
                if not self.lethal[c]:
                    first = first or c
                    if self.foot_clear(self.xy(c), hd):   # the body, facing the way it walks there, clears it
                        gi = c
                        break
            if self.lethal[gi] and first is not None:
                gi = first
        g = gi if not self.lethal[gi] else self.nearest_free(gi)
        if s is None or g is None:
            return None
        openh = [(0.0, s)]
        came, gcost = {s: None}, {s: 0.0}
        nbr = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414),
               (-1, -1, 1.414)]
        n = 0
        while openh:
            _, cur = heapq.heappop(openh)
            if cur == g:
                break
            n += 1
            if n > max_nodes:
                return None
            for di, dj, c in nbr:
                nb = (cur[0] + di, cur[1] + dj)
                if not (0 <= nb[0] < self.m and 0 <= nb[1] < self.m) or self.lethal[nb]:
                    continue
                ng = gcost[cur] + c * self.cost[nb]
                if ng < gcost.get(nb, 1e18):
                    gcost[nb] = ng
                    came[nb] = cur
                    h = math.hypot(nb[0] - g[0], nb[1] - g[1])
                    heapq.heappush(openh, (ng + h, nb))
        if g not in came:
            return None
        path, c = [], g
        while c is not None:
            path.append(self.xy(c))
            c = came[c]
        path.reverse()
        if exact is not None and g == self.ij(exact):
            path[-1] = exact                      # end on the exact stance, not its cell's centre
        elif g == self.ij(goal_xy):
            path[-1] = (float(goal_xy[0]), float(goal_xy[1]))   # a free goal: end exactly on it
        return smooth(path, self, self.half_w + 0.25)


def smooth(path, cm, comfort):
    """Drop points while the straight line between kept points keeps as much clearance as the A* path had there
    (or `comfort`, whichever is less): shortcuts never cut closer to walls than the plan did."""
    if len(path) <= 2:
        return path
    clear = [cm.dist[cm.ij(p)] for p in path]
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        # the bar: the plan's clearance after its first point (a plan starting in a tight spot has ~0 there)
        while j > i + 1 and (line_min(path[i], path[j], cm) < min(comfort, min(clear[i + 1:j + 1])) - 1e-6 or
                             line_extra(path[i], path[j], cm) > sum(line_extra(path[k], path[k + 1], cm)
                                                                    for k in range(i, j))):
            j -= 1
        out.append(path[j])
        i = j
    return out


def line_extra(a, b, cm):
    """How many samples of the straight line a-b fall in costly cells (a pushed door's swing)."""
    ex = getattr(cm, "extra", None)
    if ex is None or not ex.any():
        return 0
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    return int(sum(ex[cm.ij((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))]
                   for t in np.linspace(0, 1, max(2, int(L / (CRES / 2))))))


def line_min(a, b, cm):
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    out = 1e9
    for t in np.linspace(0, 1, max(2, int(L / (CRES / 2)))):
        out = min(out, cm.dist[cm.ij((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))])
    return out


# ---------------------------------------------------------------- the executor
class Executor:
    def __init__(self, memory, fusion, body_len, body_wid, s_scale):
        self.mem, self.fus = memory, fusion
        self.L, self.W = body_len, body_wid
        self.half_w = 0.5 * body_wid
        self.r_turn = 0.5 * math.hypot(body_len, body_wid)
        self.s_scale = s_scale
        self.goals, self.cur = [], None
        self.v_now = self.y_now = 0.0
        self.events = []
        self.path, self.path_t = None, -1e9
        self.status = "idle"
        self.touch_t = 0.0
        self.stuck_t = 0.0
        self.last_prog = (0.0, 0.0)
        self.micro = []                                # repairs inserted by imagination (short moves)
        self.pushed = []                               # objects the last sub-goal was allowed to push
        self.look_rate = YAW_MAX                       # turn rate for looking around: set from the detector's speed
        self.snaps = {}                                # the map round each pushable object before the push began
        self.look_hold = 2.0                           # how long to hold still for a second look (two detections)
        self.t = 0.0
        self.stand_goal = 0.0                          # 1 = stand (feet planted, the pose held) while staying put
        self.zero_t = 0.0
        self.ref_h = None                              # the heading on the page the LLM saw (relative words use it)
        self.skills = {nm: K.base_spec(nm) for nm in K.BASE}   # the skill bank: built in, and made live
        self.learn_req = self.learn_res = None         # a skill search asked of the server, and its answer
        self.check_req = self.check_res = None         # a quick imagined check before a crossing, and its answer
        self.check_hist = {}                           # (motion, trench id, side) -> (crossed, tried, fell), every check
        self.check_names = {}                          # poolnums: (motion, trench id, side) -> the skill names checked
        self.side_ref = {}                             # trench id -> the first jump direction seen across it
        self.dumps = []                                # the planner's layers at each issue (the server saves them)
        self.skill_run = None                          # a skill running now: the server asks skill_cmd at 50 Hz
        self.hx = 0.5 * body_len                       # trunk centre to nose (the server sets the body's own)
        self.bank_dirty = False

    # ------------------------------------------------------------ goals
    def set_goals(self, goals, t, ref_h=None):
        """ref_h: the robot's heading on the page the LLM answered. 'turn left 90', 'walk 2 heading +30' and
        'mark A 2 at +30' mean relative to that page, even if the robot turned a little while the LLM thought."""
        self.ref_h = ref_h
        self.next_ref = None                           # the last sub-goal's intended heading (see _start)
        self.goals = list(goals)
        self.micro = []
        self.cur = None
        self._next(t)

    def _next(self, t):
        while self.goals:
            g = self.goals.pop(0)
            if g["kind"] == "mark":
                self._mark(g, t)
                continue
            self.cur = g
            self._start(g, t)
            return
        self.cur = None
        self.status = "idle"

    def _mark(self, g, t):
        x, y, h = self.fus.pose()
        if self.ref_h is not None:
            h = self.ref_h
        elif getattr(self, "next_ref", None) is not None:
            h = self.next_ref
        if g["mode"] == "rel":
            xy = (x + g["dist"] * math.cos(h + g["brg"]), y + g["dist"] * math.sin(h + g["brg"]))
        elif g["mode"] == "past":
            tr = self.mem.get(g["ref"])
            if tr is None:
                self._fail(t, "lost", f"{g['ref']} is not remembered")
                return
            d = np.asarray(tr.xy) - np.asarray([x, y])
            u = d / max(1e-6, np.linalg.norm(d))
            xy = tuple(np.asarray(tr.xy) + u * g["dist"])
        elif g["mode"] in ("front", "behind"):
            # across the object's long side: 'front' on your side of it, 'behind' on the far side
            tr = self.mem.get(g["ref"])
            if tr is None:
                self._fail(t, "lost", f"{g['ref']} is not remembered")
                return
            fr = self._door_frame(tr, x, y) if (tr.size and max(tr.size) > 1.8 * max(min(tr.size), 0.05)) else None
            if fr is not None:                             # a flat thing in a mapped wall: the wall's line, as the
                c0, nrm = np.asarray(fr[0]), np.asarray(fr[1])   # passage through it uses
            else:
                c0 = np.asarray(tr.xy)
                nrm = np.asarray([-math.sin(tr.yaw), math.cos(tr.yaw)])
                if float(np.dot(np.asarray([x, y]) - c0, nrm)) < 0:
                    nrm = -nrm
            sgn = 1.0 if g["mode"] == "front" else -1.0
            xy = tuple(c0 + sgn * nrm * g["dist"])
        else:
            xy = g["xy"]
        wp = self.mem.waypoint(g["name"], np.asarray(xy, float), t)
        if g["mode"] in ("front", "behind"):
            wp.anchor = (self.mem.get(g["ref"]).id, g["mode"], float(g["dist"]))   # tied to the object

    def _start(self, g, t):
        x, y, h = self.fus.pose()
        g["t0"], g["p0"], g["h0"] = t, (x, y), h
        if "it" in [g.get("ref")] + list(g.get("through", [])):
            it = self.mem.get("it")
            if it is None:
                self._fail(t, "lost", "'it' means the object your last search found, and none has been found")
                return
            if g.get("ref") == "it":
                g["ref"] = f"#{it.id}"
            g["through"] = [it.id if r == "it" else r for r in g.get("through", [])]
        # an object the last sub-goal could push may be touched while the robot is still beside it (within 1.2 m):
        # walking away from a door you just pushed through means brushing past it; but the plan goes round it
        g.setdefault("through", [])
        g["t_start"] = t
        for tid in self.pushed:
            tr = self.mem.get(tid)
            if tr is not None and tid not in g["through"] and math.hypot(tr.xy[0] - x, tr.xy[1] - y) < 1.2:
                g.setdefault("brush", []).append(tid)
        self._snap(list(g["through"]) + list(g.get("brush", [])))
        self.path, self.path_t = None, -1e9
        self.stuck_t, self.touch_t = 0.0, 0.0
        self.last_prog = (t, -1e9)
        g["swept"] = {}                                # where each pushable object has been during this sub-goal
        # relative to the page the LLM read (first sub-goal), else to the last sub-goal's intended heading
        nref = getattr(self, "next_ref", None)
        ref = self.ref_h if self.ref_h is not None else (nref if nref is not None else h)
        self.ref_h = None
        self.next_ref = None
        if g["kind"] == "goto" and g["through"]:
            self._plan_passage(g, x, y)
        if g["kind"] == "goto" and g.get("across") is not None:
            self._cross_plan(g, t, x, y)
            if self.cur is not g:
                return
        if g["kind"] == "walk":
            a = ref + g["heading"]
            g["target"] = (x + g["dist"] * math.cos(a), y + g["dist"] * math.sin(a))
            g["aim_h"] = wrap(a)
        if g["kind"] == "back":
            free, cell = self._straight_free(x, y, h, -g["dist"])
            if free < g["dist"] - 0.05:                # imagination: the body would back into something
                g["short"], g["dist"] = (g["dist"], cell), free
            g["target"] = (x - g["dist"] * math.cos(h), y - g["dist"] * math.sin(h))
            g["aim_h"] = wrap(ref)
        if g["kind"] == "turn":
            g["turned"], g["h_prev"] = 0.0, h
            if not g.get("look"):                      # what is left of the turn the page asked for
                g["deg"] = g["deg"] + math.degrees(wrap(ref - h))
                g["aim_h"] = wrap(h + math.radians(g["deg"]))
            else:
                g["aim_h"] = wrap(ref)
        if g["kind"] == "stand":
            g["until"] = t + g["secs"]
        if g["kind"] == "search" and not g.get("spun_start") and self.mem.coverage_near((x, y), 2.5) < 0.5:
            g["spun_start"] = True
            self.goals.insert(0, dict(g))
            self.cur = {"kind": "turn", "deg": 360.0, "text": "look around (search)", "look": True,
                        "words": g["words"], "t0": t, "p0": (x, y), "h0": h, "turned": 0.0, "h_prev": h,
                        "through": [], "swept": {}}
            g = self.cur
        self.status = f"doing: {g['text']}"

    def progress(self):
        g = self.cur
        if g is None:
            return "no current sub-goal"
        x, y, h = self.fus.pose()
        if g["kind"] in ("walk", "back"):
            done = math.hypot(x - g["p0"][0], y - g["p0"][1])
            return f"{g['text']}: {done:.1f} of {g['dist']:.1f} m"
        if g["kind"] == "goto":
            tr = self.mem.get(g["ref"])
            dist = math.hypot(tr.xy[0] - x, tr.xy[1] - y) if tr else float("nan")
            return f"{g['text']}: {dist:.1f} m to go (to its centre)"
        if g["kind"] == "turn":
            return f"{g['text']}: {abs(math.degrees(g['turned'])):.0f} of {abs(g['deg']):.0f} deg"
        return g["text"]

    def _event(self, t, kind, text):
        self.events.append((t, kind, text))

    # ------------------------------------------------------------ one tick (10 Hz)
    def tick(self, t, flags, touch, dt):
        self.t = t
        x, y, h = self.fus.pose()
        self._crumb(x, y, h)
        if flags.get("fall"):
            return self._cmd(0.0, 0.0, dt, "fallen")
        if self.skill_run is not None:
            r = self.skill_run
            if not r.get("done") and t - r["t0"] < K.T_MAX + 3.0:
                self.status = f"crossing #{r['id']} with {r['spec']['name']}"
                return self.v_now, self.y_now              # the server drives the legs from skill_cmd (50 Hz)
            ok = bool(r.get("done"))
            sp = self.skills.get(r["spec"]["name"])
            if sp is not None:
                sp.setdefault("real", []).append({"t": round(t, 1), "ok": ok, "trench": r["id"],
                                                  "width": round(r["w"], 3)})
            self.bank_dirty = True
            self.skill_run = None
            ter_ = getattr(self.mem, "ter", None)
            if ter_ is not None:                       # the map was not fed during the skill: the floor now
                ter_._robot_level((x, y))
            self.trail = []                            # the way back is across the jump: nothing to retrace
            self.v_now, self.y_now = (r["spec"]["v_a"] if ok else 0.0), 0.0
            gc = self.cur
            if gc is not None and gc.get("cross") is not None:
                gc["cross"]["phase"] = "done"
            if not ok:
                self._fail(t, "crossing", f"the crossing of #{r['id']} with {r['spec']['name']} did not get 0.6 m "
                                          f"past the far edge, facing the way across, in {K.T_MAX + 3.0:.0f} s")
                return self._cmd(0.0, 0.0, dt, "stopped")
            self._event(t, "crossed", f"crossed #{r['id']} with {r['spec']['name']}")
            self.path, self.last_prog = None, (t, -1e9)
        if self.micro:
            g = self.micro[0]
            if g["kind"] == "wait":
                if t >= g["until"]:
                    self.micro.pop(0)
                    self.last_prog = (t, -1e9)
                return self._cmd(0.0, 0.0, dt, "repair: " + g["text"])
            if g["kind"] == "arc":
                v, yaw, fin = self._arc_step(g, x, y, h)
            elif g["kind"] == "retrace":
                v, yaw, fin = self._retrace_step(g, x, y, h, t)
            else:
                v, yaw, fin = self._straight(g, x, y, h, backward=g.get("backward", False))
            if fin:
                self.micro.pop(0)
                self.last_prog = (t, -1e9)
            return self._cmd(v, yaw, dt, "repair: " + g["text"])
        g = self.cur
        if g is None:
            return self._cmd(0.0, 0.0, dt, "idle")
        self.status = f"doing: {g['text']}"
        for tid in list(g.get("brush", [])):
            tr = self.mem.get(tid)
            if tr is None or math.hypot(tr.xy[0] - x, tr.xy[1] - y) > 1.2:
                g["brush"].remove(tid)
        through = set(g.get("through", []))
        soft = through | set(g.get("brush", []))         # may be touched: turns, set-off and imagination ignore them
        # what the robot is moving (a door it pushes or brushes) is no landmark: the lidar matcher leaves out where it
        # can swing
        dyn = []
        ps0 = g.get("passage")
        if ps0 is not None and ps0["phase"] in ("face", "push", "done"):
            sw0 = self._swing_of(ps0)
            if math.hypot(sw0[0] - x, sw0[1] - y) < 1.5:
                dyn.append(sw0)
        for tid in g.get("brush", []):
            if tid in getattr(self, "swings", {}):
                dyn.append(self.swings[tid])
        self.fus.dynamic = (t, dyn)
        for tid in through:
            tr = self.mem.get(tid)
            if tr is not None:
                sw = g["swept"].setdefault(tid, [])
                if not sw or min(math.hypot(tr.xy[0] - a, tr.xy[1] - b) for a, b in sw) > 0.15:
                    sw.append((float(tr.xy[0]), float(tr.xy[1])))
        self._sweep = g["swept"]
        touching = [k for k, f in touch.items() if f > 1.0]
        if touching and not through and not g.get("brush"):
            self.touch_t += dt
            if self.touch_t > 0.4:
                self._fail(t, "touch", f"something is touching your {', '.join(touching)} side; stopped")
                return self._cmd(0.0, 0.0, dt, "stopped (touch)")
        else:
            self.touch_t = 0.0
        if flags.get("slip_s", 0.0) > 1.0:
            self._fail(t, "stuck", "your legs are moving but the lidar says you are not (stuck or slipping); stopped")
            return self._cmd(0.0, 0.0, dt, "stopped (stuck)")
        if g.get("align_to") is not None:
            err = wrap(g["align_to"] - h)
            if abs(err) < math.radians(4) or t - g["align_t"] > 6.0:
                g["align_to"], g["aligned"] = None, True
                return self._finish(t, dt)
            if g.get("align_way") is None:
                g["align_way"] = self._turn_way(x, y, h, err, through=tuple(soft)) or \
                    math.copysign(1.0, err)
            return self._cmd(0.0, g["align_way"] * min(YAW_MAX, max(0.25, 1.5 * abs(err))), dt,
                             self.status + " (facing the way it was meant to end)")
        k = g["kind"]
        if k == "done":
            self._event(t, "done", "you declared the task done")
            self.cur = None
            return self._cmd(0.0, 0.0, dt, "done")
        if k == "learn":
            st = g.setdefault("learn", {"phase": "ask"})
            tr = self.mem.get(g["ref"])
            if tr is None:
                self._fail(t, "lost", f"#{g['ref']} is no longer remembered")
                return self._cmd(0.0, 0.0, dt, "stopped")
            if st["phase"] == "ask":
                st.update(phase="wait", t0=t, feature=self._feature(tr, xy=self.fus.pose()[:2]))
                self.learn_req = {"name": g["name"], "parent": dict(self.skills[g["parent"]]),
                                  "bank": [dict(v) for v in self.skills.values()],
                                  "feature": st["feature"], "t": t}
            res = self.learn_res
            if res is None:
                return self._cmd(0.0, 0.0, dt, f"learning {g['name']} from {g['parent']} in imagination "
                                               f"({t - st['t0']:.0f} s so far)")
            self.learn_res = None
            if res.get("error"):
                self._fail(t, "learn", f"the search failed: {res['error']}")
                return self._cmd(0.0, 0.0, dt, "stopped")
            par = res.get("parent") if res.get("parent") in self.skills else g["parent"]
            parent = self.skills[par]
            sp = dict(res["spec"])
            sp.update(name=g["name"], parent=par, words=g["words"] or f"made from {par} for #{tr.id}",
                      change=K.change_words(parent, sp), imagined=[res["ok"], res["n"]], feature=st["feature"],
                      made_t=round(t, 1), search_s=round(t - st["t0"], 1), real=[])
            sp["for"] = tr.id
            self.skills[g["name"]] = sp
            self.bank_dirty = True
            g["note"] = (f"made {g['name']} from {par}: {sp['change']}; it crossed #{tr.id} ("
                         f"{K.feature_words(st['feature'])}) in {res['ok']} of {res['n']} imagined tries; the search "
                         f"took {t - st['t0']:.0f} s" + K.learn_words(res))
            return self._finish(t, dt)
        if k == "stand":
            if t >= g["until"]:
                return self._finish(t, dt)
            return self._cmd(0.0, 0.0, dt, self.status)
        if k == "turn":
            g["turned"] += wrap(h - g["h_prev"])
            g["h_prev"] = h
            rem = math.radians(g["deg"]) - g["turned"]
            if g.get("look_done") or abs(rem) < math.radians(4):
                if g.get("look") and not g.get("words"):
                    # a look around ends with a second look at what it saw only once
                    g["look_done"] = True
                    once = [tr for tr in self.mem.tentative() if tr.first_t >= g.get("t_start", -1e9)]
                    once = sorted(once, key=lambda tr: math.hypot(tr.xy[0] - x, tr.xy[1] - y))[:3]
                    rc = self._recheck(g, once, t, x, y, h, dt)
                    if rc is not None:
                        return rc
                return self._finish(t, dt)
            if t - g.get("checked_t", -1e9) > 1.0:
                g["checked_t"] = t
                occ = self._occ(soft)
                if self._sweep_hit(x, y, h, rem, occ):
                    other = rem - math.copysign(2 * math.pi, rem)
                    if not g.get("look") and not self._sweep_hit(x, y, h, other, occ):
                        g["deg"] = math.degrees(g["turned"] + other)      # the other way round, same heading
                        rem = other
                    else:
                        fix = self._turn_clear(x, y, h, soft, rem, either=not g.get("look"))
                        if fix is not None:
                            return self._repair(t, fix, dt)
            top = self.look_rate if g.get("look") else YAW_MAX
            if g.get("look") and g.get("words"):
                # searching: something seen once that may be what is searched for: turn back to it and hold still
                # for a second look, then scan on
                rc = self._recheck(g, self.mem.find(g["words"], tentative=True), t, x, y, h, dt)
                if rc is not None:
                    return rc
            return self._cmd(0.0, math.copysign(min(top, max(0.2, 1.5 * abs(rem))), rem), dt, self.status)
        if k == "turn_to":
            tr = self.mem.get(g["ref"])
            if tr is None:
                self._fail(t, "lost", f"{g['ref']} is no longer remembered")
                return self._cmd(0.0, 0.0, dt, "stopped")
            rem = wrap(math.atan2(tr.xy[1] - y, tr.xy[0] - x) - h)
            if abs(rem) < math.radians(5):
                return self._finish(t, dt)
            if t - g.get("checked_t", -1e9) > 1.0:
                g["checked_t"] = t
                g["way"] = self._turn_way(x, y, h, rem, soft)
                if g["way"] is None:
                    fix = self._turn_clear(x, y, h, soft, rem)
                    if fix is not None:
                        return self._repair(t, fix, dt)
            way = g.get("way") or math.copysign(1.0, rem)
            return self._cmd(0.0, way * min(YAW_MAX, max(0.35, 1.5 * abs(rem))), dt, self.status)
        if k == "back":
            v, yaw, fin = self._straight(g, x, y, h, backward=True)
            if fin:
                if g.get("short") is not None:
                    d0, cell = g["short"]
                    what = (f": backing further would put your body into {self._cell_words(*cell)} at map "
                            f"({cell[0]:.1f}, {cell[1]:.1f})") if cell is not None else ""
                    self._fail(t, "short", f"backed {math.hypot(x - g['p0'][0], y - g['p0'][1]):.2f} m of the "
                                            f"{d0:.2f} m asked for{what}")
                    return self._cmd(0.0, 0.0, dt, "stopped (short of the distance asked for)")
                return self._finish(t, dt)
            return self._cmd(v, yaw, dt, self.status)
        if k == "search":
            found = self.mem.find(g["words"])
            if not found:
                rc = self._recheck(g, self.mem.find(g["words"], tentative=True), t, x, y, h, dt)
                if rc is not None:
                    return rc
            if found:
                tr = min(found, key=lambda tr: math.hypot(tr.xy[0] - x, tr.xy[1] - y))
                self.mem.last_found = tr.id
                desc = f"#{tr.id} {tr.colour or ''} {tr.label}".replace("  ", " ")
                if self.goals:
                    # the LLM chained sub-goals after the search: carry on with them ('it' = this object)
                    self._event(t, "found_go_on", f"found what you searched for: {desc}; going on")
                    return self._finish(t, dt)
                self._event(t, "found", f"found what you searched for: {desc}")
                self.cur = None
                self.goals = []
                return self._cmd(0.0, 0.0, dt, "found")
            face = g.get("face")
            if face is not None:
                err = wrap(math.atan2(face[1] - y, face[0] - x) - h)
                if abs(err) > math.radians(15) and g.get("face_way_t") != g["face_t"]:
                    g["face_way_t"] = g["face_t"]
                    g["face_way"] = self._turn_way(x, y, h, err)
                if g.get("face_way") is None:
                    face = None                            # turning there is not clear: carry on searching
                if face is not None and abs(err) > math.radians(15) and t - g["face_t"] < 8.0:
                    err = math.copysign(abs(err), g["face_way"]) if g["face_way"] != math.copysign(1.0, err) else err
                    self.last_prog = (t, -1e9)
                    return self._cmd(0.0, float(np.clip(1.5 * err, -self.look_rate, self.look_rate)), dt,
                                     self.status + " (looking into unsearched floor)")
                if face is not None and abs(err) <= math.radians(15):
                    # facing it: hold until a frame taken this way has been processed (two while the point faced is
                    # still not searched), so the look counts before the robot turns away
                    g.setdefault("faced_t", t)
                    nf = self.mem.frames_since(g["faced_t"])
                    if (nf < 1 or (nf < 2 and not self.mem.searched_at(face))) and \
                            t - g["faced_t"] < 2.0 * self.look_hold:
                        self.last_prog = (t, -1e9)
                        return self._cmd(0.0, 0.0, dt, self.status + " (looking into unsearched floor)")
                g.pop("faced_t", None)
                g["face"] = None
                g["target"] = None
            ap = g.get("approach")
            if ap is not None:
                atr = self.mem.get(ap["id"])
                if atr is None or atr.gone or atr.confirmed or t - ap["t0"] > 20.0:
                    g["approach"], ap, g["target"] = None, None, None
                elif g.get("target") != ap["xy"]:
                    g["target"], g["centre"], g["pick_t"] = ap["xy"], tuple(atr.xy), t
                    self.path, self.last_prog = None, (t, -1e9)
            if ap is None and (g.get("target") is None or t - g.get("pick_t", -1e9) > 2.0):
                tried = g.setdefault("tried", [])
                un = [u for u in self.mem.unsearched((x, y, h), max_n=8)
                      if all(math.hypot(u[4][0] - a, u[4][1] - b) > 0.6 for a, b in tried)]
                if not un:
                    if not g.get("spun"):
                        g["spun"] = True
                        self.micro = []
                        self.goals.insert(0, dict(g))
                        self.cur = {"kind": "turn", "deg": 360.0, "text": "look around (search)", "look": True,
                                    "words": g["words"]}
                        self._start(self.cur, t)
                        return self._cmd(0.0, 0.0, dt, self.status)
                    unr = g.get("unreachable", [])
                    if unr:
                        p_ = min(unr, key=lambda p: math.hypot(p[0] - x, p[1] - y))
                        self._fail(t, "searched", f"no unsearched floor you can reach is left and no {g['words']} "
                                                  f"seen; {len(unr)} place(s) still to look at cannot be reached on "
                                                  f"the map (the nearest at map {p_[0]:+.1f}, {p_[1]:+.1f})"
                                   + self._drop_words(x, y, p_))
                        return self._cmd(0.0, 0.0, dt, "stopped")
                    self._fail(t, "searched", f"no unsearched floor left and no {g['words']} seen")
                    return self._cmd(0.0, 0.0, dt, "stopped")
                near_pt = un[0][4]
                if g.get("target") is None or np.linalg.norm(np.asarray(g["target"]) - near_pt) > 0.3:
                    self.last_prog = (t, -1e9)
                    self.path = None
                g["target"], g["pick_t"], g["centre"] = tuple(near_pt), t, tuple(un[0][3])
        cr = g.get("cross")
        if cr is not None and cr["phase"] not in ("stage", "line", "done"):
            return self._cross_tick(g, cr, t, x, y, h, dt)
        ps = g.get("passage")
        if ps is not None and ps["phase"] == "face":
            err = wrap(math.atan2(-ps["normal"][1], -ps["normal"][0]) - h)
            if abs(err) < math.radians(6):
                ps["phase"] = "push"
                self.path, self.last_prog = None, (t, -1e9)
                g["end_gap"] = 0.0
            else:
                if ps.get("way") is None:
                    ps["way"] = self._turn_way(x, y, h, err) or math.copysign(1.0, err)
                return self._cmd(0.0, ps["way"] * min(YAW_MAX, max(0.25, 1.5 * abs(err))), dt,
                                 self.status + " (lining up with the door)")
        if ps is not None and ps["phase"] in ("approach", "push"):
            if ps["phase"] == "approach":
                # nearer and straighter looks place the door better: keep its middle up to date while approaching
                tr = self.mem.get(ps["id"])
                if tr is not None and t - ps.get("upd_t", -1e9) > 1.0:
                    ps["upd_t"] = t
                    n = np.asarray(ps["normal"])
                    c0 = (np.asarray(ps["front"]) + np.asarray(ps["behind"])) / 2
                    u = np.asarray([-n[1], n[0]])
                    shift = float(np.dot(np.asarray(tr.xy) - c0, u))
                    if 0.03 < abs(shift) < 0.4:
                        ps["front"] = tuple(np.asarray(ps["front"]) + u * shift)
                        ps["behind"] = tuple(np.asarray(ps["behind"]) + u * shift)
                        wp = self.mem.get(g["ref"]) if g.get("ref") else None
                        if wp is not None and wp.virtual and (getattr(wp, "anchor", None) or (None,))[0] == ps["id"]:
                            wp.xy = np.asarray(wp.xy, float) + u * shift     # it moves with the door's middle
                        self.path = None
                target, stop_r = ps["front"], 0.1
                through = set()                            # the door is an obstacle until the robot is lined up
            else:
                target, stop_r = ps["behind"], 0.15
        else:
            target, stop_r = self._target(g, x, y)
        if target is None:
            return self._cmd(0.0, 0.0, dt, "stopped")
        dist = math.hypot(target[0] - x, target[1] - y)
        moved = g.get("end_gap", 0.0) > stop_r and self.path and \
            (self._at_path_end(x, y) if k == "goto" and ps is None else
             math.hypot(self.path[-1][0] - x, self.path[-1][1] - y) < 0.2)
        if (dist <= stop_r or moved) and ps is not None and ps["phase"] in ("approach", "push"):
            ps["phase"] = "face" if ps["phase"] == "approach" else "done"
            self.path, self.last_prog = None, (t, -1e9)
            g["end_gap"] = 0.0
            return self._cmd(0.0, 0.0, dt, self.status)
        v_keep = self.v_now
        crossed = False
        if k == "walk" and g.get("aim_h") is not None:
            # a walk also ends when it crosses the line through its end point, a little to one side of it
            c, s_ = math.cos(g["aim_h"]), math.sin(g["aim_h"])
            along = (target[0] - x) * c + (target[1] - y) * s_
            crossed = along <= 0.04 and abs(-(target[0] - x) * s_ + (target[1] - y) * c) < 0.3
        if cr is not None and cr["phase"] in ("stage", "line") and (dist <= stop_r or moved):
            cr["phase"] = "line" if cr["phase"] == "stage" else "face"
            self.path, self.last_prog = None, (t, -1e9)
            return self._cmd(v_keep, 0.0, dt, self.status + " (lining up for the run-up)") \
                if cr["phase"] == "line" else self._cmd(0.0, 0.0, dt, self.status + " (at the run-up point)")
        if dist <= stop_r or moved or crossed:
            if moved and not crossed and k == "goto" and g.get("within") is not None and dist > g["within"] + 0.05:
                why_ = self._drop_words(x, y, target)          # a trench or step across the way, named (withinwhy)
                self._fail(t, "short", f"{g['text']}: stopped with your centre {dist:.2f} m from {g['ref']}'s centre, "
                                       f"not within the {g['within']:.2f} m asked for: " +
                           (why_[2:] if why_ else "something stands in the way of every nearer point on the map"))
                return self._cmd(0.0, 0.0, dt, "stopped (short of the point asked for)")
            if moved and not crossed and k == "walk" and dist - stop_r >= max(0.25, 0.5 * g["dist"]):
                self._fail(t, "short", f"got {math.hypot(x - g['p0'][0], y - g['p0'][1]):.2f} m of the "
                                        f"{g['dist']:.2f} m asked for: the point asked for is too close to an "
                                        f"obstacle, or something stands in the way of every way there")
                return self._cmd(0.0, 0.0, dt, "stopped (short of the distance asked for)")
            if moved and not crossed and k != "search" and dist - stop_r >= 0.1:
                why_ = self._drop_words(x, y, target) if k == "goto" and g.get("within") is None and \
                    dist - stop_r >= 0.5 else ""
                if why_:                         # a step or trench across the way to a point, named as for a box (pointdrop)
                    self._fail(t, "short", f"{g['text']}: stopped {dist - stop_r:.1f} m short of the point asked for: "
                                           + why_[2:])
                    return self._cmd(0.0, 0.0, dt, "stopped (short of the point asked for)")
                g["note"] = f"stopped {dist - stop_r:.1f} m short: the point asked for is too close to an obstacle"
            if k == "search":
                g["face"], g["face_t"] = g.get("centre"), t
                g.setdefault("tried", []).append(tuple(target))
                g["approach"] = None
                return self._cmd(0.0, 0.0, dt, self.status)
            return self._finish(t, dt)
        # plan (2 Hz, or when there is none)
        if self.path is None or t - self.path_t > 0.5:
            cm = self._plan_map(through, g)
            self.cm = cm
            path = self._fit_end(cm.astar((x, y), target), x, y, h, soft)
            self.path_t = t
            if path is None and k == "search":
                # a place to look at that the planner cannot reach (beyond a trench, behind a wall): the next one
                g.setdefault("tried", []).append(tuple(target))
                g.setdefault("unreachable", []).append(tuple(target))
                g["target"], g["approach"], g["face"] = None, None, None
                self.path, self.last_prog = None, (t, -1e9)
                return self._cmd(0.0, 0.0, dt, self.status)
            if path is None:
                self._fail(t, "blocked", f"no clear path to {g['text'].split(' ', 2)[-1]} on the map"
                           + self._drop_words(x, y, target))
                return self._cmd(0.0, 0.0, dt, "stopped (no path)")
            self.path = path
            g["end_gap"] = math.hypot(path[-1][0] - target[0], path[-1][1] - target[1])
        v, yaw, turning = self._pursue(x, y, h, dist, stop_r, target=target)
        # imagination: a turn on the spot sweeps a circle; walking sweeps the footprint along the path
        if turning:
            if t - g.get("turn_ok_t", -1e9) > 1.0:
                g["turn_ok_t"] = t
                g["turn_way"] = self._turn_way(x, y, h, self._pursue_err, soft)
                if g["turn_way"] is None:
                    fix = self._turn_clear(x, y, h, soft, self._pursue_err)
                    if fix is not None:
                        return self._repair(t, fix, dt)
            if g.get("turn_way") is not None:
                yaw = g["turn_way"] * YAW_MAX
        else:
            g["turn_ok_t"] = -1e9
        hit = None if turning else self._imagine_path(x, y, h, soft, self._walk_left(x, y, dist, stop_r))
        if hit is not None and g.get("searched_t", -1e9) < t - 3.0:
            # imagination says the body would hit something: a small search for a fix the robot can make alone
            g["searched_t"] = t
            fix = self._repair_search(x, y, h, target, stop_r, through, soft)
            if fix is not None:
                self.path = None
                if fix == "wait" and self._repair_limit(t):
                    return self._cmd(0.0, 0.0, dt, "stopped (repairs getting nowhere)")
                if fix == "wait":
                    self.micro.append({"kind": "wait", "until": t + 1.5, "text": "wait 1.5 s (imagined: something "
                                       "moving is in the way)"})
                    self._event(t, "repair", self.micro[-1]["text"])
                    return self._cmd(0.0, 0.0, dt, "repair: " + self.micro[-1]["text"])
                return self._repair(t, fix, dt)
        if hit is not None:
            self.path = None                               # replan from the newest map first, away from the hit
            self._avoid(t)
            g["imagine_n"] = g.get("imagine_n", 0) + 1
            if g["imagine_n"] > 6:
                self._fail(t, "imagined", f"the way ahead keeps running into something {hit:.1f} m ahead")
                return self._cmd(0.0, 0.0, dt, "stopped (imagined collision)")
            return self._cmd(0.0, 0.0, dt, "replanning")
        # progress watchdog: no progress for 4 s while commanded to move (progress: the planned path left to walk)
        prog = -self._path_left(x, y)
        # a replan on a newer map may show the way is longer: count progress on the new plan from here, not against
        # the best mark of an older, shorter plan (a few times per sub-goal, so a robot really stuck still stops)
        pp = getattr(self, "_prev_prog", None)
        if pp is not None and self.last_prog[1] != -1e9 and prog < pp - 0.2 and g.get("rebase_n", 0) < 6:
            g["rebase_n"] = g.get("rebase_n", 0) + 1
            self.last_prog = (t, prog)
        self._prev_prog = prog
        if self.last_prog[1] == -1e9 or getattr(self, "prog_h", None) is None:
            self.prog_h = h
        rotated = abs(wrap(h - self.prog_h)) > math.radians(10)     # turning counts only if the heading moves
        if (turning and rotated) or prog > self.last_prog[1] + 0.1:
            self.last_prog = (t, max(prog, self.last_prog[1]) if not turning else prog)
            self.prog_h = h
        elif t - self.last_prog[0] > (8.0 if through else 4.0):
            self._fail(t, "stuck", f"no progress for {8 if through else 4} s")
            return self._cmd(0.0, 0.0, dt, "stopped (no progress)")
        return self._cmd(v, yaw, dt, self.status)

    # ------------------------------------------------------------ skills across a trench
    @staticmethod
    def _feature(tr, xy=None, n=None):
        """The trench or step as the robot believes it, for imagination. A trench: its measured width; its depth
        unseen, so deep. A step: its rise the way it is crossed (+ up, - down): along n when given (the crossing's
        direction), else from the side xy is on."""
        if tr.label == "step":
            rise = float(tr.z[1] - tr.z[0])
            sn = np.asarray(getattr(tr, "n", (1.0, 0.0)), float)
            if n is not None:
                up = float(np.dot(np.asarray(n, float), sn)) >= 0.0
            else:
                up = float(np.dot(np.asarray(xy, float) - np.asarray(tr.xy, float), sn)) < 0.0
            return {"kind": "step", "rise": round(rise if up else -rise, 3)}
        return {"kind": "trench", "width": round(float(tr.size[1]), 3), "depth": 0.4}

    def _cross_geom(self, cr, tr):
        """The crossing from the trench's newest estimate: across its line at the chosen point."""
        u = np.asarray([math.cos(tr.yaw), math.sin(tr.yaw)])
        n = np.asarray([-u[1], u[0]])
        if float(np.dot(n, cr["n_far"])) < 0:
            n = -n
        w = float(tr.size[1])
        cp = np.asarray(tr.xy) + u * float(np.dot(np.asarray(cr["cp"]) - np.asarray(tr.xy), u))
        cr["n"], cr["w"] = (float(n[0]), float(n[1])), w
        e = cp - n * 0.5 * w
        cr["edge"] = (float(e[0]), float(e[1]))
        cr["heading"] = math.atan2(n[1], n[0])
        cr["stage"] = (float(e[0] - n[0] * K.X0), float(e[1] - n[1] * K.X0))
        cr["pre"] = (float(e[0] - n[0] * (K.X0 + 0.5)), float(e[1] - n[1] * (K.X0 + 0.5)))

    def _check_key(self, sp, tr, cr):
        """A skill's checks pool per trench and side: a jump from the other side starts from other ground (round 4
        episode 8: 27 of 36 from the far side pooled with the near side's 12 of 12 reached the 80% bar, and fell).
        The side is the jump's direction against the first jump direction seen across that trench.
        poolnums: and per MOTION, not per name: a copy under a new name (a learn that made no change) is the same
        motion, and its checks count with the original's (lo_orange_6164_s35: hopc refused at 34 of 36 with 2
        falls; its unchanged copy hop1 started a fresh count and jumped at 35 of 36)."""
        n = np.asarray(cr["n"], float)
        ref = self.side_ref.setdefault(tr.id, (float(n[0]), float(n[1])))
        key = (SM.motion_key(sp), tr.id, 1 if float(np.dot(n, np.asarray(ref))) >= 0.0 else -1)
        names = self.check_names.setdefault(key, [])
        if sp["name"] not in names:
            names.append(sp["name"])
        return key

    def _cross_plan(self, g, t, x, y):
        tr, tgt = self.mem.get(g["across"]), self.mem.get(g["ref"])
        if tr is None or tgt is None:
            self._fail(t, "lost", "the trench or the place to go is no longer remembered")
            return
        name = g.get("skill")
        if name is None:
            way = self._feature(tr, xy=(x, y)).get("rise", 0.0) >= 0.0 if tr.label == "step" else None
            made = [sp for sp in self.skills.values() if sp.get("for") == tr.id and
                    (way is None or (sp["feature"].get("rise", 0.0) >= 0.0) == way)]
            if not made:
                self._fail(t, "no_skill", f"no skill made for #{tr.id}" + ("" if way is None else
                                          f" going {'up' if way else 'down'} it") + " yet: learn one first (learn NAME "
                                          f"from SKILL for #{tr.id}: WORDS), or name one (with NAME)")
                return
            name = max(made, key=lambda sp: sp["imagined"][0] / max(1, sp["imagined"][1]))["name"]
        if name not in self.skills:
            self._fail(t, "no_skill", f"no skill called {name}")
            return
        u = np.asarray([math.cos(tr.yaw), math.sin(tr.yaw)])
        n = np.asarray([-u[1], u[0]])
        p0, p1, c = np.asarray([x, y]), np.asarray(tgt.xy, float), np.asarray(tr.xy, float)
        s0, s1 = float((p0 - c) @ n), float((p1 - c) @ n)
        if s0 * s1 > 0:
            who = f"#{tgt.id}" if not tgt.virtual else f"waypoint {tgt.name}"             # (wayname)
            self._fail(t, "across", f"{who} is on your side of #{tr.id}: nothing to cross")
            return
        a = float((p0 - c) @ u) + float((p1 - p0) @ u) * (s0 / (s0 - s1))
        half = 0.5 * float(tr.size[0])
        mg = min(0.35, half)
        a = float(np.clip(a, -half + mg, half - mg))
        nf = -math.copysign(1.0, s0) * n
        a, lane_note = self._clear_lane(tr, c, u, nf, a, half, mg)            # (landlane)
        cr = {"phase": "stage", "id": tr.id, "n_far": tuple(nf), "cp": tuple(c + u * a),
              "skill": name, "lane_note": lane_note}
        if lane_note:
            self._event(t, "lane", lane_note)
        self._cross_geom(cr, tr)
        g["cross"] = cr

    LAND_M, STOP_M, LANE_PAD = 1.30, 0.20, 0.10   # the lane kept clear to land in

    def _clear_lane(self, tr, c, u, nf, a0, half, mg):
        """The crossing point nearest a0 along the feature's line whose run-up and landing lane holds nothing the
        robot remembers (objects, lidar-occupied cells). Returns (a, note); note is '' when a0 itself is clear or
        no lane is."""
        w = float(tr.size[1])
        back = 0.5 * w + K.X0 + self.hx                    # the lane starts behind the run-up's start
        ahead = 0.5 * w + self.LAND_M + self.hx + self.STOP_M
        lane_hw = self.half_w + self.LANE_PAD
        pts, rad, names = [], [], []
        for o in self.mem.tracks:
            if o.virtual or o.gone or not o.confirmed:
                continue
            pts.append(np.asarray(o.xy, float)[:2])
            rad.append(max(0.1, 0.5 * math.hypot(*(list(o.size) + [0.0, 0.0])[:2])))
            names.append(f"#{o.id} {(o.colour + ' ') if o.colour else ''}{o.label}")
        occ = self.fus.grid.occupied()
        lo = np.minimum.reduce([c + u * (-half) - nf * back, c + u * half - nf * back,
                                c + u * (-half) + nf * ahead, c + u * half + nf * ahead]) - lane_hw
        hi = np.maximum.reduce([c + u * (-half) - nf * back, c + u * half - nf * back,
                                c + u * (-half) + nf * ahead, c + u * half + nf * ahead]) + lane_hw
        i0, j0 = np.clip(np.floor((lo + HALF) / RES).astype(int), 0, occ.shape[0] - 1)
        i1, j1 = np.clip(np.floor((hi + HALF) / RES).astype(int) + 1, 0, occ.shape[0])
        ii, jj = np.nonzero(occ[i0:i1, j0:j1])
        cells = np.stack([(ii + i0 + 0.5) * RES - HALF, (jj + j0 + 0.5) * RES - HALF], axis=1) if ii.size else \
            np.zeros((0, 2))
        P = np.concatenate([np.asarray(pts).reshape(-1, 2), cells]) if pts or cells.size else np.zeros((0, 2))
        R = np.concatenate([np.asarray(rad, float), np.full(len(cells), 0.5 * RES)])
        if not len(P):
            return a0, ""
        along = (P - c) @ nf
        lat0 = (P - c) @ u

        def blockers(a):
            hit = (along > -back - R) & (along < ahead + R) & (np.abs(lat0 - a) < lane_hw + R)
            return np.nonzero(hit)[0]

        b0 = blockers(a0)
        if not b0.size:
            return a0, ""
        lo_a, hi_a = -half + mg, half - mg
        for k in range(1, int(2 * half / 0.05) + 2):
            for a in (a0 + 0.05 * k, a0 - 0.05 * k):
                if lo_a <= a <= hi_a and not blockers(a).size:
                    who = [names[i] for i in b0 if i < len(names)]
                    what = ", ".join(who) if who else "something the lidar sees"
                    side = "left" if (a - a0) * float(nf[0] * u[1] - nf[1] * u[0]) > 0 else "right"
                    return a, (f"crossing {abs(a - a0):.2f} m to the {side} of the straight line to keep {what} "
                               f"out of the run-up and landing")
        return a0, ""

    def _cross_tick(self, g, cr, t, x, y, h, dt):
        tr = self.mem.get(cr["id"])
        if tr is None:
            self._fail(t, "lost", f"#{cr['id']} is no longer remembered")
            return self._cmd(0.0, 0.0, dt, "stopped")
        sp = self.skills[cr["skill"]]
        if cr["phase"] == "face":
            err = wrap(cr["heading"] - h)
            cr.setdefault("face_t0", t)
            if abs(err) < math.radians(1.0) or t - cr["face_t0"] > 10.0:   # within 1 deg: room for the settle's bounce
                cr["phase"], cr["t_settle"] = "settle", t
            else:
                return self._cmd(0.0, math.copysign(min(0.5, max(0.15, 1.5 * abs(err))), err), dt,
                                 self.status + " (facing across the trench square on)")
        if cr["phase"] == "settle":
            if t - cr["t_settle"] < 1.0 or abs(self.v_now) > 0.01 or abs(self.y_now) > 0.02:
                return self._cmd(0.0, 0.0, dt, self.status + " (settling before the run-up)")
            self._cross_geom(cr, tr)                     # the trench's newest estimate
            fx = (x - cr["edge"][0]) * cr["n"][0] + (y - cr["edge"][1]) * cr["n"][1]
            dx = K.X0 + fx                                # nearer than planned: +
            dh = wrap(h - cr["heading"])
            if (abs(dx) > 0.20 or abs(dh) > math.radians(6)) and cr.get("restage", 0) < 2:
                cr["restage"] = cr.get("restage", 0) + 1
                cr["phase"] = "stage"
                cr.pop("face_t0", None)
                self.path, self.last_prog = None, (t, -1e9)
                return self._cmd(0.0, 0.0, dt, self.status + " (back onto the run-up point)")
            if abs(dh) > math.radians(2.5) and cr.get("reface", 0) < 2:   # drifted back while settling (reface)
                cr["reface"] = cr.get("reface", 0) + 1
                cr["phase"] = "face"
                cr.pop("face_t0", None)
                return self._cmd(0.0, 0.0, dt, self.status + " (facing square on again)")
            cr.update(phase="check", dx=dx, dh=dh)
            self.check_req = {"spec": dict(sp), "feature": self._feature(tr, n=cr["n"]), "dx": dx, "dh": dh, "t": t,
                              "prior": list(self.check_hist.get(self._check_key(sp, tr, cr), (0, 0, 0)))}
            return self._cmd(0.0, 0.0, dt, self.status + " (imagining the crossing from here)")
        if cr["phase"] == "check":
            res = self.check_res
            if res is None:
                return self._cmd(0.0, 0.0, dt, self.status + " (imagining the crossing from here)")
            self.check_res = None
            k_ok, n_ok = int(round(res["rate"] * len(res["why"]))), len(res["why"])
            f_ok = res["why"].count("fell")
            key = self._check_key(sp, tr, cr)
            same = [n_ for n_ in self.check_names.get(key, []) if n_ != sp["name"]]     # poolnums
            k0, n0, f0 = (tuple(self.check_hist.get(key, (0, 0, 0))) + (0,))[:3]
            self.check_hist[key] = (k0 + k_ok, n0 + n_ok, f0 + f_ok)
            cr["check"] = [k_ok, n_ok]
            dec = K.check_decision(k_ok, n_ok, (k0, n0, f0), f_ok)
            if dec == "jump" and "own" in res and res["own"] < K.OWN_FRAC * res["own_ref"] - 1e-9:     # owntest
                self._fail(t, "imagined", f"imagination: {sp['name']} crosses #{tr.id} in {k_ok} of {n_ok} tries from "
                                          f"where you stand, but from here it does not do what its words say: its own "
                                          f"test scores {res['own']:.2f} here against {res['own_ref']:.2f} when it was "
                                          f"made (a jump needs at least {K.OWN_FRAC:.0%} of that); not jumping")
                return self._cmd(0.0, 0.0, dt, "stopped (imagined tries not like the skill)")
            if dec != "jump":
                whys = ", ".join(f"{n_} {w_}" for w_, n_ in sorted(
                    {w_: res["why"].count(w_) for w_ in res["why"]}.items(), key=lambda kv: -kv[1]))
                self._fail(t, "imagined", f"imagination: {sp['name']} crosses #{tr.id} ("
                                          f"{K.feature_words(self._feature(tr, n=cr['n']))} now) in {k_ok} of {n_ok} "
                                          f"tries from where you stand ({whys})"
                                          + (f"; with the earlier checks of {sp['name']}"
                                             + (f" and of {', '.join(same)} (the same numbers under another name)"
                                                if same else "")
                                             + f" on #{tr.id} from this side, "
                                             f"{k0 + k_ok} of "
                                             f"{n0 + n_ok} crossed and {f0 + f_ok} fell" if n0 else "")
                                          + f"; {K.CHECK_RULE}; not jumping")
                bad = [w_ for w_ in res["why"] if w_ != "crossed"]
                worst = max(set(bad), key=bad.count) if bad else "failed"
                worst = {"short": "came up short", "fell": "fell"}.get(worst, worst)
                return self._cmd(0.0, 0.0, dt, f"stopped (imagined tries {worst})")
            cr["phase"] = "run"
            self.skill_run = {"spec": dict(sp), "edge": cr["edge"], "n": cr["n"], "w": cr["w"], "t0": t,
                              "t_sw": None, "id": tr.id}
            self._event(t, "crossing", f"crossing #{tr.id} with {sp['name']} (imagined {k_ok} of "
                                       f"{len(res['why'])} from here"
                                       + (f"; own test {res['own']:.2f} of {res['own_ref']:.2f}" if "own" in res else "")
                                       + (f"; {cr['lane_note']}" if cr.get("lane_note") else "") + ")")
            return self._cmd(0.0, 0.0, dt, f"crossing #{tr.id} with {sp['name']}")
        return self._cmd(0.0, 0.0, dt, self.status)

    def skill_cmd(self, t, pose, odo=None):
        """50 Hz while a skill runs, as imagined: the run-up command until the nose is d_trig from the near edge,
        the burst for T_b seconds, the run-up command again until the centre is 0.6 m past the far edge. Progress is
        the corrected pose's at the skill's start plus the odometry-only distance since (as imagination counts it)."""
        r = self.skill_run
        sp = r["spec"]
        x, y, _ = pose
        if odo is None or "odo0" not in r:
            r["fx0"] = (x - r["edge"][0]) * r["n"][0] + (y - r["edge"][1]) * r["n"][1]
            r["odo0"] = odo
        if r["odo0"] is None or odo is None:
            fx = (x - r["edge"][0]) * r["n"][0] + (y - r["edge"][1]) * r["n"][1]
        else:
            fx = r["fx0"] + (odo[0] - r["odo0"][0]) * r["n"][0] + (odo[1] - r["odo0"][1]) * r["n"][1]
        if r["t_sw"] is None and fx + self.hx >= -sp["d_trig"]:
            r["t_sw"] = t
            self._event(t, "burst", f"burst of {sp['name']} with the nose {-(fx + self.hx):.3f} m before the near edge "
                                    f"(believed), {t - r['t0']:.2f} s after the skill's start")
        h_err = wrap(math.atan2(r["n"][1], r["n"][0]) - pose[2])     # to the way across (+ left)
        if fx > r["w"] + 0.6 and r["t_sw"] is not None and t - r["t_sw"] >= sp["T_b"] + K.STEADY and \
                abs(h_err) <= K.H_LAND:
            r["done"] = True
        if r["t_sw"] is not None and t - r["t_sw"] < sp["T_b"]:
            return SM.burst_cmd(sp)        # = cmd_of(gait_b, ...) unless the skill has its own offsets or masks
        c_a = K.cmd_of("trot", sp["v_a"], K.D.TROT["f"], K.D.TROT["duty"], K.D.TROT["swing"])
        return K.steer(c_a, h_err) if r["t_sw"] is not None else c_a

    def skill_resid(self, t):
        """The running skill's own joint motion at time t (added to the network's action during the burst, as
        imagined), or None. Call after skill_cmd in the same tick (skill_cmd sets the switch time)."""
        r = self.skill_run
        if r is None or r.get("t_sw") is None:
            return None
        sp = r["spec"]
        if sp.get("dq") is None or t - r["t_sw"] >= sp["T_b"]:
            return None
        return SM.resid_at(sp, t - r["t_sw"])

    def _drop_words(self, x, y, target):
        out = []
        for gtr in getattr(self.mem, "ground", []):
            u = np.asarray([math.cos(gtr.yaw), math.sin(gtr.yaw)])
            n = np.asarray([-u[1], u[0]])
            p0, p1, c = np.asarray([x, y]), np.asarray(target, float), np.asarray(gtr.xy, float)
            s0, s1 = float((p0 - c) @ n), float((p1 - c) @ n)
            if s0 * s1 < 0:
                a = float((p0 - c) @ u) + float((p1 - p0) @ u) * (s0 / (s0 - s1))
                if abs(a) <= 0.5 * gtr.size[0] + 0.5:
                    if gtr.label == "step":
                        f_ = self._feature(gtr, xy=(x, y))
                        out.append(f"#{gtr.id} step ({abs(f_['rise']):.2f} m {'up' if f_['rise'] >= 0 else 'down'} "
                                   f"to another floor level) lies across the way")
                    else:
                        out.append(f"#{gtr.id} trench ({gtr.size[1]:.2f} m wide, a drop in the floor) lies across "
                                   f"the way")
        return ("; " + "; ".join(out) + ": walking cannot cross it") if out else ""

    def _walk_left(self, x, y, dist, stop_r):
        """How far the robot will really walk from (x, y) on the current plan: to the target's stop circle, or to
        the plan's end when that comes first (a plan to an unreachable target ends at the nearest clear stance)."""
        return max(0.0, min(dist - stop_r, self._path_left(x, y)))

    def _path_left(self, x, y):
        p = self.path
        if not p or len(p) < 2:
            return 0.0
        return math.hypot(p[1][0] - x, p[1][1] - y) + sum(math.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1])
                                                          for i in range(1, len(p) - 1))

    def _recheck(self, g, cands, t, x, y, h, dt):
        """A second look at something seen once (each object once per sub-goal): face it, hold still for two
        detections, carry on when it is confirmed, cleared, or the hold runs out. None when there is nothing to do."""
        done = g.setdefault("rechecked", set())
        rc = g.get("recheck")
        if rc is None:
            ap = g.get("approach")
            new = [tr for tr in cands if tr.id not in done and not (ap and ap["id"] == tr.id)]
            if not new:
                return None
            tr = min(new, key=lambda tr: math.hypot(tr.xy[0] - x, tr.xy[1] - y))
            done.add(tr.id)
            rc = g["recheck"] = {"id": tr.id, "t0": t, "face_t": None}
        tr = self.mem.get(rc["id"])
        settled = tr is not None and tr.confirmed and not self.mem.unclear(tr, g.get("words"))
        if tr is None or settled or tr.gone or t - rc["t0"] > self.look_hold + 6.0:
            g["recheck"] = None
            return None
        err = wrap(math.atan2(tr.xy[1] - y, tr.xy[0] - x) - h)
        self.last_prog = (t, -1e9)                         # a deliberate hold: the watchdog counts from after it
        if abs(err) > math.radians(10) and rc["face_t"] is None:
            return self._cmd(0.0, float(np.clip(1.5 * err, -YAW_MAX, YAW_MAX)), dt, self.status + " (second look)")
        rc["face_t"] = rc["face_t"] or t
        if t - rc["face_t"] < self.look_hold:
            return self._cmd(0.0, 0.0, dt, self.status + " (second look)")
        g["recheck"] = None
        d = math.hypot(tr.xy[0] - x, tr.xy[1] - y)
        closer = g.setdefault("closer_done", set())
        unsure = self.mem.unclear(tr, g.get("words"))
        if g["kind"] == "search" and (not tr.confirmed or unsure) and not tr.gone and d > 1.6 and tr.id not in closer:
            # still only a possible sighting of what is searched for (or too little seen round it to tell what it
            # stands on): walk closer and look again
            closer.add(tr.id)
            done.discard(tr.id)
            u = (np.asarray([x, y]) - np.asarray(tr.xy, float)) / d
            g["approach"] = {"id": tr.id, "xy": tuple(np.asarray(tr.xy, float) + 1.2 * u), "t0": t}
            why = "too little seen round it" if (unsure and tr.confirmed) else "seen once"
            self._event(t, "repair", f"walk closer to #{tr.id} ({why} from {d:.1f} m) and look again")
        return None

    def _avoid(self, t):
        """Remember the occupied cell the imagined body touched (for 15 s): the planner treats the cells round it as
        blocked, so the next plan keeps the real (rectangular) footprint clear of it. The planner's round body and
        the real one disagree near corners; the imagination's finding is fed back, not ignored."""
        self.avoid = [e for e in getattr(self, "avoid", []) if t - e[2] < e[4]][-40:]
        for (a, b) in getattr(self, "_hit_cells", []):
            again = any(math.hypot(e[0] - a, e[1] - b) < 0.5 and t - e[2] < 30.0 for e in self.avoid)
            # a second imagined collision near the first: the way there is too tight for the body as it really
            # walks; close it so the next plan goes round
            self.avoid.append((a, b, t, 0.35, 60.0) if again else (a, b, t, 0.12, 15.0))
            if again:
                self.closed_n = getattr(self, "closed_n", 0) + 1
        self._occ_key = None

    def _avoid_mask(self, occ, t):
        """The cells round each remembered imagined collision become obstacles (in place, and returned)."""
        n = occ.shape[0]
        for (a, b, tt, r, life) in getattr(self, "avoid", []):
            if t - tt < life:
                i0, i1 = max(0, int((a - r + HALF) / RES)), min(n, int((a + r + HALF) / RES) + 1)
                j0, j1 = max(0, int((b - r + HALF) / RES)), min(n, int((b + r + HALF) / RES) + 1)
                ii, jj = np.ogrid[i0:i1, j0:j1]
                occ[i0:i1, j0:j1] |= (((ii + 0.5) * RES - HALF - a) ** 2 + ((jj + 0.5) * RES - HALF - b) ** 2) <= r * r
        return occ

    def _occ(self, through):
        """Obstacles for planning and imagination: the lidar map minus what the robot may push: round each pushable
        object, everywhere it has been this sub-goal, and the cells near it that filled in since the robot began
        pushing it (a door leaf that swung somewhere new)."""
        key = (round(self.t, 3), tuple(sorted(through)), getattr(self.fus.grid, "version", 0),
               len(getattr(self, "avoid", [])), getattr(getattr(self.mem, "ter", None), "version", 0))
        if getattr(self, "_occ_key", None) == key:
            return self._occ_val
        occ = self.fus.grid.occupied().copy()
        n = occ.shape[0]
        free_now = self.fus.grid.free()
        moved = {}
        for tid in through:
            sn = self.snaps.get(tid)
            if sn is not None:
                i0, j0, before = sn
                fw = free_now[i0:i0 + before.shape[0], j0:j0 + before.shape[1]]
                moved[tid] = int((before & fw).sum()) >= 4        # 20 cm of where it stood is free floor now
        self.moved = moved
        self._avoid_mask(occ, self.t)
        ter = getattr(self.mem, "ter", None)
        if ter is not None:                             # drops in the floor: the depth camera's, and each trench
            occ |= ter.drops()
            occ |= ter.other_level()                    # floor a step up or down from the robot's own level
            for gtr in self.mem.ground:
                tt = ter.trenches.get(gtr.ter_key)
                if tt is not None:
                    occ |= ter.strip(tt, ends=getattr(gtr, "ends", None))
        for (cx, cy, r) in self._zones(through, moved):
            i0, i1 = max(0, int((cx - r + HALF) / RES)), min(n, int((cx + r + HALF) / RES) + 1)
            j0, j1 = max(0, int((cy - r + HALF) / RES)), min(n, int((cy + r + HALF) / RES) + 1)
            ii, jj = np.ogrid[i0:i1, j0:j1]
            occ[i0:i1, j0:j1] &= ~((((ii + 0.5) * RES - HALF - cx) ** 2 + ((jj + 0.5) * RES - HALF - cy) ** 2) < r * r)
        for tid in through:
            sn = self.snaps.get(tid)
            if sn is not None:
                i0, j0, before = sn
                win = occ[i0:i0 + before.shape[0], j0:j0 + before.shape[1]]
                win &= before                               # cells that filled in since the push began: the object
        self._occ_key, self._occ_val = key, occ
        return occ

    def _snap(self, through):
        """Keep the map round each pushable object as it was before this push began (kept while the object stays
        pushable from one sub-goal to the next)."""
        occ = self.fus.grid.occupied()
        n = occ.shape[0]
        keep = {}
        for tid in through:
            if tid in self.snaps:
                keep[tid] = self.snaps[tid]
                continue
            tr = self.mem.get(tid)
            if tr is None:
                continue
            r = max(tr.size + [0.6]) + 0.8
            i0, i1 = max(0, int((tr.xy[0] - r + HALF) / RES)), min(n, int((tr.xy[0] + r + HALF) / RES) + 1)
            j0, j1 = max(0, int((tr.xy[1] - r + HALF) / RES)), min(n, int((tr.xy[1] + r + HALF) / RES) + 1)
            keep[tid] = (i0, j0, occ[i0:i1, j0:j1].copy())
        self.snaps = keep

    def _door_frame(self, tr, x, y):
        """A door's middle and its unit normal (pointing to the robot's side), from the wall it sits in: a line
        fitted to the lidar's occupied cells within 1.2 m of it (the camera's estimate of its middle is moved onto
        that line). None when the wall is not mapped as a line there, or the camera's long side disagrees with it
        by more than 30 deg (an open door, or not a door in a wall)."""
        occ = self.fus.grid.occupied()
        cx, cy, r = float(tr.xy[0]), float(tr.xy[1]), 1.2
        i0, j0 = max(0, int((cx - r + HALF) / RES)), max(0, int((cy - r + HALF) / RES))
        ii, jj = np.nonzero(occ[i0:int((cx + r + HALF) / RES) + 1, j0:int((cy + r + HALF) / RES) + 1])
        px, py = (ii + i0 + 0.5) * RES - HALF, (jj + j0 + 0.5) * RES - HALF
        near = (px - cx) ** 2 + (py - cy) ** 2 < r * r
        if near.sum() < 12:
            return None
        P = np.stack([px[near], py[near]], 1)
        m = P.mean(0)
        _, s, vt = np.linalg.svd(P - m, full_matrices=False)
        if s[0] < 3.0 * s[1]:
            return None
        d = vt[0]
        cam = np.asarray([math.cos(tr.yaw), math.sin(tr.yaw)])
        if abs(float(np.dot(d, cam))) < math.cos(math.radians(30)):
            return None
        c = m + d * float(np.dot(np.asarray([cx, cy]) - m, d))
        n = np.asarray([-d[1], d[0]])
        if float(np.dot(np.asarray([x, y]) - c, n)) < 0:
            n = -n
        return c, n

    def _plan_passage(self, g, x, y):
        self._occ(g["through"])                            # sets self.moved
        ref = self.mem.get(g["ref"])
        if ref is None:
            return
        for tid in g["through"]:
            tr = self.mem.get(tid)
            if tr is None or tr is ref or getattr(self, "moved", {}).get(tid):
                continue
            if not (tr.size and max(tr.size) > 1.8 * max(min(tr.size), 0.05)):
                continue                                   # not flat: no door to line up with
            fr = self._door_frame(tr, x, y)
            if fr is None:
                continue
            c, n = fr
            if float(np.dot(np.asarray([x, y]) - c, n)) < 0.15 or float(np.dot(np.asarray(ref.xy) - c, n)) > -0.15:
                continue                                   # not on opposite sides of it
            d = 0.35 + 0.5 * self.L
            g["passage"] = {"id": tid, "phase": "approach", "front": tuple(c + n * d), "behind": tuple(c - n * d),
                            "normal": tuple(n)}
            an = getattr(ref, "anchor", None) if ref.virtual else None
            if an is not None and an[0] == tid:            # a waypoint marked across this door: on the passage line
                ref.xy = np.asarray(c + (1.0 if an[1] == "front" else -1.0) * n * an[2], float)
            return

    def _zones(self, through, moved=None):
        """Circles the robot may push into: around each pushable object now, and everywhere it has been during this
        sub-goal (the map still holds where a swinging door was a moment ago). Once the object has moved (part of
        where it stood is free floor now) only a small circle round it: the moved object itself is the cells that
        filled in since the push began (taken out in _occ), and the frame round it (door jambs, wall ends) does not
        move, so it stays an obstacle and the plan keeps clear of it."""
        out = []
        sweep = getattr(self, "_sweep", {})
        for tid in through:
            tr = self.mem.get(tid)
            if tr is None:
                continue
            if moved and moved.get(tid):
                out.append((tr.xy[0], tr.xy[1], 0.2))
                continue
            r = 0.5 * max(tr.size + [0.6]) + 0.25
            out.append((tr.xy[0], tr.xy[1], r))
            for (a, b) in sweep.get(tid, []):
                out.append((a, b, r))
        return out

    def _target(self, g, x, y):
        cr = g.get("cross")
        if cr is not None and cr["phase"] == "stage":
            return cr["pre"], 0.15
        if cr is not None and cr["phase"] == "line":
            return cr["stage"], 0.06
        if g["kind"] in ("walk",):
            return g["target"], 0.03                 # it ends where it crosses the line through its end point
        if g["kind"] == "search":
            return g["target"], (0.25 if g.get("approach") else 0.6)
        tr = self.mem.get(g["ref"])
        if tr is None:
            self._fail(self.t, "lost", f"{g['ref']} is no longer remembered")
            return None, 0
        edge = 0.0 if tr.virtual else self._near_side(tr, x, y)
        if tr.virtual and g["stop"] is None:
            return (float(tr.xy[0]), float(tr.xy[1])), 0.12          # a waypoint: stand on it
        if g.get("within") is not None:
            need = (edge + 0.5 * self.L + 0.05) if not tr.virtual else 0.0
            r = max(min(g["within"] - 0.12, need + 0.10), need, 0.08)   # near: the far half is unseen
            if r > g["within"] - 0.02:
                g["note"] = (f"cannot end within {g['within']:.2f} m of {g['ref']}'s centre: its near side is {edge:.2f} m "
                             f"from its centre and your centre is {0.5 * self.L:.2f} m behind your nose; stopped as near "
                             f"as is safe")
            return (float(tr.xy[0]), float(tr.xy[1])), r
        stop = 0.35 if g["stop"] is None else g["stop"]
        return (float(tr.xy[0]), float(tr.xy[1])), max(0.15, stop + edge + (0.5 * self.L if not tr.virtual else 0.0))

    def _swing_of(self, ps):
        """Where the door of a passage can swing on its far side: (middle x, y, radius, far-side unit normal)."""
        tr = self.mem.get(ps["id"])
        sz = (list(getattr(tr, "size0", None) or []) + list(tr.size or [])) if tr is not None else [0.9]
        w = min(max(sz + [0.6]), 1.2)
        c = 0.5 * (np.asarray(ps["front"]) + np.asarray(ps["behind"]))
        n = np.asarray(ps["normal"])
        return (float(c[0]), float(c[1]), 1.12 * w + 0.05, float(-n[0]), float(-n[1]))

    def _near_side(self, tr, x, y):
        """How much nearer than the object's centre the surface the robot walks up to is, from the lidar cells around
        it: the nearest cell within the body's half width of the line from the robot to the centre (approached at an
        angle, a wide object's nearest cell is its near corner, or the wall beside a door: stopping by that left the
        robot 1.04 m from a door's middle); the nearest cell overall when none is on that line. A depth camera sees
        only the near faces, so the centre it gives often sits on the face itself; half the measured size would then
        stop the robot that much too far away. Without cells near it: half its size."""
        half = 0.5 * max(tr.size + [0.0])
        c = np.asarray(tr.xy, float)
        r = half + 0.1
        occ = self.fus.grid.occupied()
        n = occ.shape[0]
        i0, i1 = max(0, int((c[0] - r + HALF) / RES)), min(n, int((c[0] + r + HALF) / RES) + 1)
        j0, j1 = max(0, int((c[1] - r + HALF) / RES)), min(n, int((c[1] + r + HALF) / RES) + 1)
        if i1 <= i0 or j1 <= j0:
            return half
        ii, jj = np.nonzero(occ[i0:i1, j0:j1])
        px = (ii + i0 + 0.5) * RES - HALF
        py = (jj + j0 + 0.5) * RES - HALF
        inside = (px - c[0]) ** 2 + (py - c[1]) ** 2 <= r * r
        if inside.sum() < 2:
            return half
        px, py = px[inside], py[inside]
        dc = math.hypot(c[0] - x, c[1] - y)
        nearest = float(np.min(np.hypot(px - x, py - y)))
        if dc > 1e-6:
            ux, uy = (c[0] - x) / dc, (c[1] - y) / dc
            along = (px - x) * ux + (py - y) * uy
            on = (np.abs((py - y) * ux - (px - x) * uy) <= self.half_w) & (along > 0.0)
            if on.any():
                nearest = float(np.min(along[on]))
        return float(np.clip(dc - nearest, 0.0, half + 0.05))

    def _aim(self, x, y, h, path, look=0.5, k0=0, seg=False):
        """Pure pursuit: the heading error toward the point where the plan, followed on from the robot's nearest
        point on it (looked for within the next 1 m of plan from segment k0), first leaves a circle of 0.5 m round the
        robot; the plan's end when all of it is nearer; the nearest point itself when the robot is 0.5 m or more off
        the plan. With seg: also the nearest segment, which the imagination's rollout carries on. Aiming at the first
        corner of the plan 0.5 m away skipped short detours: beside a crate, a plan going 0.4 m round its corner and
        then on was aimed straight through the crate (lad6_two_boxes_6103)."""
        p = np.asarray([x, y], float)
        P = np.asarray(path, float).reshape(-1, 2)
        n = len(P)
        tgt, best_k = P[-1], min(k0, max(n - 2, 0))
        if n >= 2:
            best_d, best_q, run = 1e9, P[best_k], 0.0
            for k in range(best_k, n - 1):
                a, d = P[k], P[k + 1] - P[k]
                L2 = float(d @ d)
                tq = 0.0 if L2 < 1e-12 else float(np.clip((p - a) @ d / L2, 0.0, 1.0))
                q = a + tq * d
                dq = float(np.linalg.norm(p - q))
                if dq < best_d - 1e-9:
                    best_d, best_k, best_q = dq, k, q
                run += math.sqrt(L2)
                if run > 1.0:
                    break
            if best_d >= look:
                tgt = best_q
            else:
                a = best_q
                for k in range(best_k, n - 1):
                    b = P[k + 1]
                    if float(np.linalg.norm(b - p)) >= look:
                        d, f = b - a, a - p
                        A, B, C2 = float(d @ d), 2.0 * float(f @ d), float(f @ f) - look * look
                        tq = (-B + math.sqrt(max(B * B - 4.0 * A * C2, 0.0))) / (2.0 * A) if A > 1e-12 else 1.0
                        tgt = a + float(np.clip(tq, 0.0, 1.0)) * d
                        break
                    a = b
        err = wrap(math.atan2(tgt[1] - y, tgt[0] - x) - h)
        return (err, best_k) if seg else err

    def _law(self, err, near, left):
        """The pursuit law: a large heading error, or a sharp one next to something (near: room round the body), turns
        on the spot (that is the turn imagination checks; a creeping turn swings the front corners forward into what
        stands beside the body); otherwise a turn rate toward the aim and a speed that falls with the heading error,
        the distance left and the room round the body. Returns v, turn rate, on the spot."""
        if abs(err) > math.radians(50) or (abs(err) > math.radians(20) and near < self.r_turn + 0.12):
            return 0.0, math.copysign(YAW_MAX, err), True
        v = V_WALK * max(0.0, math.cos(err)) * min(1.0, max(0.25, left / 0.8))
        v = min(v, 0.15 + (V_WALK - 0.15) * float(np.clip((near - self.half_w - 0.08) / 0.27, 0.0, 1.0)))
        return v, float(np.clip(1.6 * err, -YAW_MAX, YAW_MAX)), False

    def _at_path_end(self, x, y):
        """At the end of a path that ends short of its target (the nearest safe stance): within 6 cm of it, or past
        it along the path's last stretch and within 15 cm of it across."""
        p = self.path
        ex, ey = p[-1]
        if math.hypot(ex - x, ey - y) < 0.06:
            return True
        if len(p) >= 2:
            ux, uy = ex - p[-2][0], ey - p[-2][1]
            n = math.hypot(ux, uy)
            if n > 1e-6:
                ux, uy = ux / n, uy / n
                return (ex - x) * ux + (ey - y) * uy <= 0.0 and abs(-(ex - x) * uy + (ey - y) * ux) < 0.15
        return False

    def _pursue(self, x, y, h, dist, stop_r, target=None):
        """Pure pursuit along the path (_aim, _law)."""
        err = self._aim(x, y, h, self.path)
        g = self.cur or {}
        if target is not None and g.get("kind") == "walk" and g.get("aim_h") is not None and dist - stop_r < 0.3:
            # the last few cm of a walk: hold its direction, do not chase a bearing that swings as the point nears
            # (it ends when it crosses the line through its end point, see tick)
            err = wrap(g["aim_h"] - h)
        self._pursue_err = err
        near = self.cm.dist[self.cm.ij((x, y))] if hasattr(self, "cm") else 1.0
        left = dist - stop_r
        if g.get("kind") == "goto" and g.get("passage") is None and g.get("end_gap", 0.0) > stop_r and self.path:
            # the path ends short of the point asked for (the nearest safe stance): slow down for its end, not for a
            # point it cannot reach
            left = min(left, math.hypot(self.path[-1][0] - x, self.path[-1][1] - y))
        return self._law(err, near, left)

    def _straight(self, g, x, y, h, backward=False):
        tx, ty = g["target"]
        rem = math.hypot(tx - x, ty - y)
        if rem < 0.03 or math.hypot(x - g["p0"][0], y - g["p0"][1]) >= g["dist"] - 0.02:
            return 0.0, 0.0, True
        if backward:
            err = wrap(math.atan2(y - ty, x - tx) - h)
            return -0.2, float(np.clip(1.2 * err, -0.4, 0.4)), False
        err = wrap(math.atan2(ty - y, tx - x) - h)
        if abs(err) > math.radians(45):
            return 0.0, math.copysign(YAW_MAX, err), False
        return min(V_WALK, 0.15 + rem), float(np.clip(1.5 * err, -YAW_MAX, YAW_MAX)), False

    def _sweep_hit(self, x, y, h, dh, occ):
        """Imagination of a turn on the spot: does the body's rectangle (plus 3 cm), turning from heading h through
        dh radians (signed: the way it will turn), touch an occupied cell?"""
        r = self.r_turn + 0.06
        i0, i1 = max(0, int((x - r + HALF) / RES)), int((x + r + HALF) / RES) + 1
        j0, j1 = max(0, int((y - r + HALF) / RES)), int((y + r + HALF) / RES) + 1
        sub = occ[i0:i1, j0:j1]
        if not sub.any():
            return False
        ii, jj = np.nonzero(sub)
        dx = (ii + i0 + 0.5) * RES - HALF - x
        dy = (jj + j0 + 0.5) * RES - HALF - y
        hl, hw = 0.5 * self.L + 0.03, self.half_w + 0.03
        for a in np.linspace(h, h + dh, max(2, int(abs(dh) / math.radians(4)) + 2)):
            c, s = math.cos(a), math.sin(a)
            if np.any((np.abs(dx * c + dy * s) < hl) & (np.abs(-dx * s + dy * c) < hw)):
                return True
        return False

    def _turn_way(self, x, y, h, err, through=()):
        """Which way to turn on the spot toward a heading err radians away: the short way if the swept body is
        clear, else the long way round if that is clear (+1 left, -1 right); None if neither is clear here."""
        occ = self._occ(through)
        if not self._sweep_hit(x, y, h, err, occ):
            return math.copysign(1.0, err)
        long_ = err - math.copysign(2 * math.pi, err)
        if not self._sweep_hit(x, y, h, long_, occ):
            return math.copysign(1.0, long_)
        return None

    def _turn_clear(self, x, y, h, through=(), dh=None, either=True):
        """The turn (dh radians, signed; a full circle when None) imagined here: None if the swept body is clear;
        else the shortest straight move (forward first, then back) after which it is clear (either way round, when
        `either`), as a repair; 0.0 if no short move clears it."""
        occ = self._occ(through)
        dh = 2 * math.pi if dh is None else dh
        full = abs(dh) >= 2 * math.pi - 0.2

        def clear_at(px, py, ph=None):
            # the same turn from here: to the same final heading (a whole circle stays a whole circle)
            ph = h if ph is None else ph
            dd = dh if (full or ph == h) else wrap(h + dh - ph)
            if not self._sweep_hit(px, py, ph, dd, occ):
                return True
            return either and not full and not self._sweep_hit(px, py, ph, dd - math.copysign(2 * math.pi, dd), occ)
        if clear_at(x, y):
            return None
        for d in (0.1, 0.2, 0.35, 0.5, 0.7, -0.1, -0.2, -0.35, -0.5):
            px, py = x + d * math.cos(h), y + d * math.sin(h)
            if self._straight_free(x, y, h, d, through)[0] >= abs(d) - 1e-6 and clear_at(px, py):
                return d
        for d, k in self._arcs():
            px, py, ph = self._prim_end(x, y, h, d, k)
            if self._prim_free(x, y, h, d, k, occ) and clear_at(px, py, ph):
                return (d, k)
        for length in (0.3, 0.6, 1.0, 1.6):
            pts = self._trail_back(x, y, length)
            if not pts:
                break
            if clear_at(pts[-1][0], pts[-1][1], pts[-1][2]):
                return {"retrace": pts}
        return 0.0

    def _plan_map(self, through, g):
        """The planner's cost map, with the body's footprint for stances against obstacles (imagination's body,
        plus STANCE_M at the front and sides) and the swing of doors this sub-goal brushes past."""
        brush = g.get("brush", []) if g is not None else []
        swing = [sw[1] for sw in getattr(self, "swings", {}).items() if sw[0] in brush]
        return CostMap(self._occ(through), self.fus.grid.seen, self.half_w,
                       foot=(0.5 * self.L + 0.05 + STANCE_M, 0.5 * self.L + 0.03, self.half_w + 0.03 + STANCE_M),
                       swing=swing)

    def _repair_search(self, x, y, h, target, stop_r, through, soft=None):
        """Candidate fixes, in order: a short straight move (forward, then back) after which a new plan's imagined
        footprint is clear; or, when a remembered object near the path is moving, a short wait. None if none works."""
        cm = self._plan_map(through, self.cur)          # the same map the main loop plans on
        soft = through if soft is None else soft
        saved = self.path
        for d in (0.25, 0.45, 0.65, -0.25, -0.45):
            px, py = x + d * math.cos(h), y + d * math.sin(h)
            if self._straight_free(x, y, h, d, soft)[0] < abs(d) - 1e-6:
                continue
            path = cm.astar((px, py), target)
            if path is None:
                continue
            path = self._fit_end(path, px, py, h, soft)
            self.path = path
            dist = math.hypot(target[0] - px, target[1] - py)
            hit = self._imagine_path(px, py, h, soft, self._walk_left(px, py, dist, stop_r))
            turn_ok = True
            if len(path) > 1:
                err = wrap(math.atan2(path[1][1] - py, path[1][0] - px) - h)
                if abs(err) > math.radians(50):
                    turn_ok = self._turn_way(px, py, h, err, soft) is not None
            if hit is None and turn_ok:
                self.path = saved
                return d
        occ = self._occ(soft)
        for d, k in self._arcs():
            if not self._prim_free(x, y, h, d, k, occ):
                continue
            px, py, ph = self._prim_end(x, y, h, d, k)
            path = cm.astar((px, py), target)
            if path is None:
                continue
            path = self._fit_end(path, px, py, ph, soft)
            self.path = path
            dist = math.hypot(target[0] - px, target[1] - py)
            hit = self._imagine_path(px, py, ph, soft, self._walk_left(px, py, dist, stop_r))
            turn_ok = True
            if len(path) > 1:
                err = wrap(math.atan2(path[1][1] - py, path[1][0] - px) - ph)
                if abs(err) > math.radians(50):
                    turn_ok = self._turn_way(px, py, ph, err, soft) is not None
            if hit is None and turn_ok:
                self.path = saved
                return (d, k)
        for length in (0.4, 0.8, 1.2, 1.6):
            pts = self._trail_back(x, y, length)
            if not pts:
                break
            px, py, ph = pts[-1]
            path = cm.astar((px, py), target)
            if path is None:
                continue
            path = self._fit_end(path, px, py, ph, soft)
            self.path = path
            dist = math.hypot(target[0] - px, target[1] - py)
            hit = self._imagine_path(px, py, ph, soft, self._walk_left(px, py, dist, stop_r))
            turn_ok = True
            if len(path) > 1:
                err = wrap(math.atan2(path[1][1] - py, path[1][0] - px) - ph)
                if abs(err) > math.radians(50):
                    turn_ok = self._turn_way(px, py, ph, err, soft) is not None
            if hit is None and turn_ok:
                self.path = saved
                return {"retrace": pts}
        self.path = saved
        for tr in self.mem.tracks:
            if not tr.virtual and abs(tr.yaw_rate()) > 8 and math.hypot(tr.xy[0] - x, tr.xy[1] - y) < 2.0:
                return "wait"
        return None

    def _arcs(self):
        """Repair arcs, in the order tried: (signed length m, curvature 1/m), forward before back, short before long."""
        k = 1.0 / 0.6
        return [(d, kk) for d in (0.3, 0.5, -0.3, -0.5) for kk in (k, -k)]

    @staticmethod
    def _prim_end(x, y, h, d, k):
        """Where a unicycle ends after d m (signed: back if negative) at curvature k (1/m, + left)."""
        if abs(k) < 1e-9:
            return x + d * math.cos(h), y + d * math.sin(h), h
        h2 = h + k * d
        return x + (math.sin(h2) - math.sin(h)) / k, y - (math.cos(h2) - math.cos(h)) / k, h2

    def _prim_free(self, x, y, h, d, k, occ):
        """The body's rectangle (plus 2 cm) moved d m along curvature k in 5 cm steps touches no occupied cell on
        the way (the start pose itself is not judged)."""
        r = abs(d) + self.r_turn + 0.1
        i0, i1 = max(0, int((x - r + HALF) / RES)), int((x + r + HALF) / RES) + 1
        j0, j1 = max(0, int((y - r + HALF) / RES)), int((y + r + HALF) / RES) + 1
        ii, jj = np.nonzero(occ[i0:i1, j0:j1])
        if len(ii) == 0:
            return True
        cx, cy = (ii + i0 + 0.5) * RES - HALF, (jj + j0 + 0.5) * RES - HALF
        hl, hw = 0.5 * self.L + 0.02, self.half_w + 0.02
        n = max(1, int(round(abs(d) / 0.05)))
        for sd in np.linspace(abs(d) / n, abs(d), n) * math.copysign(1.0, d):
            px, py, ph = self._prim_end(x, y, h, float(sd), k)
            c, sn = math.cos(ph), math.sin(ph)
            dx, dy = cx - px, cy - py
            if np.any((np.abs(dx * c + dy * sn) < hl) & (np.abs(-dx * sn + dy * c) < hw)):
                return False
        return True

    def _arc_step(self, g, x, y, h):
        """One tick of a repair arc: slow (0.2 m/s), forward or back, at its curvature, until the heading has turned
        by the arc's angle (or twice the time it should take has passed)."""
        if abs(wrap(h - g["h0"])) >= abs(g["curv"] * g["dist"]) - math.radians(2) or \
                self.t - g["t0"] > 2.0 * g["dist"] / 0.2 + 1.0:
            return 0.0, 0.0, True
        v = -0.2 if g["backward"] else 0.2
        return v, float(np.clip(v * g["curv"], -YAW_MAX, YAW_MAX)), False

    def _straight_free(self, x, y, h, d, through=()):
        """(how far, up to |d| m, the robot can walk straight ahead (d > 0) or back (d < 0) before imagination's
        body enters an occupied cell it was not already on; that cell or None). The body is the path imagination's:
        the trunk's rectangle with room for the legs, sampled every 5 cm, exact edges included."""
        occ = self._occ(through)
        n_ = occ.shape[0]
        hf, hb, hw = 0.5 * self.L + 0.05, 0.5 * self.L + 0.03, self.half_w + 0.03
        c, s_ = math.cos(h), math.sin(h)
        fxs = np.unique(np.r_[np.arange(-hb, hf, 0.05), hf])
        fys = np.unique(np.r_[np.arange(-hw, hw, 0.05), hw])

        def cells(px, py):
            out = set()
            for fx in fxs:
                for fy in fys:
                    out.add((min(n_ - 1, max(0, int((px + fx * c - fy * s_ + HALF) / RES))),
                             min(n_ - 1, max(0, int((py + fx * s_ + fy * c + HALF) / RES)))))
            return out
        start = {ij for ij in cells(x, y) if occ[ij]}
        sg, D = math.copysign(1.0, d), abs(d)
        step = 0.0
        while step < D - 1e-9:
            step = min(D, step + 0.05)
            for ij in cells(x + sg * step * c, y + sg * step * s_):
                if occ[ij] and ij not in start:
                    return max(0.0, step - 0.05), ((ij[0] + 0.5) * RES - HALF, (ij[1] + 0.5) * RES - HALF)
        return D, None

    def _line_free(self, x0, y0, x1, y1, through=()):
        occ = self._occ(through)
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / RES) + 1)
        for t in np.linspace(0, 1, n):
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            # the body's half width either side of the line
            for s in (-1, 0, 1):
                ax = px + s * self.half_w * -math.sin(math.atan2(y1 - y0, x1 - x0))
                ay = py + s * self.half_w * math.cos(math.atan2(y1 - y0, x1 - x0))
                i, j = int((ax + HALF) / RES), int((ay + HALF) / RES)
                if occ[i, j]:
                    return False
        return True

    def _crumb(self, x, y, h):
        """The robot's own trail: a point every 0.1 m, the last 8 m. Not extended while it backs along it, nor
        while a skill runs (and cleared when one ends: there is no walking way back across a jump)."""
        if (self.micro and self.micro[0]["kind"] == "retrace") or self.skill_run is not None:
            return
        tr = self.__dict__.setdefault("trail", [])
        if not tr or math.hypot(x - tr[-1][0], y - tr[-1][1]) >= 0.1:
            tr.append((float(x), float(y), float(h)))
            del tr[:-80]

    @staticmethod
    def _trail_len(pts, start):
        run, last = 0.0, start
        for p in pts:
            run += math.hypot(p[0] - last[0], p[1] - last[1])
            last = p
        return run

    def _trail_back(self, x, y, length):
        """About `length` m of the way the robot came, back from (x, y): [(x, y, heading then), ...] nearest first,
        with loops cut out (where the trail comes back within 0.12 m of a point already kept, or of here); [] when
        the trail is shorter."""
        pts = []
        for c in reversed(getattr(self, "trail", [])):
            if math.hypot(c[0] - x, c[1] - y) < 0.12:
                pts = []
                continue
            cut = next((i for i, p in enumerate(pts[:-1]) if math.hypot(c[0] - p[0], c[1] - p[1]) < 0.12), None)
            if cut is not None:
                del pts[cut + 1:]
                continue
            last = pts[-1] if pts else (x, y)
            if math.hypot(c[0] - last[0], c[1] - last[1]) >= 0.1:
                pts.append(c)
                if self._trail_len(pts, (x, y)) >= length:
                    return pts
        return []

    def _retrace_step(self, g, x, y, h, t):
        """Back along the trail, tail first: a point is passed once it is within 0.1 m or no longer behind."""
        pts = g["pts"]
        cb, sb = math.cos(h + math.pi), math.sin(h + math.pi)
        while pts and (math.hypot(pts[0][0] - x, pts[0][1] - y) < 0.1 or
                       (pts[0][0] - x) * cb + (pts[0][1] - y) * sb < 0.0):
            pts.pop(0)
        if not pts or t - g["t0"] > 20.0:
            tr = getattr(self, "trail", [])
            for i in range(len(tr) - 1, -1, -1):
                if tr[i] == g["end"]:
                    del tr[i + 1:]
                    break
            return 0.0, 0.0, True
        err = wrap(math.atan2(pts[0][1] - y, pts[0][0] - x) - (h + math.pi))
        return -0.15, float(np.clip(1.5 * err, -0.5, 0.5)), False

    def _snapshot(self, t, kind):
        """The planner's layers now, for the log (the server saves the last 12 at the end of the run)."""
        ter = getattr(self.mem, "ter", None)
        occ = self._occ(())
        av = np.zeros_like(occ)
        self._avoid_mask(av, t)
        self.dumps.append({"t": round(float(t), 2), "kind": kind, "pose": [float(v) for v in self.fus.pose()],
                           "occ": occ.copy(), "lidar": self.fus.grid.occupied().copy(),
                           "drops": ter.drops().copy() if ter is not None else np.zeros_like(occ), "avoid": av,
                           "path": [[float(a), float(b)] for a, b in (self.path or [])],
                           "hit": [[float(a), float(b)] for a, b in (getattr(self, "_hit_cells", None) or [])]})
        del self.dumps[:-12]

    def _cell_words(self, cx, cy):
        """What the planner's map holds at (cx, cy), in words for the page."""
        lid = self.fus.grid.occupied()
        n = lid.shape[0]
        i, j = int((cx + HALF) / RES), int((cy + HALF) / RES)
        if not (0 <= i < n and 0 <= j < n):
            return "the edge of the map"
        ter = getattr(self.mem, "ter", None)
        if ter is not None:
            for gtr in self.mem.ground:
                tt = ter.trenches.get(gtr.ter_key)
                if tt is not None and ter.strip(tt, ends=getattr(gtr, "ends", None))[i, j]:
                    return f"trench #{gtr.id}"
            if ter.drops()[i, j]:
                return "a drop in the floor"
            if ter.other_level()[i, j]:
                d_ = float(ter.levels()[i, j] - ter.level)
                return f"floor {abs(d_):.2f} m {'above' if d_ > 0 else 'below'} yours (a step to another level)"
        if lid[i, j]:
            near = [(math.hypot(tr.xy[0] - cx, tr.xy[1] - cy), tr) for tr in self.mem.tracks
                    if tr.confirmed and not tr.virtual and not tr.gone]
            d, tr = min(near, key=lambda z: z[0], default=(9.0, None))
            if tr is not None and d < 0.3 + 0.5 * max(list(tr.size) + [0.0]):
                return f"#{tr.id} {tr.label}"
            return "a wall or something else the lidar sees"
        av = np.zeros(lid.shape, bool)
        self._avoid_mask(av, self.t)
        if av[i, j]:
            return "a place where imagination hit something before"
        return "something on the map"

    def _repair_limit(self, t):
        """True, after raising a 'stuck' issue, when this sub-goal's repairs are getting nowhere: a REPAIR_MAX-th
        repair within REPAIR_WINDOW_S s, all within REPAIR_NEAR_M m of here."""
        g = self.cur
        if g is None:
            return False
        x, y, h = self.fus.pose()
        rp = [r for r in g.get("repairs", []) if t - r[0] <= REPAIR_WINDOW_S] + [(t, x, y)]
        g["repairs"] = rp
        if len(rp) < REPAIR_MAX or any(math.hypot(px - x, py - y) > REPAIR_NEAR_M for _, px, py in rp):
            return False
        hit = getattr(self, "_hit_cells", None)
        what = ""
        if hit:
            cx, cy = hit[0]
            what = (f"; imagination keeps putting your body into {self._cell_words(cx, cy)} at map "
                    f"({cx:.1f}, {cy:.1f}), {math.hypot(cx - x, cy - y):.1f} m from you")
        self._fail(t, "stuck", f"{len(rp)} repairs in {t - rp[0][0]:.0f} s within {REPAIR_NEAR_M:.0f} m of here "
                                f"without getting anywhere{what}; try another point, another way round, or back out")
        return True

    def _repair(self, t, d, dt):
        if self._repair_limit(t):
            return self._cmd(0.0, 0.0, dt, "stopped (repairs getting nowhere)")
        if isinstance(d, dict):
            pts = d["retrace"]
            x, y, h = self.fus.pose()
            txt = (f"back {self._trail_len(pts, (x, y)):.1f} m the way you came first (imagined: no short move "
                   f"clears the way here)")
            self.micro.append({"kind": "retrace", "pts": list(pts), "end": pts[-1], "t0": t, "text": txt})
            self._event(t, "repair", txt)
            v, yaw, fin = self._retrace_step(self.micro[-1], x, y, h, t)
            return self._cmd(v, yaw, dt, "repair: " + txt)
        if isinstance(d, tuple):
            d, k = d
            x, y, h = self.fus.pose()
            way = "left" if k * d > 0 else "right"           # the way the nose turns
            txt = (f"walk {d:.2f} curving {way} first" if d > 0 else f"back {-d:.2f} turning the nose {way} first") + \
                " (imagined: something is too close to turn or set off here)"
            self.micro.append({"kind": "arc", "dist": abs(d), "curv": k, "backward": d < 0, "h0": h, "t0": t,
                               "text": txt})
            self._event(t, "repair", txt)
            v, yaw, fin = self._arc_step(self.micro[-1], x, y, h)
            return self._cmd(v, yaw, dt, "repair: " + txt)
        if d == 0.0:
            self._fail(t, "imagined", "turning here would sweep your body into something, and no short move clears it")
            return self._cmd(0.0, 0.0, dt, "stopped (imagined collision)")
        x, y, h = self.fus.pose()
        txt = f"walk {d:.2f} first (imagined: something is too close to turn or set off here)" if d > 0 else \
            f"back {-d:.2f} first (imagined: something is too close to turn or set off here)"
        self.micro.append({"kind": "walk", "dist": abs(d), "p0": (x, y), "text": txt,
                           "target": (x + d * math.cos(h), y + d * math.sin(h)), "backward": d < 0})
        self._event(t, "repair", txt)
        g = self.micro[0]
        v, yaw, fin = self._straight(g, x, y, h, backward=d < 0)
        return self._cmd(v, yaw, dt, "repair: " + txt)

    def _fit_end(self, path, x, y, h, soft):
        """The plan's end pulled back along its last stretch, 2.5 cm at a time and at most 0.3 m, while imagination's
        body, walked from (x, y, h) along the plan, hits something within 0.35 m of the end: the robot stops where
        its body fits as it really arrives, not where a body facing the straight line to the target would."""
        if path is None or len(path) < 2:
            return path
        saved = self.path
        occ = self._occ(soft)
        (ax, ay), (bx, by) = path[-2], path[-1]
        seg = math.hypot(bx - ax, by - ay)
        try:
            for k in range(13):
                back = 0.025 * k
                if k and back > seg - 0.05:
                    break
                p = list(path[:-1]) + [(bx - (bx - ax) * back / max(seg, 1e-9), by - (by - ay) * back / max(seg, 1e-9))]
                self.path = p
                left = self._path_left(x, y)
                if left > 1.5:
                    return path                          # imagination does not reach the end from here yet
                hit = self._imagine_path(x, y, h, soft, left, occ=occ)
                if hit is None:
                    return p
                if hit < left - 0.35:
                    return path                          # something on the way, not at the end: a repair's job
            return path
        finally:
            self.path = saved

    def _imagine_path(self, x, y, h, through, limit=1.5, occ=None):
        """The body's footprint over the next 1.5 m as the robot will really walk it: the pursuit law (_aim, _law)
        rolled out on a unicycle in 0.2 s steps from its own heading, against the raw lidar map (not inflated); the
        distance to the first collision, or None. A turn on the spot is taken at once (the turn imagination checks
        its sweep when it comes). Laying the body along the plan's corners instead pivoted it at each one: beside a
        wall that swung its back into the wall where the robot only walks a gentle arc (lad5_three_stops_6107)."""
        occ = self._occ(through) if occ is None else occ
        path, lim = self.path, min(1.5, limit)
        cm = getattr(self, "cm", None)
        hf, hb, hw = 0.5 * self.L + 0.05, 0.5 * self.L + 0.03, self.half_w + 0.03
        travelled, dt, k = 0.0, 0.2, 0
        for _ in range(90):
            err, k = self._aim(x, y, h, path, k0=k, seg=True)
            near = cm.dist[cm.ij((x, y))] if cm is not None else 1.0
            v, yaw, on_spot = self._law(err, near, lim - travelled)
            if on_spot:
                h = h + err
                continue
            if v < 1e-3:
                return None
            hm = h + 0.5 * yaw * dt
            x, y, h = x + v * dt * math.cos(hm), y + v * dt * math.sin(hm), h + yaw * dt
            travelled += v * dt
            if travelled > lim:
                return None
            if travelled < 0.1:
                continue
            c, s_ = math.cos(h), math.sin(h)
            # the trunk's rectangle with room for the legs, which reach past it
            for fx in (-hb, 0.0, hf):
                for fy in (-hw, 0.0, hw):
                    ii, jj = int((x + fx * c - fy * s_ + HALF) / RES), int((y + fx * s_ + fy * c + HALF) / RES)
                    if occ[ii, jj]:
                        self._hit_cells = [((ii + 0.5) * RES - HALF, (jj + 0.5) * RES - HALF)]
                        return travelled
        return None

    def _finish(self, t, dt):
        done = self.cur
        aim = done.get("aim_h")
        if aim is None and done.get("passage"):
            n = done["passage"]["normal"]
            aim = math.atan2(-n[1], -n[0])             # through the door, the way it was pushed
        # it ends facing the way it was meant to: the next sub-goal and the next page count from there
        if aim is not None and not done.get("aligned") and done.get("kind") != "search":
            if abs(wrap(aim - self.fus.pose()[2])) > math.radians(8):
                done["align_to"], done["align_t"] = aim, t
                self.path, self.last_prog = None, (t, -1e9)
                return self._cmd(0.0, 0.0, dt, self.status)
        self.pushed = list(done.get("through", [])) + list(done.get("brush", []))
        self.next_ref = aim
        ps = done.get("passage")
        if ps is not None:                             # where this door can swing on the side it was pushed to
            tr = self.mem.get(ps["id"])
            sz = (list(getattr(tr, "size0", None) or []) + list(tr.size or [])) if tr is not None else [0.9]
            w = min(max(sz + [0.6]), 1.2)              # its width: the larger of first-seen and now, 0.6-1.2 m
            c = 0.5 * (np.asarray(ps["front"]) + np.asarray(ps["behind"]))
            n = np.asarray(ps["normal"])
            self.swings = {ps["id"]: (float(c[0]), float(c[1]), 1.12 * w + 0.05, float(-n[0]), float(-n[1]))}
        self._event(t, "goal_done", f"done: {done['text']}" + (f" ({done['note']})" if done.get("note") else ""))
        self._next(t)
        if self.cur is None:
            self._event(t, "all_done", "all your sub-goals are done")
        return self._cmd(0.0, 0.0, dt, self.status)

    def _fail(self, t, kind, text):
        try:
            self._snapshot(t, kind)
        except Exception:  # noqa: BLE001  (a log, never a reason to stop)
            pass
        if self.cur is not None and not text.startswith(f"{self.cur['text']}: "):     # once (shortonce)
            text = f"{self.cur['text']}: {text}"
        self._event(t, "issue", f"{kind}: {text}")
        self.cur, self.goals, self.micro = None, [], []
        self.status = "stopped"

    def _cmd(self, v, yaw, dt, status):
        step = (A_UP if abs(v) > abs(self.v_now) else A_DN) * dt
        self.v_now += float(np.clip(v - self.v_now, -step, step))
        ys = A_YAW * dt
        self.y_now += float(np.clip(yaw - self.y_now, -ys, ys))
        self.status = status
        self.zero_t = self.zero_t + dt if (v == 0.0 and yaw == 0.0) else 0.0
        self.stand_goal = 1.0 if (self.zero_t >= 0.3 and abs(self.v_now) < 0.02 and abs(self.y_now) < 0.05) else 0.0
        return self.v_now, self.y_now
