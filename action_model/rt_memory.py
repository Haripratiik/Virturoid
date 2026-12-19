"""The world memory. Objects stay remembered when out of view (object permanence), each with its position,
uncertainty, size, colour, the direction of its long side and when it was last seen; a detection must recur before
an object counts (false detections die), and an object the camera should see but does not is marked gone. Waypoints
the LLM places are kept the same way (virtual objects, tracked every frame). The memory also keeps which floor the
camera has looked at, so a search never looks at the same place twice, and writes the page the LLM reads."""
import math
import re

import numpy as np

from rt_fusion import HALF, RES

FLOOR_RELS = ("floor", "ground", "floor:up", "floor:low")   # what 'on the ... floor' may say (patch levelwords)
LEVEL_SAME = 0.025                 # floor heights closer than this are one level (as rt_terrain.LEVEL_TOL)

COLOUR_WORDS = {"orange", "red", "yellow", "green", "blue", "brown", "grey", "gray", "white", "black", "purple", "pink"}
CONFIRM_HITS = 2          # two detections of the same thing in the same place: a detector at a few frames a second or
TENTATIVE_S = 20.0        # one every few seconds alike; a single sighting stays 'possible' this long unless missed
# the detector's chance of reporting a 0.3 m crate in view and in line of sight, by range (tools/det_range.py, 45
# warehouse episodes); a floor cell is searched once its chance of still hiding the target is under MISS_OK
P_DET_R = (0.0, 1.0, 1.25, 3.5, 4.0, 5.0)
P_DET_P = (0.7, 0.7, 0.9, 0.9, 0.5, 0.3)
MISS_OK = 0.05
Z_SEE = 0.25                      # a camera ray covers floor it passes no higher than this (things searched for >= 0.3 m)
SYN = {"door": {"door", "doorway"}, "box": {"box", "crate", "carton", "package"},
       "shelf": {"shelf", "shelves", "rack", "shelving"}, "trench": {"trench", "gap", "ditch", "drop", "hole"},
       "step": {"step", "ledge", "platform", "stair", "stairs", "kerb", "curb"}}


def same_kind(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    for s in SYN.values():
        if a in s and b in s:
            return True
    return False


def bearing_words(deg):
    a = abs(deg)
    side = "left" if deg > 0 else "right"
    if a < 12:
        return "ahead"
    if a < 60:
        return f"ahead-{side}"
    if a < 120:
        return side
    if a < 168:
        return f"behind-{side}"
    return "behind"


def canon(label):
    """A label's kind: the first word of its synonym set (box for crate, carton, package)."""
    for k, s in SYN.items():
        if label in s:
            return k
    return label


class Track:
    _next = 1

    def __init__(self, label, ob, t, virtual=False, name=None):
        self.id = Track._next
        Track._next += 1
        self.label, self.virtual, self.name = label, virtual, name
        self.xy = np.asarray(ob["xy"], float)
        self.P = np.eye(2) * (0.15 ** 2)
        self.size = list(ob.get("size", [0.0, 0.0]))
        self.yaw = float(ob.get("yaw", 0.0))
        self.yaw0 = self.yaw
        self.xy0 = self.xy.copy()                          # where it stood when first seen (a door: shut)
        self.size0 = list(ob.get("size", [0.0, 0.0]))
        self.z = list(ob.get("z", [0.0, 0.0]))
        self.colours = {}
        if ob.get("colour"):
            self.colours[ob["colour"]] = 1
        self.first_t = self.last_t = t
        self.hits, self.misses = 1, 0
        self.confirmed = virtual
        self.gone = False
        self.score = float(ob.get("score", 1.0))
        self.votes = {} if virtual else {canon(label): 1}   # sightings by kind, for the name
        self.yaw_hist = [(t, self.yaw)]
        self.min_r = float(ob.get("range", 9.9))           # the closest range it was seen from

    @property
    def colour(self):
        return max(self.colours, key=self.colours.get) if self.colours else None

    def update(self, ob, t, r_meas):
        R = np.eye(2) * r_meas ** 2
        K = self.P @ np.linalg.inv(self.P + R)
        self.xy = self.xy + K @ (np.asarray(ob["xy"]) - self.xy)
        self.P = (np.eye(2) - K) @ self.P
        a = 0.3
        self.size = [(1 - a) * s + a * n for s, n in zip(self.size, ob["size"])]
        self.z = [min(self.z[0], ob["z"][0]), max(self.z[1], ob["z"][1])]
        self.min_r = min(getattr(self, "min_r", 9.9), float(ob.get("range", 9.9)))
        dy = ((ob["yaw"] - self.yaw + math.pi / 2) % math.pi) - math.pi / 2     # a long side has no front
        self.yaw += 0.5 * dy
        self.yaw_hist.append((t, self.yaw))
        self.yaw_hist = self.yaw_hist[-20:]
        if ob.get("colour"):
            self.colours[ob["colour"]] = self.colours.get(ob["colour"], 0) + 1
        if ob.get("label") and not self.virtual:
            v = self.__dict__.setdefault("votes", {canon(self.label): self.hits})
            k = canon(ob["label"])
            v[k] = v.get(k, 0) + 1
            if k != canon(self.label) and v[k] > 1.5 * v.get(canon(self.label), 0):
                self.label = ob["label"]
        self.hits += 1
        self.misses = 0
        self.last_t = t
        self.gone = False
        self.score = max(self.score, float(ob.get("score", 0.0)))
        if self.hits >= CONFIRM_HITS:
            self.confirmed = True

    def turned_deg(self):
        d = ((self.yaw - self.yaw0 + math.pi / 2) % math.pi) - math.pi / 2
        return math.degrees(d)

    def yaw_rate(self):
        """deg/s over the last sightings (a door swinging, say)."""
        h = [p for p in self.yaw_hist if p[0] > self.last_t - 1.5]
        if len(h) < 3 or h[-1][0] - h[0][0] < 0.3:
            return 0.0
        d = ((h[-1][1] - h[0][1] + math.pi / 2) % math.pi) - math.pi / 2
        return math.degrees(d) / (h[-1][0] - h[0][0])


class Memory:
    def __init__(self, grid):
        self.grid = grid                                   # the fusion's occupancy grid (what the lidar has seen)
        self.tracks = []
        self.looked = np.zeros_like(grid.seen)             # floor searched well enough (miss <= MISS_OK)
        self.miss = np.ones(grid.seen.shape, np.float32)   # chance a target there would still have been missed
        self.cap_ts = []                                   # capture times of the frames processed so far (recent)
        self.events = []                                   # (t, kind, text) for the checks and the page
        self.t = 0.0
        self.alias = {}                                    # merged track id -> the id it merged into
        self.last_found = None                             # the object the last search found ('it')
        self.ground = []                                   # drops in the floor the depth camera measured (trenches)
        self.ter = None                                    # the terrain map they come from (rt_terrain.Terrain)

    # ------------------------------------------------------------ objects
    def observe(self, t, obs, cam_pos, cam_R, depth, intr):
        """One processed camera frame: detections localized in the map (label, score, xy, size, z, yaw, colour)."""
        self.t = t
        matched = set()
        obs = self._nms_map(obs)
        for ob in obs:
            best, bd = None, 1e9
            for tr in self.tracks:
                if tr.virtual or tr.id in matched or not same_kind(tr.label, ob["label"]):
                    continue
                dist = float(np.linalg.norm(tr.xy - ob["xy"]))
                # a differently coloured thing of the same kind is a different thing (once the colour is settled, or
                # when it is not right on top of the track: colour flickers on one object, not across 0.35 m)
                if ob.get("colour") and tr.colour and ob["colour"] != tr.colour and \
                        (tr.colours[tr.colour] >= 2 or dist > 0.35):
                    continue
                gate = 0.25 + min(0.6, 0.5 * max(tr.size + [0.0])) + 2 * math.sqrt(np.trace(tr.P))
                if dist < gate and dist < bd:
                    best, bd = tr, dist
            if best is None:
                # another name for something remembered right there, of about its size and colour: the same thing
                ws = max(list(ob.get("size", [0.0])) + [0.0])
                for tr in self.tracks:
                    if tr.virtual or tr.id in matched or not tr.confirmed or same_kind(tr.label, ob["label"]):
                        continue
                    if ob.get("colour") and tr.colour and ob["colour"] != tr.colour:
                        continue
                    wt = max(tr.size + [0.0])
                    dist = float(np.linalg.norm(tr.xy - ob["xy"]))
                    if dist < 0.1 + 0.5 * wt and 0.5 * wt <= ws <= 2.0 * wt + 0.1 and dist < bd:
                        best, bd = tr, dist
            r_meas = 0.08 + 0.04 * ob.get("range", 2.0)
            if best is None:
                tr = Track(ob["label"], ob, t)
                self.tracks.append(tr)
                matched.add(tr.id)
            else:
                was = best.confirmed
                best.update(ob, t, r_meas)
                matched.add(best.id)
                if best.confirmed and not was:
                    self.events.append((t, "new_object", best.id))
        self._merge_tracks(t)
        # an object the camera should see now but did not: a miss; enough misses and it is gone (moved or false)
        f, cx, cy = intr
        H, W = depth.shape
        for tr in self.tracks:
            if tr.virtual or tr.id in matched or tr.gone:
                continue
            pc = (np.asarray([tr.xy[0], tr.xy[1], max(0.15, np.mean(tr.z))]) - cam_pos) @ cam_R
            if pc[2] > -0.3:                                # behind the camera or too close
                continue
            u = cx + f * pc[0] / -pc[2]
            v = cy - f * pc[1] / -pc[2]
            rng = -pc[2]
            if not (20 <= u < W - 20 and 20 <= v < H - 20) or rng > 6.0:
                continue
            if rng < 0.6 + 0.5 * max(tr.size + [0.0]) or not self._all_in_view(tr, cam_pos, cam_R, intr, W, H):
                continue                                    # only part of it in view: the detector may well miss it
            iv, iu = int(v), int(u)
            win = depth[max(0, iv - 2):iv + 3, max(0, iu - 2):iu + 3]
            win = win[win > 0]
            dpx = float(np.median(win)) if win.size else 0.0
            if 0 < dpx < rng - 0.5:                         # something nearer hides it: not a miss
                continue
            # seeing past where it stood (or no return) is a miss; depth at its range there means something still
            # stands there and the detector missed it (a small, far object flickers below its threshold): a third
            at_range = 0 < dpx < rng + 0.5 * max(tr.size + [0.0]) + 0.3
            if at_range and tr.confirmed and self.stands_alone(tr):
                continue                                    # depth and lidar both see it there: the detector missed it
            if at_range and (tr.hits >= 3 or rng > 1.6):
                tr.misses += 1.0 / 3.0                      # (far away a single sighting flickers too)
            else:
                tr.misses += 1
            if tr.misses >= (3 if tr.confirmed else 2):
                if tr.confirmed:
                    self.events.append((t, "gone", tr.id))
                tr.gone = True
        self.tracks = [tr for tr in self.tracks if tr.confirmed or tr.virtual or
                       (not tr.gone and t - tr.last_t < TENTATIVE_S)]

    @staticmethod
    def _all_in_view(tr, cam_pos, cam_R, intr, W, H, margin=10):
        """Every corner of the object's remembered box in front of the camera and inside the picture."""
        f, cx, cy = intr
        sx, sy = (list(tr.size) + [0.0, 0.0])[:2]
        c, s = math.cos(tr.yaw), math.sin(tr.yaw)
        z0, z1 = (list(tr.z) + [0.0, 0.0])[:2]
        for a in (-0.5 * sx, 0.5 * sx):
            for b in (-0.5 * sy, 0.5 * sy):
                for z in (max(z0, 0.0), max(z1, 0.05)):
                    p = np.asarray([tr.xy[0] + a * c - b * s, tr.xy[1] + a * s + b * c, z])
                    pc = (p - cam_pos) @ cam_R
                    if pc[2] > -0.1:
                        return False
                    u, v = cx + f * pc[0] / -pc[2], cy - f * pc[1] / -pc[2]
                    if not (margin <= u < W - margin and margin <= v < H - margin):
                        return False
        return True

    @staticmethod
    def _one_object(la, ca, xa, sa, lb, cb, xb, sb):
        """Same kind, no clash of colour, centres closer than half the larger one's size plus 0.1 m."""
        if not same_kind(la, lb) or (ca and cb and ca != cb):
            return False
        lim = 0.1 + 0.5 * max(max(list(sa) + [0.0]), max(list(sb) + [0.0]))
        return float(np.linalg.norm(np.asarray(xa, float) - np.asarray(xb, float))) < lim

    @staticmethod
    def _other_name(la, ca, xa, sa, lb, cb, xb, sb):
        """b is another name for a (the surer one): a different kind, no clash of colour, its centre within 0.1 m
        plus half a's size of a's, and its size between half and twice a's plus 0.1 m (the test the "another name"
        rule uses for remembered objects)."""
        if same_kind(la, lb) or (ca and cb and ca != cb):
            return False
        wa = max(list(sa) + [0.0])
        wb = max(list(sb) + [0.0])
        dist = float(np.linalg.norm(np.asarray(xa, float) - np.asarray(xb, float)))
        return dist < 0.1 + 0.5 * wa and 0.5 * wa <= wb <= 2.0 * wa + 0.1

    def _nms_map(self, obs):
        """Detections of one frame that sit on one object in the map: keep the surest. One object per place per
        frame whatever the label: a detection of another kind on a surer one, of about its size and colour, is the
        same object named twice (round 4: a green box read as 'box' and as 'door' in the same frames)."""
        keep = []
        for ob in sorted(obs, key=lambda o: -float(o.get("score", 0.0))):
            if not any(self._one_object(k["label"], k.get("colour"), k["xy"], k.get("size", [0.0]),
                                        ob["label"], ob.get("colour"), ob["xy"], ob.get("size", [0.0])) or
                       self._other_name(k["label"], k.get("colour"), k["xy"], k.get("size", [0.0]),
                                        ob["label"], ob.get("colour"), ob["xy"], ob.get("size", [0.0]))
                       for k in keep):
                keep.append(ob)
        return keep

    def _merge_tracks(self, t):
        """Two tracks that have come to sit on one object become one: the older keeps its id."""
        live = [tr for tr in self.tracks if not tr.virtual and not tr.gone]
        drop = set()
        for i, a in enumerate(live):
            if a.id in drop:
                continue
            for b in live[i + 1:]:
                if b.id in drop:
                    continue
                cross = False
                if self._one_object(a.label, a.colour, a.xy, a.size, b.label, b.colour, b.xy, b.size):
                    old, new = (a, b) if a.id < b.id else (b, a)
                else:                                  # one thing under two names: the surer keeps its own
                    old, new = (a, b) if (a.hits, -a.id) >= (b.hits, -b.id) else (b, a)
                    if not (old.confirmed and self._other_name(old.label, old.colour, old.xy, old.size, new.label,
                                                               new.colour, new.xy, new.size)):
                        continue
                    cross = True
                K = old.P @ np.linalg.inv(old.P + new.P)
                old.xy = old.xy + K @ (new.xy - old.xy)
                old.P = (np.eye(2) - K) @ old.P
                if not cross:
                    old.size = [max(u, v) for u, v in zip(old.size, new.size)]
                old.z = [min(old.z[0], new.z[0]), max(old.z[1], new.z[1])]
                for c_, n_ in new.colours.items():
                    old.colours[c_] = old.colours.get(c_, 0) + n_
                old.hits += new.hits
                old.last_t = max(old.last_t, new.last_t)
                old.score = max(old.score, new.score)
                was = old.confirmed
                old.confirmed = old.confirmed or new.confirmed or old.hits >= CONFIRM_HITS
                if old.confirmed and not was:
                    self.events.append((t, "new_object", old.id))
                self.alias[new.id] = old.id
                for k_, v_ in list(self.alias.items()):
                    if v_ == new.id:
                        self.alias[k_] = old.id
                drop.add(new.id)
                if new.confirmed:
                    self.events.append((t, "merged", new.id))
                if new is a:
                    break
        if drop:
            self.tracks = [tr for tr in self.tracks if tr.id not in drop]

    def _door_words(self, tr, pose):
        """Which side of the doorway the robot is on, against where it started (the map's origin), and whether the
        lidar sees the doorway open: both from the line where the door stood when first seen."""
        u = np.asarray([math.cos(tr.yaw0), math.sin(tr.yaw0)])
        n = np.asarray([-u[1], u[0]])
        half = 0.5 * max(tr.size0 + [0.4])
        p = np.asarray(pose[:2], float)
        s_now = float(np.dot(p - tr.xy0, n))
        s_start = float(np.dot(-tr.xy0, n))
        along = float(np.dot(p - tr.xy0, u))
        if abs(s_now) < 0.2 and abs(along) < half + 0.2:
            side = "you are in its doorway"
        elif s_now * s_start < 0:
            side = "you are on its far side from where you started (you have been through it)"
        else:
            side = "you are on the same side of it as where you started"
        # where the robot is in the door's own frame: through = from the start's side to the far side; left = to the
        # left of someone walking through it that way
        d = -n if s_start > 0 else n
        lv = np.asarray([-d[1], d[0]])
        beyond, left = float(np.dot(p - tr.xy0, d)), float(np.dot(p - tr.xy0, lv))
        side += (f" ({abs(beyond):.1f} m {'beyond' if beyond >= 0 else 'before'} its line and {abs(left):.1f} m to its "
                 f"{'left' if left >= 0 else 'right'}, as seen facing through it from the side where you started)")
        L = self.grid.L if hasattr(self.grid, "L") else None
        words = ""
        lf = getattr(tr, "leaf", None)
        if lf is not None:
            ago = max(self.t, getattr(self, "t_door", 0.0)) - lf["t"]
            ang = abs(lf["deg"])
            if ang < 6:
                state = "shut"
            elif lf.get("rate", 0.0) > 8:
                state = f"opening (about {ang:.0f} deg open now)"
            elif lf.get("rate", 0.0) < -8:
                state = f"closing (about {ang:.0f} deg open now)"
            else:
                state = f"open about {ang:.0f} deg"
            words = f"the lidar sees the door {state}" + ("" if ago < 0.6 else f" ({ago:.0f} s ago)")
            if getattr(tr, "swings_far", None) is not None:
                words += ("; it swings away from the side where you started (push it from that side)" if tr.swings_far
                          else "; it swings toward the side where you started")
            if getattr(tr, "closer", False):
                words += "; it swings shut by itself (seen closing with nothing pushing it)"
            L = None
        if L is not None:
            occ_n = free_n = 0
            for a in np.linspace(-0.8 * half, 0.8 * half, 9):
                q = tr.xy0 + u * a
                i, j = int((q[0] + HALF) / RES), int((q[1] + HALF) / RES)
                if 0 <= i < L.shape[0] and 0 <= j < L.shape[1]:
                    occ_n += L[i, j] > 0.7
                    free_n += L[i, j] < -0.7
            if occ_n + free_n >= 4:
                words = ("the lidar sees the doorway closed" if occ_n >= 0.6 * (occ_n + free_n) else
                         "the lidar sees the doorway open" if free_n >= 0.5 * (occ_n + free_n) else
                         "the lidar sees the doorway partly open")
        return "; " + side + (f"; {words}" if words else "")

    def watch_doors(self, t, pts, pose):
        """Each confirmed door's leaf from one lidar sweep (obstacle returns, map frame x, y, z)."""
        self.t_door = t
        if pts is None or not len(pts):
            return
        A = np.asarray(pts, float)
        th = np.radians(np.arange(-110.0, 110.1, 2.0))
        for tr in self.tracks:
            if tr.virtual or not tr.confirmed or not same_kind(tr.label, "door"):
                continue
            w = float(min(max(list(tr.size0) + [0.6]), 1.2))
            u = np.asarray([math.cos(tr.yaw0), math.sin(tr.yaw0)])
            c0 = np.asarray(tr.xy0, float)
            d2 = np.sum((A[:, :2] - c0) ** 2, axis=1)
            P = A[(d2 < (w + 0.15) ** 2) & (A[:, 2] > 0.15) & (A[:, 2] < 1.8), :2]
            if len(P) < 5:
                continue
            cnts = {}
            for hs in (-1, 1):
                hinge = c0 + hs * 0.5 * w * u
                a = math.atan2(-hs * u[1], -hs * u[0]) + th
                Q = P - hinge
                along = Q[:, 0:1] * np.cos(a) + Q[:, 1:2] * np.sin(a)
                perp = -Q[:, 0:1] * np.sin(a) + Q[:, 1:2] * np.cos(a)
                cnts[hs] = ((np.abs(perp) < 0.04) & (along > 0.05) & (along < w)).sum(axis=0)
            hv = tr.__dict__.setdefault("hinge_votes", {-1: 0, 1: 0})
            known = max(hv, key=hv.get) if abs(hv[1] - hv[-1]) >= 3 else None
            hs = known if known is not None else max((-1, 1), key=lambda s: int(cnts[s].max()))
            k = int(np.argmax(cnts[hs]))
            n, deg = int(cnts[hs][k]), float(math.degrees(th[k]))
            if n < 5:
                continue
            if abs(deg) > 10 and n >= 6 and int(cnts[-hs].max()) < n:
                hv[hs] += 1
            tr.leaf = {"t": t, "deg": deg, "n": n, "hinge": hs}
            h_ = [p for p in tr.__dict__.setdefault("leaf_hist", []) if p[0] > t - 1.2] + [(t, abs(deg))]
            tr.leaf_hist = h_
            rate = 0.0
            if len(h_) >= 3 and h_[-1][0] - h_[0][0] >= 0.4:
                rate = float(np.polyfit([p[0] for p in h_], [p[1] for p in h_], 1)[0])
            tr.leaf["rate"] = rate
            hinge = c0 + hs * 0.5 * w * u
            a = math.atan2(-hs * u[1], -hs * u[0]) + math.radians(deg)
            tip = hinge + w * np.asarray([math.cos(a), math.sin(a)])
            if abs(deg) > 20:
                nrm = np.asarray([-u[1], u[0]])
                tr.swings_far = float(np.dot(tip - c0, nrm)) * float(np.dot(-c0, nrm)) < 0
            seg = tip - hinge
            p = np.asarray(pose[:2], float) - hinge
            q = float(np.clip(np.dot(p, seg) / max(float(np.dot(seg, seg)), 1e-9), 0.0, 1.0))
            if rate < -10.0 and abs(deg) > 8 and float(np.linalg.norm(p - q * seg)) > 0.6:
                tr.closer = True

    def door_belief(self):
        """Each confirmed door's believed leaf angle (degrees from shut), None when not seen in the last second."""
        t = max(self.t, getattr(self, "t_door", 0.0))
        out = {}
        for tr in self.tracks:
            if tr.virtual or not tr.confirmed or not same_kind(tr.label, "door"):
                continue
            lf = getattr(tr, "leaf", None)
            out[f"#{tr.id}"] = round(lf["deg"], 1) if lf is not None and t - lf["t"] < 1.0 else None
        return out

    def tentative(self):
        """Objects seen once and not yet confirmed or missed: worth a second look."""
        return [tr for tr in self.tracks if not tr.virtual and not tr.confirmed and not tr.gone]

    def predict(self, dt):
        for tr in self.tracks:
            if not tr.virtual:
                tr.P = tr.P + np.eye(2) * (0.0005 * dt)     # objects stay put; this is the map's slow drift

    def waypoint(self, name, xy, t):
        name = name.lower()
        self.tracks = [tr for tr in self.tracks if not (tr.virtual and tr.name == name)]
        tr = Track("waypoint", {"xy": xy}, t, virtual=True, name=name)
        self.tracks.append(tr)
        return tr

    def get(self, ref):
        """An object by id ('3', '#3') or a waypoint by name."""
        ref = str(ref).strip().lstrip("#").lower()
        if ref == "it":
            return self.get(str(self.last_found)) if self.last_found is not None else None
        if ref.isdigit() and int(ref) in self.alias:
            ref = str(self.alias[int(ref)])
        for tr in self.tracks + self.ground:
            if (ref.isdigit() and tr.id == int(ref)) or (tr.virtual and tr.name == ref):
                return tr
        return None

    # ------------------------------------------------------------ drops in the floor
    def sync_terrain(self, t, ter, occ):
        """Trenches measured in 3+ views become (or update) ground tracks: centre, [length seen, width], the
        direction it runs (yaw), [-deepest seen, 0], and what each end looks like."""
        self.ter = ter
        for key, tt in ter.trenches.items():
            if len(tt.get("w", [])) < 3:
                continue
            e_lo, e_hi, _ = ter.geometry(tt)
            u, n = tt["u"], tt["n"]
            xy = tt["c"] + n * 0.5 * (e_lo + e_hi) + u * 0.5 * (tt["a_lo"] + tt["a_hi"])
            ob = {"xy": xy, "size": [float(tt["a_hi"] - tt["a_lo"]), float(e_hi - e_lo)],
                  "yaw": math.atan2(u[1], u[0]), "z": [-float(tt["depth"]), 0.0]}
            g = next((g for g in self.ground if g.ter_key == key), None)
            if g is None:
                g = Track("trench", ob, t)
                g.ter_key, g.confirmed, g.votes = key, True, {}
                self.ground.append(g)
                self.events.append((t, "new_ground", g.id))
            else:
                g.xy, g.size, g.yaw, g.z = np.asarray(xy, float), list(ob["size"]), ob["yaw"], list(ob["z"])
                g.last_t = t
            g.views = len(tt["w"])
            ends = ter.ends(tt, occ)
            g.ends = {-1: ends[-1], 1: ends[1]}
        for key, st in getattr(ter, "steps", {}).items():   # steps whose lip was measured in 3+ frames
            if len(st.get("e", [])) < 3:
                continue
            e_off, _ = ter.step_geometry(st)
            u, n = np.asarray(st["u"], float), np.asarray(st["n"], float)
            xy = np.asarray(st["c"], float) + n * e_off + u * 0.5 * (st["a_lo"] + st["a_hi"])
            ob = {"xy": xy, "size": [float(st["a_hi"] - st["a_lo"]), 0.0], "yaw": math.atan2(u[1], u[0]),
                  "z": [float(st["lo"]), float(st["hi"])]}
            g = next((g for g in self.ground if g.ter_key == ("step", key)), None)
            if g is None:
                g = Track("step", ob, t)
                g.ter_key, g.confirmed, g.votes = ("step", key), True, {}
                self.ground.append(g)
                self.events.append((t, "new_ground", g.id))
            else:
                g.xy, g.size, g.yaw, g.z = np.asarray(xy, float), list(ob["size"]), ob["yaw"], list(ob["z"])
                g.last_t = t
            g.n = (float(n[0]), float(n[1]))
            g.views = len(st["e"])

    def step_words(self, g, pose):
        """A step for the page: its rise and which way it goes from the robot's side, where its lip is."""
        x, y, h = pose
        u = np.asarray([math.cos(g.yaw), math.sin(g.yaw)])
        n = np.asarray(getattr(g, "n", (-u[1], u[0])), float)
        rel = np.asarray([x, y]) - g.xy
        s, a = float(rel @ n), float(rel @ u)
        rise = float(g.z[1] - g.z[0])
        pt = g.xy + u * float(np.clip(a, -0.5 * g.size[0], 0.5 * g.size[0]))
        d, b = self.rel(pose, pt)
        side = math.degrees(((g.yaw - h + math.pi / 2) % math.pi) - math.pi / 2)
        way = "up" if s < 0 else "down"
        return (f"#{g.id} step: {rise:.2f} m {way} from your floor to the floor beyond it (its lip measured in "
                f"{getattr(g, 'views', 0)} views); your centre is {abs(s):.2f} m from its lip (the nearest point "
                f"{d:.1f} m at bearing {b:+.0f} deg); the lip runs along bearing {side:+.0f}/"
                f"{side + (180 if side < 0 else -180):+.0f} deg, {g.size[0]:.1f} m of it seen (map centre "
                f"{g.xy[0]:+.1f}, {g.xy[1]:+.1f}); walking cannot go {way} it: crossing it takes a skill")

    def ground_words(self, g, pose):
        if g.label == "step":
            return self.step_words(g, pose)
        x, y, h = pose
        u = np.asarray([math.cos(g.yaw), math.sin(g.yaw)])
        n = np.asarray([-u[1], u[0]])
        rel = np.asarray([x, y]) - g.xy
        s, a = float(rel @ n), float(rel @ u)
        near = abs(s) - 0.5 * g.size[1]
        pt = g.xy + u * float(np.clip(a, -0.5 * g.size[0], 0.5 * g.size[0])) + n * math.copysign(0.5 * g.size[1], s)
        d, b = self.rel(pose, pt)
        side = math.degrees(((g.yaw - h + math.pi / 2) % math.pi) - math.pi / 2)
        endw = {"floor": "the floor goes on past it there (a way round)", "wall": "it runs into a wall there",
                "unseen": "not seen yet"}
        ends = []
        for k in (-1, 1):
            e = g.xy + u * k * 0.5 * g.size[0]
            de, be = self.rel(pose, e)
            ends.append(f"its end at bearing {be:+.0f} deg ({de:.1f} m, map {e[0]:+.1f}, {e[1]:+.1f}): "
                        f"{endw[getattr(g, 'ends', {}).get(k, 'unseen')]}")
        return (f"#{g.id} trench: {g.size[1]:.2f} m wide edge to edge (measured in {getattr(g, 'views', 0)} views); "
                f"its bottom not seen (at least {max(0.05, -g.z[0]):.2f} m deep); your centre is {near:.2f} m from its "
                f"near edge (the nearest point {d:.1f} m at bearing {b:+.0f} deg); it runs along bearing "
                f"{side:+.0f}/{side + (180 if side < 0 else -180):+.0f} deg, {g.size[0]:.1f} m of it seen (map centre "
                f"{g.xy[0]:+.1f}, {g.xy[1]:+.1f}); " + "; ".join(ends))

    def holder(self, tr):
        """What an object stands in or on, from the remembered 3D boxes: the nearest larger object (not a door; its
        long side at least 0.8 m and 1.5 times the object's) whose footprint, widened by 0.15 m, holds its centre
        (goods on a shelf's boards). A footprint not clearly longer than wide has no long side to trust: a disk as
        wide as its short side stands for it. None: nothing remembered holds it."""
        if tr.virtual or same_kind(tr.label, "shelf") or same_kind(tr.label, "door"):
            return None
        w = max(tr.size) if tr.size else 0.0
        if w > 0.6:
            return None
        best, bd = None, 1e9
        for sh in self.tracks:
            if sh is tr or sh.virtual or sh.gone or not sh.confirmed or not sh.size or same_kind(sh.label, "door"):
                continue
            if max(sh.size) < max(0.8, 1.5 * w):
                continue
            maj, mnr = sh.size[0], sh.size[1]
            d = tr.xy - sh.xy
            if maj < 2.0 * max(mnr, 0.05):
                dist = math.hypot(d[0], d[1])
                inside = dist <= mnr / 2 + 0.15
            else:
                c, s = math.cos(sh.yaw), math.sin(sh.yaw)
                u, v = c * d[0] + s * d[1], -s * d[0] + c * d[1]      # along its long side, across it
                dist = math.hypot(u, v)
                inside = abs(u) <= maj / 2 + 0.15 and abs(v) <= mnr / 2 + 0.15
            if inside and dist < bd:
                best, bd = sh, dist
        return best

    def _ring(self, tr):
        """The lidar map round an object's footprint (its box seen from above): occupied cells 0.12-0.45 m out from
        its sides (things right round it), the share of those cells seen free, and occupied cells within 0.05 m of
        the footprint (its own body as the lidar sees it)."""
        g = self.grid
        a = max(tr.size[0] if tr.size else 0.3, 0.1) / 2
        b = max(tr.size[1] if tr.size and len(tr.size) > 1 else 0.3, 0.1) / 2
        R = int((math.hypot(a, b) + 0.45) / RES) + 1
        i0, j0 = (int(v) for v in g.ij(tr.xy))
        if i0 - R < 0 or j0 - R < 0 or i0 + R >= g.n or j0 + R >= g.n:
            return 0, 0.0, 0
        win = g.L[i0 - R:i0 + R + 1, j0 - R:j0 + R + 1]
        di, dj = np.mgrid[-R:R + 1, -R:R + 1]
        off = (np.asarray(tr.xy, float) + HALF) / RES - np.asarray([i0, j0]) - 0.5   # its centre inside its cell
        px, py = (di - off[0]) * RES, (dj - off[1]) * RES
        c, s = math.cos(tr.yaw), math.sin(tr.yaw)
        u, v = c * px + s * py, -s * px + c * py                               # along its long side, across it
        d = np.hypot(np.maximum(np.abs(u) - a, 0.0), np.maximum(np.abs(v) - b, 0.0))
        vals = win[(d >= 0.12) & (d <= 0.45)]
        free = float((vals < -0.7).mean()) if vals.size else 0.0
        return int((vals > 0.7).sum()), free, int((win[d <= 0.05] > 0.7).sum())

    def support(self, tr):
        """What an object stands on: ('on', holder) in or on a larger remembered object; ('raised', None) its bottom
        more than 0.3 m up; ('among', None) no holder known but the lidar sees things right round it (shelving, a
        wall or other objects); ('floor', None) clear floor all round it; ('unclear', None) too little of the floor
        round it seen yet. Shelves and doors stand on the floor."""
        if tr.virtual or same_kind(tr.label, "shelf") or same_kind(tr.label, "door"):
            return "floor", None
        n_occ, f_free, _ = self._ring(tr)
        # things right round it: more occupied cells than its own far side could make (its footprint is only as deep
        # as the face the camera saw, so the back face the lidar maps falls just outside: up to two cells deep along
        # its longest side)
        own = 2.0 * max(0.3, max(tr.size) if tr.size else 0.3) / RES
        # the lidar sees clear floor right round it: no shelf stands there, whatever a shelf's footprint (from a few
        # camera views) seems to cover
        clear = n_occ < 8 + own and f_free >= 0.9
        hd = self.holder(tr)
        if hd is not None and not clear:
            return "on", hd
        if self.raised(tr):
            return "raised", None
        if n_occ >= 8 + own:
            return "among", None
        # clear all round needs a look from within 3 m: further out the lidar's beams fall wider apart than its cells
        return ("floor" if f_free >= 0.5 and getattr(tr, "min_r", 0.0) <= 3.0 else "unclear"), None

    def stands_alone(self, tr):
        """The lidar sees something solid where the object is and clear floor round it: a real object standing free
        (a phantom on a shelf or a wall has no such clearing)."""
        n_occ, f_free, n_core = self._ring(tr)
        return n_core >= 2 and n_occ < 8 and f_free >= 0.5

    @staticmethod
    def raised(tr):
        """Its bottom is well above the floor: it stands on something, known or not."""
        return bool(tr.z) and tr.z[0] > 0.3

    def on_floor(self, tr):
        return self.support(tr)[0] == "floor"

    def floor_level(self, tr):
        """The floor's height round an object (the start's floor is 0): the median of the terrain map's levels
        0.1-0.45 m out from its footprint, or None when fewer than 5 such cells have one (patch levelwords)."""
        ter = getattr(self, "ter", None)
        if ter is None or tr.virtual or getattr(ter, "lv_a", None) is None:
            return None
        a = max(tr.size[0] if tr.size else 0.3, 0.1) / 2
        b = max(tr.size[1] if tr.size and len(tr.size) > 1 else 0.3, 0.1) / 2
        R = int((math.hypot(a, b) + 0.45) / RES) + 1
        i0, j0 = int((float(tr.xy[0]) + HALF) / RES), int((float(tr.xy[1]) + HALF) / RES)
        n = ter.lv_a.shape[0]
        if i0 - R < 0 or j0 - R < 0 or i0 + R >= n or j0 + R >= n:
            return None
        lv = ter.lv_a[i0 - R:i0 + R + 1, j0 - R:j0 + R + 1]
        cnt = ter.lv_an[i0 - R:i0 + R + 1, j0 - R:j0 + R + 1]
        di, dj = np.mgrid[-R:R + 1, -R:R + 1]
        px = (i0 + di + 0.5) * RES - HALF - float(tr.xy[0])
        py = (j0 + dj + 0.5) * RES - HALF - float(tr.xy[1])
        c, s = math.cos(tr.yaw), math.sin(tr.yaw)
        out = np.maximum(np.abs(c * px + s * py) - a, np.abs(-s * px + c * py) - b)   # how far out of its footprint
        ring = (out >= 0.1) & (out <= 0.45) & (cnt >= 2) & np.isfinite(lv)
        if int(ring.sum()) < 5:
            return None
        return float(np.median(lv[ring]))

    def level_words(self, tr):
        """' (a raised floor, 0.07 m above the floor where you started)', or '' on the start's floor or unknown."""
        lv = self.floor_level(tr)
        if lv is None or abs(lv) < LEVEL_SAME:
            return ""
        return (f" ({'a raised' if lv > 0 else 'a lower'} floor, {abs(lv):.2f} m {'above' if lv > 0 else 'below'} "
                f"the floor where you started)")

    @staticmethod
    def relation(words):
        """A description and what it says the object stands on: ('blue box', 'floor'), ('box', '#3'),
        ('orange box', None). A floor named by its level (patch levelwords): 'on the raised floor' (also upper,
        higher, high, top) is 'floor:up', a floor above the one the robot started on; 'on the lower floor' (also
        low, bottom, start, starting) is 'floor:low', the start's floor or below. 'up on' and 'down on' read as
        'on'; a level word before anything else ('on the top shelf') is dropped."""
        text = " ".join((words or "").lower().replace(",", " ").replace("gray", "grey").split())
        m = re.match(r"^(.*?)\s+(?:standing\s+|lying\s+|sitting\s+|up\s+|down\s+)?(?:on|in)\s+(?:top\s+of\s+)?"
                     r"(?:the\s+|a\s+|an\s+)?(?:(raised|upper|higher|high|top|lower|low|bottom|start|starting)\s+)?"
                     r"(floor|ground|#\d+|[a-z]+)$", text)
        if not m:
            return text, None
        lvl, rel = m.group(2), m.group(3)
        if lvl and rel in ("floor", "ground"):
            rel = "floor:up" if lvl in ("raised", "upper", "higher", "high", "top") else "floor:low"
        return m.group(1), rel

    def check_words(self, words):
        """Why a description cannot be searched for, or None: its words must name a colour or a kind the camera
        knows, and a relation at its end the floor, a kind or #N."""
        kinds = list(getattr(self, "vocab", None) or [])
        if not kinds:
            return None
        text, rel = self.relation(words)
        ws = [w for w in text.split() if w not in ("the", "a", "an")]
        known = ", ".join(kinds)
        if not any(any(same_kind(w, k) for k in kinds) for w in ws):
            return f"name a kind of thing the camera knows ({known}), with a colour if you like"
        bad = [w for w in ws if w not in COLOUR_WORDS and not any(same_kind(w, k) for k in kinds)]
        if bad:
            return (f"'{' '.join(bad)}' is not a colour or a kind the camera knows ({known}); a description may end "
                    f"with 'on the floor', 'on the raised floor', 'on the lower floor', 'on a shelf' or 'on #N'")
        if rel is not None and rel not in FLOOR_RELS and not rel.startswith("#") and \
                not any(same_kind(rel, k) for k in kinds):
            return (f"'{rel}': a description may end with 'on the floor', 'on the raised floor', 'on the lower floor', "
                    f"'on a shelf' or 'on #N' only")
        return None

    def unclear(self, tr, words):
        """The description says the object stands on the floor (or on a floor level), and that cannot be told yet."""
        rel = self.relation(words)[1]
        if rel not in FLOOR_RELS:
            return False
        st = self.support(tr)[0]
        return st == "unclear" or (rel in ("floor:up", "floor:low") and st == "floor" and self.floor_level(tr) is None)

    def find(self, words, tentative=False):
        """Confirmed objects matching a description ('orange box', 'blue box on the floor', 'box on a shelf', 'box
        on #3'): every word before the relation must fit the label or colour, and the relation what it stands on. With
        tentative=True, the objects seen once that would match."""
        text, rel = self.relation(words)
        ws = [w for w in text.split() if w not in ("the", "a", "an")]
        if any(same_kind(w, "trench") for w in ws):
            return [] if tentative else [g for g in self.ground if g.label == "trench"]
        if any(same_kind(w, "step") for w in ws):
            return [] if tentative else [g for g in self.ground if g.label == "step"]
        out = []
        for tr in self.tracks:
            if tr.virtual or tr.gone:
                continue
            ok = True
            for w in ws:
                if w in (tr.colour or "") or same_kind(w, tr.label) or w == tr.label:
                    continue
                ok = False
            if not ok:
                continue
            if rel is None:
                ok = tr.confirmed != tentative
            elif rel in FLOOR_RELS:
                st = self.support(tr)[0]
                lv_ok, lv_unk = True, False                # a floor named by its level: the floor round it (levelwords)
                if rel in ("floor:up", "floor:low"):
                    lv = self.floor_level(tr)
                    lv_unk = lv is None
                    lv_ok = (not lv_unk) and ((lv >= LEVEL_SAME) if rel == "floor:up" else (lv < LEVEL_SAME))
                # found: confirmed and clear all round; worth a second look: anything seen only once (one sighting's
                # place and size are too rough to tell what it stands on), or confirmed but too little seen round it
                ok = (tr.confirmed and st == "floor" and lv_ok) if not tentative else \
                    ((not tr.confirmed) or (tr.confirmed and (st == "unclear" or (st == "floor" and lv_unk))))
            else:
                st, hd = self.support(tr)
                if tentative:
                    ok = not tr.confirmed                     # seen once: worth a second look, whatever it seemed on
                else:
                    ok = tr.confirmed and st == "on" and \
                        (hd.id == int(rel[1:]) if rel.startswith("#") else same_kind(rel, hd.label))
            if ok:
                out.append(tr)
        return out

    # ------------------------------------------------------------ camera coverage
    def looked_at(self, cam_pos, cam_R, depth, intr, step=12, max_r=5.0, t=None):
        if t is not None:
            self.cap_ts = self.cap_ts[-40:] + [float(t)]
        f, cx, cy = intr
        H, W = depth.shape
        v, u = np.mgrid[step // 2:H:step, step // 2:W:step]
        d = depth[v, u]
        ok = (d > 0.05) & (d < max_r)
        d, u, v = d[ok], u[ok] + 0.5, v[ok] + 0.5
        pc = np.stack([(u - cx) / f * d, -(v - cy) / f * d, -d], 1)
        pm = pc @ cam_R.T + cam_pos
        # every floor cell between the camera and what it sees, up to max_r, where the ray passes low enough that
        # anything 0.3 m tall standing there would have been in its way
        o = cam_pos[:2]
        ends = pm[:, :2]
        oz = float(cam_pos[2])
        vec = ends - o
        L = np.linalg.norm(vec, axis=1)
        if len(L) == 0:
            return
        k = np.maximum(1, np.ceil(L / RES).astype(int))
        t = (np.arange(int(k.max()), dtype=np.float32)[None, :] / k[:, None]).astype(np.float32)
        zr = oz + t * (pm[:, 2:3].astype(np.float32) - oz)          # the ray's height over each cell it crosses
        m = (t <= 1.0) & (zr <= Z_SEE)
        if not m.any():
            return
        P = o[None, None].astype(np.float32) + t[..., None] * vec[:, None].astype(np.float32)
        ij = np.floor((P[m] + HALF) / RES).astype(np.int32)
        n = self.looked.shape[0]
        okk = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
        u = np.unique(ij[okk, 0].astype(np.int64) * n + ij[okk, 1])
        ci, cj = u // n, u % n
        r = np.hypot((ci + 0.5) * RES - HALF - o[0], (cj + 0.5) * RES - HALF - o[1])
        p = np.interp(r, P_DET_R, P_DET_P) * (r <= max_r)
        self.miss[ci, cj] *= (1.0 - p).astype(np.float32)
        self.looked[ci, cj] = self.miss[ci, cj] <= MISS_OK

    def frames_since(self, t0):
        """How many processed frames were taken at or after t0."""
        return sum(1 for c in self.cap_ts if c >= t0)

    def miss_at(self, xy):
        n = self.miss.shape[0]
        i, j = int((xy[0] + HALF) / RES), int((xy[1] + HALF) / RES)
        return float(self.miss[i, j]) if 0 <= i < n and 0 <= j < n else 1.0

    def searched_at(self, xy):
        return self.miss_at(xy) <= MISS_OK

    def coverage_near(self, xy, r):
        """Share of the free floor within r of xy that the camera has looked at (with a detector)."""
        n = self.looked.shape[0]
        i0, i1 = max(0, int((xy[0] - r + HALF) / RES)), min(n, int((xy[0] + r + HALF) / RES) + 1)
        j0, j1 = max(0, int((xy[1] - r + HALF) / RES)), min(n, int((xy[1] + r + HALF) / RES) + 1)
        free = self.grid.free()[i0:i1, j0:j1]
        if free.sum() == 0:
            return 0.0
        return float(((self.miss[i0:i1, j0:j1] <= 0.5) & free).sum() / free.sum())

    def unsearched(self, pose, min_area=1.0, max_n=4, frontiers=True):
        """Free floor (lidar) the camera has not looked at, as regions: (distance, bearing deg, area m2, centre,
        nearest point, kind); kind 'floor', or 'unmapped' for a frontier: known free floor bordering a large area
        the lidar has never mapped (what is there is unknown, so it is unsearched too)."""
        out = self._unsearched_floor(pose, min_area)
        if frontiers:
            out += self._frontiers(pose)
        out.sort(key=lambda r: (r[5] == "seen_once", r[0]))   # floor never looked at first, then seen once
        return out[:max_n]

    def _frontiers(self, pose, min_len=0.4, min_unknown=1.0):
        from scipy import ndimage
        occ = self.grid.occupied()
        free = self.grid.free()
        # unmapped: neither free nor occupied, in pieces at least 0.3 m across (the thin gaps between far rays and
        # a ray's own shadow are not areas)
        unknown = ndimage.binary_opening(~(free | occ), iterations=3)
        clear = ndimage.distance_transform_edt(~occ) * RES >= 0.35
        edge = free & clear & ndimage.binary_dilation(unknown, iterations=2)
        lab, n = ndimage.label(edge, structure=np.ones((3, 3)))
        if n == 0:
            return []
        x, y, h = pose
        out = []
        for k in range(1, n + 1):
            ii, jj = np.nonzero(lab == k)
            if len(ii) * RES < min_len:
                continue
            px, py = (ii + 0.5) * RES - HALF, (jj + 0.5) * RES - HALF
            # how much unmapped floor lies just beyond (within 1.5 m of the frontier's middle)
            mx, my = float(px.mean()), float(py.mean())
            r = int(1.5 / RES)
            ci, cj = int((mx + HALF) / RES), int((my + HALF) / RES)
            sub = unknown[max(0, ci - r):ci + r + 1, max(0, cj - r):cj + r + 1]
            area = float(sub.sum()) * RES * RES
            if area < min_unknown:
                continue
            ui, uj = np.nonzero(sub)
            cxy = np.asarray([(ui.mean() + max(0, ci - r) + 0.5) * RES - HALF,
                              (uj.mean() + max(0, cj - r) + 0.5) * RES - HALF])
            q = int(np.argmin((px - x) ** 2 + (py - y) ** 2))
            near = np.asarray([px[q], py[q]])
            dist = math.hypot(near[0] - x, near[1] - y)
            brg = math.degrees(((math.atan2(cxy[1] - y, cxy[0] - x) - h + math.pi) % (2 * math.pi)) - math.pi)
            out.append((dist, brg, area, cxy, near, "unmapped"))
        return out

    def _unsearched_floor(self, pose, min_area=1.0):
        from scipy import ndimage
        free = self.grid.free()
        # floor right beside or under an obstacle needs no looking at (anything standing there sticks up into view,
        # and the lidar sees under shelf boards where no camera can): only floor 0.35 m or more from obstacles counts
        clear = ndimage.distance_transform_edt(~self.grid.occupied()) * RES >= 0.35
        out = []
        for kind, part in (("floor", self.miss > 0.5), ("seen_once", self.miss <= 0.5)):
            out += self._regions(free & clear & ~self.looked & part, pose, min_area, kind)
        return out

    def _regions(self, todo, pose, min_area, kind):
        from scipy import ndimage
        # ignore slivers: open the mask
        todo = ndimage.binary_opening(todo, iterations=3)
        lab, n = ndimage.label(todo)
        if n == 0:
            return []
        out = []
        idx = np.arange(1, n + 1)
        areas = ndimage.sum(todo, lab, idx) * RES * RES
        cents = ndimage.center_of_mass(todo, lab, idx)
        x, y, h = pose
        for k, (a, c) in enumerate(zip(areas, cents)):
            if a < min_area:
                continue
            cxy = np.asarray(c) * RES - HALF + RES / 2
            ii, jj = np.nonzero(lab == k + 1)
            px, py = (ii + 0.5) * RES - HALF, (jj + 0.5) * RES - HALF
            q = int(np.argmin((px - x) ** 2 + (py - y) ** 2))
            near = np.asarray([px[q], py[q]])
            dx, dy = near[0] - x, near[1] - y
            dist = math.hypot(dx, dy)
            brg = math.degrees(((math.atan2(cxy[1] - y, cxy[0] - x) - h + math.pi) % (2 * math.pi)) - math.pi)
            out.append((dist, brg, float(a), cxy, near, kind))
        return out

    # ------------------------------------------------------------ the page
    def rel(self, pose, xy):
        x, y, h = pose
        dx, dy = xy[0] - x, xy[1] - y
        dist = math.hypot(dx, dy)
        brg = math.degrees(((math.atan2(dy, dx) - h + math.pi) % (2 * math.pi)) - math.pi)
        return dist, brg

    def free_by_direction(self, pose, n=8, max_r=6.0):
        """Free distance along n directions round the robot, from the lidar map (cells known occupied stop it)."""
        x, y, h = pose
        occ = self.grid.occupied()
        nn = occ.shape[0]
        out = []
        for k in range(n):
            a = h + 2 * math.pi * k / n
            r = 0.0
            while r < max_r:
                r += RES
                i = int((x + r * math.cos(a) + HALF) / RES)
                j = int((y + r * math.sin(a) + HALF) / RES)
                if not (0 <= i < nn and 0 <= j < nn) or occ[i, j]:
                    break
            out.append(r)
        return out

    def page(self, pose, sig, t, extra):
        x, y, h = pose
        lines = [f"you: at ({x:+.2f}, {y:+.2f}) m facing {math.degrees(h):+.0f} deg in the map (the map's origin is "
                 f"where you started, x was ahead, y left; + angles turn left); position known to about "
                 f"{max(sig[0], 0.03):.2f} m, heading to {max(math.degrees(sig[1]), 1.0):.0f} deg"]
        lines += extra.get("you", [])
        objs = [tr for tr in self.tracks if not tr.virtual and tr.confirmed]
        # things standing in a shelf (goods on its boards) are listed with that shelf, not one by one
        shelves = [tr for tr in objs if same_kind(tr.label, "shelf")]
        all_shelves = [tr for tr in self.tracks if not tr.virtual and not tr.gone and same_kind(tr.label, "shelf")]
        held = {}
        for tr in objs:
            if tr in shelves or (tr.size and max(tr.size) > 0.6):
                continue
            st, hd = self.support(tr)
            if (st == "on" and same_kind(hd.label, "shelf")) or st == "raised" or (st == "among" and all_shelves):
                held[tr.id] = True
        words = set(extra.get("focus", []))
        colours = words & COLOUR_WORDS
        floor_only = bool(words & {"floor", "ground"})

        def wanted(tr):
            if not any(same_kind(w, tr.label) for w in words):
                return False
            if colours and (tr.colour or "") not in colours:
                return False
            return self.support(tr)[0] in ("floor", "unclear") if floor_only else True
        loose = [tr for tr in objs if tr not in shelves and (tr.id not in held or wanted(tr))]
        loose.sort(key=lambda tr: self.rel(pose, tr.xy)[0])
        listed = [tr for tr in loose if wanted(tr)][:6]
        listed += [tr for tr in loose if tr not in listed][:6]
        listed.sort(key=lambda tr: self.rel(pose, tr.xy)[0])
        if objs:
            lines.append("objects you have seen (remembered when out of view), nearest first:")
            for tr in listed:
                dist, brg = self.rel(pose, tr.xy)
                w = max(tr.size) if tr.size else 0.0
                desc = f"{tr.colour} {tr.label}" if tr.colour and tr.label != "door" else tr.label
                ago = t - tr.last_t
                when = "in view now" if ago < 0.8 else f"last seen {ago:.0f} s ago"
                state = ""
                if same_kind(tr.label, "door"):
                    state = self._door_words(tr, pose)
                elif abs(tr.turned_deg()) > 12:
                    state = f"; turned {abs(tr.turned_deg()):.0f} deg since first seen"
                    if abs(tr.yaw_rate()) > 10:
                        state += f", turning {abs(tr.yaw_rate()):.0f} deg/s"
                gone = "; NOT THERE when last looked at (moved or a false sighting)" if tr.gone else ""
                st, hd = self.support(tr)
                if w <= 0.6 and not same_kind(tr.label, "door") and not same_kind(tr.label, "shelf"):
                    state += {"on": f"; on #{hd.id} {hd.label}" if hd is not None else "",
                              "raised": f"; up on something, its bottom {tr.z[0]:.1f} m above the floor",
                              "among": "; things right round it (shelving, a wall or other objects)",
                              "floor": f"; on the floor{self.level_words(tr)}, clear all round",
                              "unclear": "; not yet clear what it stands on"}[st]
                unc = math.sqrt(np.trace(tr.P))
                if tr.size and max(tr.size) > 1.8 * max(min(tr.size), 0.05):
                    side = math.degrees(((tr.yaw - pose[2] + math.pi / 2) % math.pi) - math.pi / 2)
                    state += f"; its long side lies along bearing {side:+.0f}/{side + (180 if side < 0 else -180):+.0f} deg"

                lines.append(f"  #{tr.id} {desc}: {dist:.1f} m {bearing_words(brg)} (bearing {brg:+.0f} deg; map "
                             f"{tr.xy[0]:+.1f}, {tr.xy[1]:+.1f}; +-{unc:.1f} m), about {w:.1f} m across{state}; "
                             f"{when}{gone}")
            if len(loose) > len(listed):
                lines.append(f"  ({len(loose) - len(listed)} more objects further away; ask for them by name)")
            if shelves:
                parts = []
                for sh in sorted(shelves, key=lambda tr: self.rel(pose, tr.xy)[0])[:4]:
                    d_, b_ = self.rel(pose, sh.xy)
                    parts.append(f"#{sh.id} {d_:.1f} m at bearing {b_:+.0f} deg (map {sh.xy[0]:+.1f}, {sh.xy[1]:+.1f})")
                cols = {}
                for tid in held:
                    tr = self.get(tid)
                    if tr is not None:
                        k = f"{tr.colour or ''} {tr.label}".strip()
                        cols[k] = cols.get(k, 0) + 1
                on = ", ".join(f"{n} {k}" for k, n in sorted(cols.items(), key=lambda kv: -kv[1]))
                lines.append(f"  shelf sections ({len(shelves)}), nearest: " + "; ".join(parts) +
                             (f"; on or among them: {on}" if on else ""))
        else:
            lines.append("objects you have seen: none yet")
        tent_all = self.tentative()
        tent = [tr for tr in tent_all if wanted(tr)]
        if tent_all and not tent:
            lines.append(f"possible objects (seen once, not confirmed): {len(tent_all)}, none of them what the task names")
        if tent:
            lines.append("possible objects (seen once, not confirmed; a second look confirms or clears them): " + "; ".join(
                f"#{tr.id} {(tr.colour + ' ') if tr.colour and tr.label != 'door' else ''}{tr.label} "
                f"{self.rel(pose, tr.xy)[0]:.1f} m at bearing {self.rel(pose, tr.xy)[1]:+.0f} deg" for tr in tent))
        trs = [g for g in self.ground if g.label != "step"]
        sts = [g for g in self.ground if g.label == "step"]
        if trs:
            lines.append("drops in the floor (depth camera; walking cannot cross them and the planner keeps you off "
                         "them), nearest first:")
            for g in sorted(trs, key=lambda g: self.rel(pose, g.xy)[0]):
                lines.append("  " + self.ground_words(g, pose))
        if sts:
            lines.append("steps to another floor level (depth camera; walking cannot climb or step off them and the "
                         "planner keeps you on your own level), nearest first:")
            for g in sorted(sts, key=lambda g: self.rel(pose, g.xy)[0]):
                lines.append("  " + self.ground_words(g, pose))
        wps = [tr for tr in self.tracks if tr.virtual]
        if wps:
            lines.append("your waypoints: " + "; ".join(
                f"{tr.name}: {self.rel(pose, tr.xy)[0]:.1f} m, bearing {self.rel(pose, tr.xy)[1]:+.0f} deg" for tr in wps))
        fr = self.free_by_direction(pose)
        names = ["ahead", "ahead-left", "left", "behind-left", "behind", "behind-right", "right", "ahead-right"]
        lines.append("free floor by direction (lidar): " + ", ".join(
            f"{nm} {'6+' if r >= 6.0 else f'{r:.1f}'}" for nm, r in zip(names, fr)) + " m" +
            (" (the lidar sees things that stand up, not drops or steps in the floor)" if self.ground else ""))
        un = self.unsearched(pose, max_n=6)
        fl = [u for u in un if u[5] == "floor"][:4]
        um = [u for u in un if u[5] == "unmapped"][:3]
        if fl:
            lines.append("floor your camera has not looked at yet: " + "; ".join(
                f"from {d:.1f} m away, centre at bearing {b:+.0f} deg ({a:.1f} m2)" for d, b, a, _, _, _ in fl))
        else:
            lines.append("floor your camera has not looked at yet: none left in the mapped area")
        if um:
            lines.append("unmapped areas (the lidar has not seen them; 'search' goes to their edge): " + "; ".join(
                f"edge {d:.1f} m away, area at bearing {b:+.0f} deg (about {a:.0f} m2)" for d, b, a, _, _, _ in um))
        return lines
