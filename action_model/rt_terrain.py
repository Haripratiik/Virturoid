"""The floor's shape from the depth camera: a 2.5D map in the map frame, and trenches found in it.

Every few control steps the depth image (no colour needed) is sampled on a grid of pixels and lifted into the map
frame with the robot's own estimate of where its camera is. Per 5 cm cell: how many frames saw a return within
2.5 cm of the floor there (flat) and how many saw a ray pass floor level there and end below it by at
least 2 cm or three times the depth noise at that range, whichever is more (a drop: seeing into a hole; the ray lands on the hole's far wall, not in the hole). Cells
seen dropping more often than flat are drops; drops are obstacles for walking (the lidar's map has only things
that stand up).

Heights are measured against the floor plane fitted in each frame (the pose estimate's pitch and height drift).
A group of 12+ drop cells, at least 0.5 m long and much longer than wide, is a trench. Its line is the group's long axis; its edges are measured
on the raw points of each frame that sees them, in 0.25 m bins along the line: in each bin the widest stretch with no
floor return that overlaps the drop cells that starts and ends at them; per frame the median width and middle over bins, kept as running
medians over frames (a frame far off the median is dropped). The line itself is the drop cells' long axis, refit as
they accumulate. Width = the distance between the two edges; depth =
the deepest return seen in it (a lower bound: the camera rarely sees the bottom of a narrow trench)."""
import math

import numpy as np
from scipy import ndimage

from rt_fusion import HALF, RES

FLAT_Z, DROP_Z = 0.025, -0.02
FAR_W = 0.03                  # a trench's far edge: the median of the floor returns this far past the gap (farmedian)
STEP_MAX = 0.25               # floors up to this far above or below the robot's are levels (steps); deeper is a pit
LEVEL_TOL = 0.025             # two floor heights closer than this are one level
HORIZ_NZ = 0.85               # a surface faces up when its normal's vertical part is at least this (31 deg)


class Terrain:
    def __init__(self):
        n = int(round(2 * HALF / RES))
        self.n = n
        self.flat = np.zeros((n, n), np.int16)
        self.nflat = np.zeros((n, n), np.int16)       # flat seen from under 1.5 m: a narrow trench there would show
        self.drop = np.zeros((n, n), np.int16)
        self.zlo = np.full((n, n), np.inf, np.float32)
        self.trenches = {}            # key -> {"u", "n", "c", "s_lo", "s_hi", "e": {-1: [..], 1: [..]}, "depth", ...}
        self._k = 0
        self.version = 0
        self._cam = None              # this frame's camera position (the far edge is the side away from it)
        self.level = 0.0              # the height of the floor the robot stands on (the start's floor is 0)
        self.lv_a = np.full((n, n), np.nan, np.float32)     # each cell's floor height (the more seen of two)
        self.lv_an = np.zeros((n, n), np.int16)
        self.lv_b = np.full((n, n), np.nan, np.float32)     # a second height seen there (another level, or noise)
        self.lv_bn = np.zeros((n, n), np.int16)
        self.lv_aw = np.zeros((n, n), np.float32)            # the summed precision of each cluster's frames
        self.lv_bw = np.zeros((n, n), np.float32)
        self.steps = {}               # key -> {"u", "n" (low side to high), "c", "a_lo", "a_hi", "lo", "hi", "e"}
        self._at_edge = False         # the robot within 0.4 m of a step's lip: its level is unsure this frame
        self._ks = 0

    def drops(self):
        return (self.drop >= 2) & (self.drop > self.flat)

    def update(self, t, depth, cam_pos, cam_R, intr, stride=8, row_stride=3, max_r=3.5, robot_xy=None):
        f, cx, cy = intr
        H, W = depth.shape
        if robot_xy is not None:
            self._robot_level(robot_xy)
        # rows densely (a narrow trench's far wall is a thin band of rows), columns sparsely
        vv, uu = np.mgrid[row_stride // 2:H:row_stride, stride // 2:W:stride]
        dz = depth[vv, uu]
        ok = dz > 0.05
        hz = self._facing_up(depth, f, cx, cy, cam_R, vv, uu)[ok]
        pc = np.stack([(uu - cx) * dz / f, -(vv - cy) * dz / f, -dz], -1)[ok]
        P = np.asarray(cam_pos, float) + pc @ np.asarray(cam_R, float).T
        r = np.hypot(P[:, 0] - cam_pos[0], P[:, 1] - cam_pos[1])
        sel = (r < max_r) & (P[:, 2] < 0.25)
        P, hz = P[sel], hz[sel]
        if not len(P):
            return
        ij = np.floor((P[:, :2] + HALF) / RES).astype(np.int64)
        ins = (ij[:, 0] >= 0) & (ij[:, 0] < self.n) & (ij[:, 1] >= 0) & (ij[:, 1] < self.n)
        P, ij, hz = P[ins], ij[ins], hz[ins]
        # heights against the floor as this frame sees it: a plane fitted to the near-floor returns (twice, the
        # second time without the points more than 2 cm off the first fit). The estimate's pitch and height drift
        # by a degree or a few cm while the robot turns; at 2 m that alone put flat floor 4 cm 'below' the floor.
        rr0 = np.hypot(P[:, 0] - cam_pos[0], P[:, 1] - cam_pos[1])
        cand = (np.abs(P[:, 2]) < 0.08) & (rr0 < 3.0)
        if cand.sum() < 200:
            return
        A = np.stack([P[:, 0] - cam_pos[0], P[:, 1] - cam_pos[1], np.ones(len(P))], -1)
        # the first fit on the robot's own level only (patch levels): the estimate's floor (z = 0) is under the
        # robot's feet, so near them the densest 3 cm band of up-facing heights within 3.5 cm of it is the floor the
        # robot stands on; a step's top or the floor below a ledge (7 cm off) stays out of the fit
        seed = cand
        near = cand & (rr0 < 1.5) & (np.abs(P[:, 2]) < 0.05) & hz
        if near.sum() >= 100:
            zs = P[near, 2]
            cs = np.arange(-0.035, 0.0351, 0.005)
            c0 = float(cs[int(np.argmax([(np.abs(zs - c_) < 0.015).sum() for c_ in cs]))])
            seed = near & (np.abs(P[:, 2] - c0) < 0.015)
        coef = np.linalg.lstsq(A[seed], P[seed, 2], rcond=None)[0]
        keep = cand & (np.abs(P[:, 2] - A @ coef) < 0.02) & hz   # facing up: no step face or trench wall
        if keep.sum() < 150:
            return
        # with a prior (patch planeprior): slope 0 (the estimate's attitude, drift about 1 deg) and offset 0, against
        # the returns' depth noise, so a short stretch of floor cannot tilt the plane
        sig = 0.002 + 0.002 * rr0[keep] ** 2
        Aw = A[keep] / sig[:, None]
        M = Aw.T @ Aw + np.diag([1.0 / 0.017 ** 2, 1.0 / 0.017 ** 2, 1.0 / 0.03 ** 2])
        coef = np.linalg.solve(M, Aw.T @ (P[keep, 2] / sig))
        if abs(coef[0]) > 0.06 or abs(coef[1]) > 0.06 or abs(coef[2]) > 0.06:
            return                                           # not a floor plane (or the estimate is far off): skip
        P = P.copy()
        P[:, 2] = P[:, 2] - A @ coef
        cam_pos = np.asarray(cam_pos, float).copy()
        cam_pos[2] -= coef[2]
        z = P[:, 2]
        flat = np.abs(z) < FLAT_Z
        if flat.any():
            cells = np.unique(ij[flat], axis=0)              # once per frame per cell
            self.flat[cells[:, 0], cells[:, 1]] += 1
            nr = flat & (np.hypot(P[:, 0] - cam_pos[0], P[:, 1] - cam_pos[1]) < 1.5)
            if nr.any():
                cells = np.unique(ij[nr], axis=0)
                self.nflat[cells[:, 0], cells[:, 1]] += 1
        if not self._at_edge:                                 # feet on two levels: this frame's heights are unsure
            self._patches(ij, z, hz, rr0)
        # a ray that ends below the floor passed over a hole: the hole is where it crossed floor level (it lands on
        # the far wall of a narrow trench, whose cell holds mostly floor returns). A ray that ends on a surface facing
        # up at most STEP_MAX below landed on the floor below a ledge: not a hole.
        cz = float(cam_pos[2])
        rr = np.hypot(P[:, 0] - cam_pos[0], P[:, 1] - cam_pos[1])
        dd = np.linalg.norm(P - np.asarray(cam_pos, float), axis=1)
        thr = np.maximum(-DROP_Z, 3.0 * (0.002 + 0.002 * dd * dd))   # 3 sigma of the depth noise at that range
        below = (z < -thr) & (rr < 2.5) & ~(hz & (z > -STEP_MAX)) & (not self._at_edge)
        if below.any():                   # landed at the height of lower floor seen within 30 cm: not a hole
            lv = self.levels() - self.level
            lowz = np.where(np.isfinite(lv) & (lv <= -LEVEL_TOL) & (lv >= -STEP_MAX), lv, np.nan)
            fl = hz & (z <= -LEVEL_TOL) & (z >= -STEP_MAX)            # this frame's lower floor, facing up
            if fl.any():
                lowz[ij[fl, 0], ij[fl, 1]] = z[fl]
            if np.isfinite(lowz).any():
                for k_ in np.nonzero(below)[0]:
                    i_, j_ = ij[k_]
                    win = lowz[max(0, i_ - 6):i_ + 7, max(0, j_ - 6):j_ + 7]
                    if np.any(np.abs(win - z[k_]) < LEVEL_TOL):
                        below[k_] = False
        if below.any() and cz > 0.05:
            Q = P[below]
            fr = cz / (cz - Q[:, 2])
            X = np.asarray(cam_pos[:2], float) + fr[:, None] * (Q[:, :2] - np.asarray(cam_pos[:2], float))
            hij = np.floor((X + HALF) / RES).astype(np.int64)
            okh = (hij[:, 0] >= 0) & (hij[:, 0] < self.n) & (hij[:, 1] >= 0) & (hij[:, 1] < self.n)
            cells = np.unique(hij[okh], axis=0)
            if len(cells):
                self.drop[cells[:, 0], cells[:, 1]] += 1
                np.minimum.at(self.zlo, (hij[okh, 0], hij[okh, 1]), Q[okh, 2].astype(np.float32))
        self._cam = np.asarray(cam_pos, float)
        self._detect(t, P)
        self._detect_steps(t, P)
        self.version += 1

    # ------------------------------------------------------------ floor heights (levels)
    @staticmethod
    def _facing_up(depth, f, cx, cy, cam_R, vv, uu, k=4):
        """At each sampled pixel: does the surface face up (a floor, a step's top)? Its normal from the points k
        pixels right/left and down/up (depth smoothed 5 x 5, holes left out), rotated into the map frame."""
        H, W = depth.shape
        okd = (depth > 0.05).astype(np.float32)
        den = ndimage.uniform_filter(okd, 5)
        ds = np.where(den > 0.5, ndimage.uniform_filter(depth * okd, 5) / np.maximum(den, 1e-6), 0.0)

        def pt(dv, du):
            v = np.clip(vv + dv, 0, H - 1)
            u = np.clip(uu + du, 0, W - 1)
            d = ds[v, u]
            return np.stack([(u - cx) * d / f, -(v - cy) * d / f, -d], -1), d

        pr, dr = pt(0, k)
        pl, dl = pt(0, -k)
        pd_, dd_ = pt(k, 0)
        pu, du_ = pt(-k, 0)
        p0, d0 = pt(0, 0)
        Rt = np.asarray(cam_R, float).T
        nm = np.cross(pr - pl, pd_ - pu) @ Rt
        nz = np.abs(nm[..., 2]) / np.maximum(np.linalg.norm(nm, axis=-1), 1e-9)
        # and the neighbours at the point's own height (patch upflat): a point just under a lip has the floor above
        # in its window, so its normal can read 'up' while one neighbour is 2 cm or more higher
        z0 = (p0 @ Rt)[..., 2]
        tol = 0.01 + 0.002 * d0 * d0
        level = np.ones(z0.shape, bool)
        for q in (pr, pl, pd_, pu):
            level &= np.abs((q @ Rt)[..., 2] - z0) < tol
        return (dr > 0.05) & (dl > 0.05) & (dd_ > 0.05) & (du_ > 0.05) & (d0 > 0.05) & (nz > HORIZ_NZ) & level

    def _patches(self, ij, z, hz, rr):
        """This frame's floor heights: up-facing returns within STEP_MAX of the robot's floor and 3 m, one mean per
        cell, as absolute heights (+ self.level); each cell keeps the more seen of two heights 2.5 cm apart."""
        m = hz & (np.abs(z) < STEP_MAX) & (rr < 2.5)
        if not m.any():
            return
        cells, inv = np.unique(ij[m, 0] * self.n + ij[m, 1], return_inverse=True)
        mf = (np.bincount(inv, weights=z[m] + self.level) / np.bincount(inv)).astype(np.float32)
        dmin = np.full(len(cells), 9.0)
        np.minimum.at(dmin, inv, rr[m])
        wf = (1.0 / (0.002 + 0.002 * dmin ** 2 + 0.01 * dmin) ** 2).astype(np.float32)   # this frame's precision
        Av, An, Bv, Bn = self.lv_a.ravel(), self.lv_an.ravel(), self.lv_b.ravel(), self.lv_bn.ravel()
        Aw, Bw = self.lv_aw.ravel(), self.lv_bw.ravel()
        a, an, b, bn, aw, bw = Av[cells], An[cells], Bv[cells], Bn[cells], Aw[cells], Bw[cells]
        new = an == 0
        on_a = ~new & (np.abs(mf - a) < LEVEL_TOL)
        on_b = ~new & ~on_a & (bn > 0) & (np.abs(mf - b) < LEVEL_TOL)
        other = ~new & ~on_a & ~on_b
        a[on_a] += (mf[on_a] - a[on_a]) * wf[on_a] / (aw[on_a] + wf[on_a])
        aw[on_a] += wf[on_a]
        an[on_a] += 1
        a[new], an[new], aw[new] = mf[new], 1, wf[new]
        b[on_b] += (mf[on_b] - b[on_b]) * wf[on_b] / (bw[on_b] + wf[on_b])
        bw[on_b] += wf[on_b]
        bn[on_b] += 1
        rep = other & (bn <= 1)
        b[rep], bn[rep], bw[rep] = mf[rep], 1, wf[rep]
        bn[other & ~rep] -= 1
        sw = bn > an                                          # the second height is now the more seen: swap
        a2, an2, aw2 = a[sw].copy(), an[sw].copy(), aw[sw].copy()
        a[sw], an[sw], aw[sw] = b[sw], bn[sw], bw[sw]
        b[sw], bn[sw], bw[sw] = a2, an2, aw2
        Av[cells], An[cells], Bv[cells], Bn[cells], Aw[cells], Bw[cells] = a, an, b, bn, aw, bw

    def levels(self):
        """Each cell's floor height (the start's floor is 0), NaN where no up-facing floor was seen twice."""
        return np.where(self.lv_an >= 2, self.lv_a, np.nan).astype(np.float32)

    def other_level(self):
        """Cells whose floor is a step up or down from the robot's (LEVEL_TOL to STEP_MAX): a walk keeps off them."""
        d = self.levels() - self.level
        return np.isfinite(d) & (np.abs(d) >= LEVEL_TOL) & (np.abs(d) <= STEP_MAX)

    def _robot_level(self, xy):
        """The robot's floor. Near a known step: the level on its side of the nearest one (0.25 to 3 m from the lip,
        within its length + 0.3 m); within 0.4 m of a lip the frame is marked ambiguous (self._at_edge). Elsewhere:
        the mapped heights under it (15 cm round), when 70% agree on a level 2.5 cm or more from the one it had."""
        p = np.asarray(xy, float)
        self._at_edge = False
        best = None
        for st in self.steps.values():
            if not st.get("e"):
                continue
            a = float((p - st["c"]) @ st["u"])
            if a < st["a_lo"] - 0.3 or a > st["a_hi"] + 0.3:
                continue
            s = float((p - st["c"]) @ st["n"]) - self.step_geometry(st)[0]
            if abs(s) < 0.4:
                self._at_edge = True
            if 0.25 <= abs(s) <= 3.0 and (best is None or abs(s) < abs(best[0])):
                best = (s, st)
        if best is not None:
            s, st = best
            lvl = st["hi"] if s > 0 else st["lo"]
            if abs(lvl - self.level) >= LEVEL_TOL:
                self.level = lvl
            return
        i, j = int((xy[0] + HALF) / RES), int((xy[1] + HALF) / RES)
        sl = (slice(max(0, i - 3), i + 4), slice(max(0, j - 3), j + 4))
        lv = self.lv_a[sl][self.lv_an[sl] >= 2]
        if len(lv) < 5:
            return
        med = float(np.median(lv))
        if (np.abs(lv - med) < LEVEL_TOL).mean() >= 0.7 and abs(med - self.level) >= LEVEL_TOL:
            self.level = med


    # ------------------------------------------------------------ trenches
    def _detect(self, t, P):
        lab, nlab = ndimage.label(self.drops(), structure=np.ones((3, 3), int))
        if nlab == 0:
            return
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        for k in np.nonzero(sizes >= 12)[0] + 1:
            ii, jj = np.nonzero(lab == k)
            xy = np.stack([(ii + 0.5) * RES - HALF, (jj + 0.5) * RES - HALF], -1)
            c = xy.mean(axis=0)
            ev, evec = np.linalg.eigh(np.cov((xy - c).T) + 1e-9 * np.eye(2))
            u = evec[:, 1]
            if ev[1] < 4.0 * ev[0] or np.ptp((xy - c) @ u) < 0.5:
                continue                                     # not a long, narrow drop: a hole, not a trench (still a drop)
            if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
                u = -u                                       # one orientation per line
            nrm = np.asarray([-u[1], u[0]])
            a = (xy - c) @ u
            s = (xy - c) @ nrm
            if not self._floor_both_sides(c, u, nrm, float(a.min()), float(a.max()), float(s.min()), float(s.max())):
                continue                                     # the lower floor on one side: a ledge's shadow
            tr = self._match(c, u)
            if tr is None:
                self._k += 1
                tr = self.trenches[self._k] = {"key": self._k, "first_t": t, "w": [], "mid": []}
            elif float(np.dot(u, tr["u"])) < 0:
                u, nrm = -u, -nrm                            # keep the line's orientation from frame to frame
                a, s = -a, -s
            tr["u"], tr["n"], tr["c"] = u, nrm, c            # the line: all its drop cells so far (they accumulate)
            tr["a_lo"], tr["a_hi"] = float(a.min()) - RES / 2, float(a.max()) + RES / 2
            tr["s_lo"], tr["s_hi"] = float(s.min()) - RES / 2, float(s.max()) + RES / 2
            zl = self.zlo[ii, jj]
            tr["depth"] = float(-np.min(zl[np.isfinite(zl)])) if np.isfinite(zl).any() else 0.06
            tr["t"] = t
            # edges from this frame's raw flat returns across the line, in 0.25 m bins along it: in each bin the
            # widest stretch with no floor return that starts and ends at the drop cells (within 12 cm of them: a
            # stretch that starts further away is floor the camera did not see, not trench)
            pa = (P[:, :2] - c) @ u
            ps = (P[:, :2] - c) @ nrm
            mid = 0.5 * (tr["s_lo"] + tr["s_hi"])
            near = (np.abs(P[:, 2]) < FLAT_Z) & (pa > tr["a_lo"]) & (pa < tr["a_hi"]) & (np.abs(ps - mid) < 0.5)
            far_hi = self._cam is None or float((self._cam[:2] - c) @ nrm) < mid      # the camera on the -n side
            bins = []
            for b0 in np.arange(tr["a_lo"], tr["a_hi"], 0.25):
                q = np.sort(ps[near & (pa >= b0) & (pa < b0 + 0.25)])
                if len(q) < 10:
                    continue
                gaps = np.diff(q)
                over = (q[:-1] < tr["s_hi"]) & (q[1:] > tr["s_lo"]) & (q[:-1] > tr["s_lo"] - 0.12) & \
                    (q[1:] < tr["s_hi"] + 0.12)
                if not over.any():
                    continue
                i = int(np.argmax(np.where(over, gaps, -1.0)))
                if (q[:i + 1] > q[i] - 0.15).sum() >= 3 and (q[i + 1:] < q[i + 1] + 0.15).sum() >= 3:
                    lo, hi = float(q[i]), float(q[i + 1])
                    # the far edge (the wall the camera sees face on: its top band counts as floor and depth noise
                    # scatters it into the gap) at the median of the floor returns within FAR_W past the gap
                    if far_hi:
                        hi = float(np.median(q[(q >= q[i + 1]) & (q < q[i + 1] + FAR_W)]))
                    else:
                        lo = float(np.median(q[(q <= q[i]) & (q > q[i] - FAR_W)]))
                    bins.append((b0 + 0.125, lo, hi))
            if len(bins) >= 2:
                B = np.asarray(bins)
                w_f = float(np.median(B[:, 2] - B[:, 1]))
                m_f = float(np.median(0.5 * (B[:, 1] + B[:, 2])))
                if len(tr["w"]) >= 5 and abs(w_f - float(np.median(tr["w"]))) > max(0.04, 0.3 * float(np.median(tr["w"]))):
                    continue                                 # one frame far off the rest: a bad view, not news
                tr["w"] = (tr["w"] + [w_f])[-15:]
                pm = c + nrm * m_f                           # the middle as a point: the line's frame may move
                tr["mid"] = (tr["mid"] + [(float(pm[0]), float(pm[1]))])[-15:]

    def _floor_both_sides(self, c, u, nrm, a0, a1, s0, s1):
        """A trench has the robot's floor on both sides: 10-30 cm off each side of the drop cells, of the cells
        whose height is known, most (60%) are at the robot's level (none known: no evidence against)."""
        lv = self.levels()
        for side, s_edge in ((-1, s0), (1, s1)):
            n_mine = n_known = 0
            for a in np.arange(a0, a1 + 1e-9, 0.1):
                for ds in (0.10, 0.20, 0.30):
                    p = c + u * a + nrm * (s_edge + side * ds)
                    i, j = int((p[0] + HALF) / RES), int((p[1] + HALF) / RES)
                    if 0 <= i < self.n and 0 <= j < self.n and np.isfinite(lv[i, j]):
                        n_known += 1
                        n_mine += abs(float(lv[i, j]) - self.level) < LEVEL_TOL
            if n_known >= 5 and n_mine < 0.6 * n_known:
                return False
        return True

    def _match(self, c, u):
        for tr in self.trenches.values():
            if abs(float(np.dot(u, tr["u"]))) > math.cos(math.radians(15)) and \
                    abs(float(np.dot(c - tr["c"], tr["n"]))) < 0.3:
                return tr
        return None

    def geometry(self, tr):
        """(edge on the -n side, edge on the +n side, measured?) along the trench's normal, from its line's centre."""
        if tr.get("w") and tr.get("mid"):
            w = float(np.median(tr["w"]))
            m = float(np.median([(np.asarray(p) - tr["c"]) @ tr["n"] for p in tr["mid"]]))
            return m - w / 2, m + w / 2, True
        return tr["s_lo"], tr["s_hi"], False

    def ends(self, tr, occ):
        """Each end of the trench along its line (-1: the a_lo end, +1: the a_hi end): 'floor' when flat floor was
        seen where the trench would go on (its middle line, 0.1-0.45 m past the end seen, from under 1.5 m where
        a drop would have shown, and no drop there): a way round; 'wall' when
        the lidar has something standing there; else 'unseen'. occ: the lidar's occupied cells."""
        e_lo, e_hi, _ = self.geometry(tr)
        u, nrm, c = tr["u"], tr["n"], tr["c"]
        mid = 0.5 * (e_lo + e_hi)
        out = {}
        for side, a_end in ((-1, tr["a_lo"]), (1, tr["a_hi"])):
            flat = wall = 0
            for da in (0.10, 0.20, 0.30, 0.45):
                p = c + u * (a_end + side * da) + nrm * mid
                i, j = int((p[0] + HALF) / RES), int((p[1] + HALF) / RES)
                if not (0 <= i < self.n and 0 <= j < self.n):
                    continue
                if occ[max(0, i - 1):i + 2, max(0, j - 1):j + 2].any():
                    wall += 1
                elif self.nflat[i, j] >= 2 and self.drop[i, j] == 0:
                    flat += 1
            out[side] = "wall" if wall >= 1 else ("floor" if flat >= 3 else "unseen")
        return out

    def width(self, tr):
        e_lo, e_hi, both = self.geometry(tr)
        return max(0.02, e_hi - e_lo), both

    def strip(self, tr, margin=0.05, ends=None):
        """The trench's cells (both edges widened by margin, along the length seen + 0.3 m at each end not seen to
        stop: an end where flat floor was seen past it is not extended)."""
        e_lo, e_hi, _ = self.geometry(tr)
        n = self.n
        u, nrm, c = tr["u"], tr["n"], tr["c"]
        ends = ends or {}
        L0 = tr["a_lo"] - (0.0 if ends.get(-1) == "floor" else 0.3)
        L1 = tr["a_hi"] + (0.0 if ends.get(1) == "floor" else 0.3)
        corners = [c + u * a + nrm * s for a in (L0, L1) for s in (e_lo - margin, e_hi + margin)]
        xs, ys = [p[0] for p in corners], [p[1] for p in corners]
        i0, i1 = max(0, int((min(xs) + HALF) / RES)), min(n, int((max(xs) + HALF) / RES) + 1)
        j0, j1 = max(0, int((min(ys) + HALF) / RES)), min(n, int((max(ys) + HALF) / RES) + 1)
        m = np.zeros((n, n), bool)
        if i1 <= i0 or j1 <= j0:
            return m
        ii, jj = np.mgrid[i0:i1, j0:j1]
        px, py = (ii + 0.5) * RES - HALF - c[0], (jj + 0.5) * RES - HALF - c[1]
        a = px * u[0] + py * u[1]
        s = px * nrm[0] + py * nrm[1]
        m[i0:i1, j0:j1] = (a >= L0) & (a <= L1) & (s >= e_lo - margin) & (s <= e_hi + margin)
        return m

    # ------------------------------------------------------------ steps
    def _detect_steps(self, t, P):
        lv = self.levels()
        known = np.isfinite(lv)
        d = lv - self.level
        mine = known & (np.abs(d) < LEVEL_TOL)
        oth = known & (np.abs(d) >= LEVEL_TOL) & (np.abs(d) <= STEP_MAX)
        if oth.sum() < 12 or mine.sum() < 12:
            return
        lab, nlab = ndimage.label(oth, structure=np.ones((3, 3), int))
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
        mine_d = ndimage.binary_dilation(mine, iterations=3)
        for k in np.nonzero(sizes >= 12)[0] + 1:
            g = lab == k
            gb = g & mine_d                                  # the other level's cells within 15 cm of the robot's
            if gb.sum() < 8:
                continue
            mb = mine & ndimage.binary_dilation(g, iterations=3)
            ii, jj = np.nonzero(gb | mb)
            xy = np.stack([(ii + 0.5) * RES - HALF, (jj + 0.5) * RES - HALF], -1)
            c = xy.mean(axis=0)
            ev, evec = np.linalg.eigh(np.cov((xy - c).T) + 1e-9 * np.eye(2))
            u = evec[:, 1]
            if ev[1] < 4.0 * ev[0] or np.ptp((xy - c) @ u) < 0.5:
                continue                                     # not a long edge: a raised patch, not a step
            if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
                u = -u
            nrm = np.asarray([-u[1], u[0]])
            gi, gj = np.nonzero(gb)
            mi, mj = np.nonzero(mb)
            gxy = np.stack([(gi + 0.5) * RES - HALF, (gj + 0.5) * RES - HALF], -1)
            mxy = np.stack([(mi + 0.5) * RES - HALF, (mj + 0.5) * RES - HALF], -1)
            h = float(np.median(lv[g]))                     # the whole patch of the other level (patch flushrise)
            s_g, s_m = float(np.mean((gxy - c) @ nrm)), float(np.mean((mxy - c) @ nrm))
            if (s_g > s_m) != (h > self.level):
                nrm = -nrm                                   # n points from the low side to the high side
                s_g, s_m = -s_g, -s_m
            lo_lv, hi_lv = (self.level, h) if h > self.level else (h, self.level)
            st = self._match_step(c, u)
            if st is None:
                self._ks += 1
                st = self.steps[self._ks] = {"key": self._ks, "first_t": t, "e": []}
            elif float(np.dot(u, st["u"])) < 0:
                u = -u
            a = (xy - c) @ u
            st.update(u=u, n=nrm, c=c, a_lo=float(a.min()) - RES / 2, a_hi=float(a.max()) + RES / 2,
                      lo=lo_lv, hi=hi_lv, t=t, coarse=0.5 * (s_g + s_m))
            self._step_edge(st, P)

    def _match_step(self, c, u):
        for st in self.steps.values():
            if abs(float(np.dot(u, st["u"]))) > math.cos(math.radians(15)) and \
                    abs(float(np.dot(c - st["c"], st["n"]))) < 0.3:
                return st
        return None

    def _step_edge(self, st, P):
        """The high level's lip in this frame, in 0.25 m bins along the edge, from returns at the high level
        (absolute heights within LEVEL_TOL): seen from below, the median of those within FAR_W of the nearest one to
        the low side (the face's top band counts as top, as a trench's far wall does); seen from above, the nearest
        one. Kept as a running median over frames (15)."""
        c, u, nrm = st["c"], st["u"], st["n"]
        za = P[:, 2] + self.level
        pa = (P[:, :2] - c) @ u
        ps = (P[:, :2] - c) @ nrm
        close = (pa > st["a_lo"]) & (pa < st["a_hi"]) & (np.abs(ps - st["coarse"]) < 0.3)
        if self._cam is not None:
            close &= np.hypot(P[:, 0] - self._cam[0], P[:, 1] - self._cam[1]) < 2.0
        sel = close & (np.abs(za - st["hi"]) < LEVEL_TOL)
        low = close & (np.abs(za - st["lo"]) < LEVEL_TOL)
        from_below = self._cam is not None and float((self._cam[:2] - c) @ nrm) < st["coarse"]
        bins = []
        for b0 in np.arange(st["a_lo"], st["a_hi"], 0.25):
            inb = (pa >= b0) & (pa < b0 + 0.25)
            q = np.sort(ps[sel & inb])
            if len(q) < 5:
                continue
            e_b = float(np.median(q[q < q[0] + FAR_W])) if from_below else float(q[0])
            ql = ps[low & inb]
            if ((ql < e_b) & (ql > e_b - 0.3)).sum() < 3:
                continue                                     # the lower level not in view next to it here
            bins.append(e_b)
        if len(bins) >= 2:
            e_f = float(np.median(bins))
            st["e"] = (st["e"] + [(float((c + nrm * e_f)[0]), float((c + nrm * e_f)[1]))])[-15:]

    def step_geometry(self, st):
        """(the lip's offset along n from the line's centre, measured?)"""
        if st.get("e"):
            return float(np.median([(np.asarray(p) - st["c"]) @ st["n"] for p in st["e"]])), True
        return float(st["coarse"]), False
