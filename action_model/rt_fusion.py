"""Sensor fusion. From the robot's own sensors only (IMU, encoders, foot forces, lidar) it keeps the trunk's
pose and velocity, and catches the usual robot errors:
  orientation: gyro integrated at the IMU rate, roll and pitch pulled to gravity by the accelerometer (only while it
    reads about 1 g), the gyro's bias re-estimated whenever the robot stands still;
  leg odometry: feet that carry load are taken as fixed to the floor, so the trunk moves opposite to them (joint
    encoders through the body's own kinematics), turned into the world by the orientation;
  lidar: each sweep is matched to the map built so far (a correlative search round the odometry's guess), the pose
    corrected when the match is good, the map then updated (cells along each ray free, the end cell occupied);
  checks: legs and lidar disagreeing (slipping, stuck, pushed), a poor match (the map does not fit: something moved
    or the pose is lost), dropouts (too few returns), a fall (tilt), a sensor going silent.
Frames: 'map' is where the robot started (x ahead, y left), the trunk frame is the robot's own."""
import math
import os

import mujoco
import numpy as np
from scipy import ndimage

import eval_policy as E
from legs_core import mj_model

RES = 0.05                                    # map cell (m)
HALF = 20.0                                   # the map spans -20..20 m round the start
L_HIT, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -4.0, 4.0
OBST_Z = (0.10, 2.2)                          # a lidar point this high above the floor is an obstacle
OBST_SLOPE = 0.015                            # ... plus this per metre of range (a degree of tilt error)
FOOT_ON_N = 3.0                               # a foot reading more than this (N) carries load
K_LEG = 0.25                                   # leg odometry's pull on the IMU velocity per leg update


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.asarray([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                       w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_R(q):
    w, x, y, z = q
    return np.asarray([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                       [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of_R(R):
    return math.atan2(R[1, 0], R[0, 0])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class LegKinematics:
    """The body's own kinematics (its design, not the simulator's state): foot tips in the trunk frame."""
    def __init__(self, seed):
        xml, p, c, q0, z = E.body(seed)
        self.m = mj_model(xml)
        self.d = mujoco.MjData(self.m)
        self.feet, self.hl = np.asarray(c["feet"]), np.asarray(c["foot_hl"])
        self.r = np.asarray(c["foot_r"])

    def feet_in_trunk(self, qj):
        d = self.d
        d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        d.qpos[7:] = qj
        mujoco.mj_kinematics(self.m, d)
        P = d.geom_xpos[self.feet]
        Z = d.geom_xmat[self.feet].reshape(-1, 3, 3)[:, :, 2]
        return P - Z * self.hl[:, None] - np.asarray([0, 0, 1.0]) * self.r[:, None]


class Grid:
    """Occupancy grid in the map frame: log-odds per cell, plus when each cell was last seen."""
    def __init__(self):
        self.n = int(round(2 * HALF / RES))
        self.L = np.zeros((self.n, self.n), np.float32)
        self.seen = np.zeros((self.n, self.n), bool)
        self.ztop = np.full((self.n, self.n), -1.0, np.float32)   # highest obstacle return in each cell (-1: none)
        self.like = None                      # likelihood field for matching (rebuilt every few sweeps)
        self.dirty = 0

    def ij(self, xy):
        return np.floor((np.asarray(xy) + HALF) / RES).astype(np.int64)

    def inside(self, ij):
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.n) & (ij[..., 1] >= 0) & (ij[..., 1] < self.n)

    def occupied(self):
        return self.L > 0.7

    def free(self):
        return self.L < -0.7

    def rebuild(self, centre=None, half=7.0):
        """The likelihood field the matcher reads, near the robot only (a 14 m square; elsewhere it reads 0)."""
        occ = self.occupied()
        if not occ.any():
            return
        c = self.ij(np.zeros(2) if centre is None else np.asarray(centre)[:2])
        h = int(half / RES)
        i0, i1 = max(0, c[0] - h), min(self.n, c[0] + h)
        j0, j1 = max(0, c[1] - h), min(self.n, c[1] + h)
        like = np.zeros((self.n, self.n), np.float32)
        sub = occ[i0:i1, j0:j1]
        if sub.any():
            dist = ndimage.distance_transform_edt(~sub) * RES
            like[i0:i1, j0:j1] = np.exp(-0.5 * (np.minimum(dist, 0.5) / 0.06) ** 2)
        self.like = like
        self.dirty = 0

    def score(self, pts):
        ij = self.ij(pts)
        ok = self.inside(ij)
        s = np.zeros(len(pts), np.float32)
        s[ok] = self.like[ij[ok, 0], ij[ok, 1]]
        return s

    def insert(self, origin, hits, frees, only_unknown=False):
        """Rays from origin: cells along them free (to `frees` end points and short of `hits`), hit cells occupied.
        Given heights (origin and end points as x, y, z), a ray clears a cell that has held an obstacle only where it
        passes no higher than that obstacle's top plus 5 cm: a ray skimming over a low box says nothing about it.
        End points are first merged per cell, so 5,760 beams cost about as much as the cells they end in."""
        o3 = np.asarray(origin, float).reshape(-1)
        o, oz = o3[:2], (float(o3[2]) if o3.size > 2 else None)
        hits, frees = np.asarray(hits, float), np.asarray(frees, float)
        dim = 3 if (oz is not None and ((hits.ndim == 2 and hits.shape[-1] == 3) or
                                        (frees.ndim == 2 and frees.shape[-1] == 3))) else 2
        hits, frees = hits.reshape(-1, hits.shape[-1] if hits.size else dim), frees.reshape(-1, frees.shape[-1] if frees.size else dim)
        if dim == 2:
            hits, frees = hits[:, :2], frees[:, :2]
        if dim == 3 and len(hits):                     # the highest return in each cell, before merging end points
            ih0 = self.ij(hits[:, :2])
            ok0 = self.inside(ih0)
            np.maximum.at(self.ztop, (ih0[ok0, 0], ih0[ok0, 1]), hits[ok0, 2].astype(np.float32))

        def dedupe(pts):
            if len(pts) == 0:
                return pts.reshape(0, dim)
            _, idx = np.unique(np.floor(pts[:, :2] / RES).astype(np.int64), axis=0, return_index=True)
            return pts[idx]
        hits, frees = dedupe(hits), dedupe(frees)
        ends = np.concatenate([hits, frees])
        if len(ends) == 0:
            return
        vec = ends[:, :2] - o
        length = np.linalg.norm(vec, axis=1)
        k = np.maximum(1, np.ceil(length / RES).astype(int))
        kmax = int(k.max())
        t = np.arange(kmax, dtype=np.float32)[None, :] / k[:, None]
        m = t < 1.0
        n_hit = len(hits)
        m[:n_hit] &= (t[:n_hit] * length[:n_hit, None]) < (length[:n_hit, None] - RES)
        P = o[None, None, :] + t[..., None] * vec[:, None, :]
        ij = np.floor((P[m] + HALF) / RES).astype(np.int64)
        ok = self.inside(ij)
        ij = ij[ok]
        if dim == 3:
            zr = (oz + t * (ends[:, 2:3] - oz))[m][ok]               # the ray's height over each cell it crosses
            zt = self.ztop[ij[:, 0], ij[:, 1]]
            ij = ij[(zt < 0.0) | (zr <= zt + 0.05)]
        lin = np.unique(ij[:, 0] * self.n + ij[:, 1])
        Lf = self.L.reshape(-1)
        if only_unknown:
            lin = lin[np.abs(Lf[lin]) <= 0.7]
        Lf[lin] = np.clip(Lf[lin] + L_FREE, L_MIN, L_MAX)
        zf = self.ztop.reshape(-1)
        zf[lin[Lf[lin] < 0.0]] = -1.0                                # cleared: it forgets the top it had
        self.seen.reshape(-1)[lin] = True
        if n_hit:
            ih = self.ij(hits[:, :2])
            ok = self.inside(ih)
            lin = np.unique(ih[ok, 0] * self.n + ih[ok, 1])
            if only_unknown:
                lin = lin[np.abs(Lf[lin]) <= 0.7]
            Lf[lin] = np.clip(Lf[lin] + L_HIT, L_MIN, L_MAX)
            self.seen.reshape(-1)[lin] = True
        self.dirty += 1
        self.version = getattr(self, "version", 0) + 1
        self.centre = o

class Fusion:
    def __init__(self, seed, lidar_pose, cam_pose, z_stand):
        self.kin = LegKinematics(seed)
        self.q = np.asarray([1.0, 0, 0, 0])   # trunk orientation (map <- trunk); yaw starts at 0
        self.bias = np.zeros(3)
        self.p = np.zeros(2)                  # trunk position in the map frame
        self.p_odo = np.zeros(2)              # the same, from IMU + leg odometry only (no lidar correction)
        self.v_b = np.zeros(3)                # trunk velocity, its own frame
        self.v_w = np.zeros(3)                # trunk velocity, world frame: IMU-integrated, pulled to leg odometry
        self.z = float(z_stand)               # trunk height above the floor (from the legs)
        self.lidar_pos, self.lidar_quat = lidar_pose
        self.cam_pos, self.cam_quat = cam_pose
        self.grid = Grid()
        self.feet_prev, self.t_prev = None, None
        self.still_t, self.still_g = 0.0, []
        self.sig_xy, self.sig_yaw = 0.0, 0.0  # 1-sigma pose uncertainty (grows with odometry, shrinks on a match)
        self.win = []                         # (t, legs displacement, lidar correction) for the disagreement check
        self.flags = {}
        self.match = {"score": None, "n": 0, "ok": None}
        self.n_sweeps = 0
        self.key_pose = None
        self.t = 0.0
        self.last = {"imu": 0.0, "lidar": 0.0, "enc": 0.0}

    # ------------------------------------------------------------ IMU
    def on_imu(self, samples):
        for t, g, a in samples:
            dt = t - self.t if self.t > 0 else 0.004
            self.t = t
            w = np.asarray(g) - self.bias
            an = np.linalg.norm(a)
            if abs(an - 9.81) < 2.0:          # roll and pitch toward gravity (Mahony, proportional term)
                R = quat_to_R(self.q)
                up_est = R.T @ np.asarray([0, 0, 1.0])
                e = np.cross(np.asarray(a) / an, up_est)
                w = w + 0.4 * e
            dq = np.concatenate([[1.0], 0.5 * w * dt])
            self.q = quat_mul(self.q, dq)
            self.q /= np.linalg.norm(self.q)
            self.v_w = self.v_w + (quat_to_R(self.q) @ np.asarray(a) - np.asarray([0.0, 0.0, 9.81])) * dt
            self.still_g.append(np.asarray(g))
        if samples:
            self.last["imu"] = samples[-1][0]

    # ------------------------------------------------------------ legs
    def on_legs(self, t, qj, qdj, foot_n, gyro_mean):
        feet = self.kin.feet_in_trunk(qj)
        on = foot_n > FOOT_ON_N
        dt = None if self.t_prev is None else t - self.t_prev
        moved = np.zeros(2)
        if dt and dt > 0 and self.feet_prev is not None:
            w = np.asarray(gyro_mean) - self.bias
            R = quat_to_R(self.q)
            if on.any():
                vf = (feet[on] - self.feet_prev[on]) / dt
                v_b = -(vf + np.cross(w, feet[on]))
                v_leg = np.median(v_b, axis=0) if on.sum() > 2 else v_b.mean(axis=0)
                self.v_w = self.v_w + K_LEG * (R @ v_leg - self.v_w)
                self.z = float(np.median(-(R @ feet[on].T)[2]))
            self.v_b = R.T @ self.v_w
            v_w = self.v_w
            moved = v_w[:2] * dt
            self.p = self.p + moved
            self.p_odo = self.p_odo + moved
            self.sig_xy += 0.03 * float(np.linalg.norm(moved)) + 0.0005 * dt
            self.sig_yaw += 0.02 * abs(float(w[2])) * dt + 0.0005 * dt
            # standing still: every foot loaded, joints and trunk not moving -> the gyro should read zero
            if on.all() and np.abs(qdj).max() < 0.15 and np.linalg.norm(self.v_b) < 0.03:
                self.still_t += dt
            else:
                self.still_t, self.still_g = 0.0, []
            if self.still_t > 0.6 and len(self.still_g) > 100:
                self.bias = 0.8 * self.bias + 0.2 * np.mean(self.still_g[-150:], axis=0)
            if len(self.still_g) > 400:
                self.still_g = self.still_g[-200:]
        self.feet_prev, self.t_prev = feet, t
        self.win.append([t, moved[0], moved[1], 0.0, 0.0])
        self.last["enc"] = t
        self.flags["fall"] = bool(quat_to_R(self.q)[2, 2] < 0.6)
        return on

    # ------------------------------------------------------------ lidar
    def lidar_points_map(self, pts_l, ok, pose=None):
        """Lidar points (its own frame) in the map frame, given a trunk pose (x, y, yaw) or the current one."""
        R_lt = quat_to_R(self.lidar_quat)
        p_t = pts_l[ok] @ R_lt.T + self.lidar_pos                    # trunk frame
        R = quat_to_R(self.q)
        if pose is not None:
            yaw_now = yaw_of_R(R)
            dyaw = pose[2] - yaw_now
            Rz = np.asarray([[math.cos(dyaw), -math.sin(dyaw), 0], [math.sin(dyaw), math.cos(dyaw), 0], [0, 0, 1]])
            R = Rz @ R
            xy = np.asarray(pose[:2])
        else:
            xy = self.p
        p_m = p_t @ R.T
        p_m[:, :2] += xy
        p_m[:, 2] += self.z                                           # height above the floor
        origin = R @ self.lidar_pos
        return p_m, np.asarray([xy[0] + origin[0], xy[1] + origin[1], self.z + origin[2]])

    def on_lidar(self, t, pts_l, ok):
        self.n_sweeps += 1
        self.last["lidar"] = t
        if ok.sum() < 200:
            self.flags["lidar_dropout"] = True
            return
        self.flags["lidar_dropout"] = False
        p_m, origin = self.lidar_points_map(pts_l, ok)
        lo = OBST_Z[0] + OBST_SLOPE * np.hypot(p_m[:, 0] - origin[0], p_m[:, 1] - origin[1])
        obst = p_m[(p_m[:, 2] > lo) & (p_m[:, 2] < OBST_Z[1])]
        floor = p_m[p_m[:, 2] <= OBST_Z[0]]          # between the bands: neither (floor clears the map)
        # 2D, thinned to one point per 5 cm cell
        o2 = obst[:, :2]
        if len(o2):
            _, idx = np.unique(np.floor(o2 / 0.05).astype(np.int64), axis=0, return_index=True)
            o2 = o2[idx]
        yaw = yaw_of_R(quat_to_R(self.q))
        o2m = o2
        dyn = getattr(self, "dynamic", None)
        if dyn and t - dyn[0] < 0.5 and dyn[1] and len(o2):
            keep = np.ones(len(o2), bool)                       # leave out what the robot is moving
            for (cx, cy, r, ux, uy) in dyn[1]:
                px, py = o2[:, 0] - cx, o2[:, 1] - cy
                keep &= ~((px * px + py * py < r * r) & (px * ux + py * uy > 0.0))
            o2m = o2[keep]
            self.n_masked = int((~keep).sum())
        if self.grid.like is not None and len(o2m) > 30:
            best = self._match(o2m, (self.p[0], self.p[1], yaw))
            dx, dy, dyaw, score, base, frac = best
            n_info = frac * min(len(o2m), 400)
            fit = score / max(frac, 1e-6)                    # mean likelihood over the returns the map can check
            g = 0.8
            m_ok = bool(n_info >= 40 and fit > 0.45 and score >= base)
            # the drift odometry can have built up bounds the correction (net over the last second)
            corr = g * np.asarray([dx, dy])
            self.corr_win = [c for c in getattr(self, "corr_win", []) if c[0] > t - 1.0]
            net = float(np.linalg.norm(sum((c[1] for c in self.corr_win), np.zeros(2)) + corr))
            budget = 0.10 + 3.0 * max(0.0, self.sig_xy - 0.03)
            strong = fit >= 0.7 and score - base >= 0.05               # a clear relocalization
            gated = m_ok and net > budget and not strong
            self.match = {"score": round(float(score), 3), "base": round(float(base), 3), "n": len(o2),
                          "info": round(float(frac), 2), "fit": round(float(fit), 3),
                          "ok": m_ok and not gated, "shift": round(float(np.linalg.norm(corr)), 3),
                          "masked": int(len(o2) - len(o2m))}
            if gated:
                self.match["gated"] = round(net, 3)
            if self.match["ok"]:
                self.corr_win.append((t, corr))
                self.p = self.p + g * np.asarray([dx, dy])
                dq = np.asarray([math.cos(g * dyaw / 2), 0, 0, math.sin(g * dyaw / 2)])
                self.q = quat_mul(dq, self.q)
                self.q /= np.linalg.norm(self.q)
                self.sig_xy, self.sig_yaw = 0.03, math.radians(1.0)
                self.win.append([t, 0.0, 0.0, g * dx, g * dy])
                p_m, origin = self.lidar_points_map(pts_l, ok)
                lo = OBST_Z[0] + OBST_SLOPE * np.hypot(p_m[:, 0] - origin[0], p_m[:, 1] - origin[1])
                obst = p_m[(p_m[:, 2] > lo) & (p_m[:, 2] < OBST_Z[1])]
                floor = p_m[p_m[:, 2] <= OBST_Z[0]]          # between the bands: neither (floor clears the map)
        # only map from a pose the match vouches for (or the very first sweeps, which define the map), and only at
        # key poses (moved 0.4 m or turned 20 degrees since the last insert): re-inserting the same walls from the
        # same place every sweep lets small match errors ratchet the map and the pose along together
        key = True
        if os.environ.get("FUSION_KEYFRAME", "1") == "1" and self.key_pose is not None:
            kx, ky, kh = self.key_pose
            key = math.hypot(self.p[0] - kx, self.p[1] - ky) > 0.4 or abs(wrap(yaw_of_R(quat_to_R(self.q)) - kh)) > math.radians(20)
        new_ground = False
        if not self.match.get("ok") and key and self.n_sweeps % 2 == 0 and self.grid.like is not None and len(o2):
            ij = np.floor((o2 + HALF) / RES).astype(np.int64)
            inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.grid.n) & (ij[:, 1] >= 0) & (ij[:, 1] < self.grid.n)
            Lk = self.grid.L[ij[inside, 0], ij[inside, 1]]
            new_ground = inside.sum() > 30 and float(np.mean(np.abs(Lk) > 0.7)) < 0.5
            self.match["new_ground"] = bool(new_ground)
        if new_ground:
            # most returns fall where the map knows nothing: map those cells only, from the pose as estimated
            self.key_pose = (float(self.p[0]), float(self.p[1]), yaw_of_R(quat_to_R(self.q)))
            hits = obst                                   # x, y, z: the map clears by ray height
            frees = floor
            fr = frees[np.linalg.norm(frees[:, :2] - origin[:2], axis=1) < 6.0]
            if len(fr):
                _, idx = np.unique(np.floor(fr[:, :2] / 0.10).astype(np.int64), axis=0, return_index=True)
                fr = fr[idx]
            self.grid.insert(origin, hits[np.linalg.norm(hits[:, :2] - origin[:2], axis=1) < 9.0], fr,
                             only_unknown=True)
            if self.grid.dirty >= 3:
                self.grid.rebuild(self.p)
        elif (self.match.get("ok") and key and self.n_sweeps % 2 == 0) or self.n_sweeps <= 3:
            self.key_pose = (float(self.p[0]), float(self.p[1]), yaw_of_R(quat_to_R(self.q)))
            hits = obst                                   # x, y, z: the map clears by ray height
            frees = floor
            sel = np.linalg.norm(hits[:, :2] - origin[:2], axis=1) < 9.0
            fr = frees[np.linalg.norm(frees[:, :2] - origin[:2], axis=1) < 6.0]
            if len(fr):                                   # floor returns: one per 10 cm cell is plenty for free space
                _, idx = np.unique(np.floor(fr[:, :2] / 0.10).astype(np.int64), axis=0, return_index=True)
                fr = fr[idx]
            self.grid.insert(origin, hits[sel], fr)
            if self.grid.like is None or self.grid.dirty >= 3:
                self.grid.rebuild(self.p)
        self.last_obst = (t, obst)                         # this sweep's obstacle returns (map frame): door watch
        self._check(t)

    def _match(self, pts, guess):
        """Scan matching: a coarse correlative search (whole-cell shifts of +-0.2 m, turns of +-4 degrees) round the
        odometry's guess, then Gauss-Newton on the smooth likelihood field for the sub-cell fit."""
        x0, y0, h0 = guess
        if len(pts) > 400:
            pts = pts[np.random.default_rng(self.n_sweeps).choice(len(pts), 400, replace=False)]
        rel = pts - np.asarray([x0, y0])
        like = self.grid.like
        n = self.grid.n
        flat = like.reshape(-1)
        base = float(self.grid.score(pts).mean())
        # the returns the map can check: on a cell it has seen, or near a wall it knows
        gij = np.floor((pts + HALF) / RES).astype(np.int64)
        gin = (gij[:, 0] >= 0) & (gij[:, 0] < n) & (gij[:, 1] >= 0) & (gij[:, 1] < n)
        inf = np.zeros(len(pts), bool)
        inf[gin] = self.grid.seen[gij[gin, 0], gij[gin, 1]] | (like[gij[gin, 0], gij[gin, 1]] > 0.05)
        frac = float(inf.mean()) if len(pts) else 0.0
        best = (0, 0, 0.0, base)
        sh = np.arange(-4, 5)
        SI, SJ = np.meshgrid(sh, sh, indexing="ij")
        shift = (SI * n + SJ).reshape(-1)                              # whole-cell shifts as flat-index offsets
        prior = 0.002 * (np.abs(SI) + np.abs(SJ)).reshape(-1)          # ties go to the odometry guess
        for da in np.radians(np.arange(-4.0, 4.01, 1.0)):
            c, s = math.cos(da), math.sin(da)
            rp = rel @ np.asarray([[c, s], [-s, c]]) + np.asarray([x0, y0])
            ij = np.floor((rp + HALF) / RES).astype(np.int64)
            ok = (ij[:, 0] >= 5) & (ij[:, 0] < n - 5) & (ij[:, 1] >= 5) & (ij[:, 1] < n - 5)
            lin = ij[ok, 0] * n + ij[ok, 1]
            sc = flat[lin[None, :] + shift[:, None]].sum(axis=1) / len(pts) - prior - 0.001 * abs(math.degrees(da))
            k = int(np.argmax(sc))
            if sc[k] > best[3]:
                best = (int(SI.reshape(-1)[k]), int(SJ.reshape(-1)[k]), float(da), float(sc[k]))
        xi = np.asarray([best[0] * RES, best[1] * RES, best[2]])
        gy, gx = None, None
        for _ in range(6):                                            # Gauss-Newton (Hector-style)
            c, s = math.cos(xi[2]), math.sin(xi[2])
            rp = rel @ np.asarray([[c, s], [-s, c]]) + np.asarray([x0, y0]) + xi[:2]
            u = (rp + HALF) / RES - 0.5
            i0 = np.floor(u).astype(np.int64)
            f = u - i0
            ok = (i0[:, 0] >= 0) & (i0[:, 0] < n - 1) & (i0[:, 1] >= 0) & (i0[:, 1] < n - 1)
            if ok.sum() < 20:
                break
            i0, f, r = i0[ok], f[ok], rel[ok]
            m00 = like[i0[:, 0], i0[:, 1]]
            m10 = like[i0[:, 0] + 1, i0[:, 1]]
            m01 = like[i0[:, 0], i0[:, 1] + 1]
            m11 = like[i0[:, 0] + 1, i0[:, 1] + 1]
            fx, fy = f[:, 0], f[:, 1]
            M = (m00 * (1 - fx) * (1 - fy) + m10 * fx * (1 - fy) + m01 * (1 - fx) * fy + m11 * fx * fy)
            dMx = ((m10 - m00) * (1 - fy) + (m11 - m01) * fy) / RES
            dMy = ((m01 - m00) * (1 - fx) + (m11 - m10) * fx) / RES
            dth_x = -s * r[:, 0] - c * r[:, 1]
            dth_y = c * r[:, 0] - s * r[:, 1]
            J = np.stack([dMx, dMy, dMx * dth_x + dMy * dth_y], 1)
            H = J.T @ J + np.diag([1e-3, 1e-3, 1e-3])
            g = J.T @ (1.0 - M)
            step = np.linalg.solve(H, g)
            step[:2] = np.clip(step[:2], -0.05, 0.05)
            step[2] = float(np.clip(step[2], -0.03, 0.03))
            xi = xi + step
            if np.abs(step).max() < 1e-4:
                break
        score = float(self.grid.score(rel @ np.asarray([[math.cos(xi[2]), math.sin(xi[2])],
                                                       [-math.sin(xi[2]), math.cos(xi[2])]])
                                      + np.asarray([x0, y0]) + xi[:2]).mean())
        if score < best[3]:                                           # the refinement made it worse: keep the cell fit
            xi, score = np.asarray([best[0] * RES, best[1] * RES, best[2]]), best[3]
        return float(xi[0]), float(xi[1]), float(xi[2]), score, base, frac

    def _check(self, t):
        """Legs against lidar over the last second: the legs say the trunk moved, the map says it did not (slip,
        stuck against something), or the other way round (pushed)."""
        self.win = [w for w in self.win if w[0] > t - 1.5]
        if len(self.win) < 10:
            return
        a = np.asarray(self.win)
        legs = np.linalg.norm(a[:, 1:3].sum(0))
        corr = np.linalg.norm(a[:, 3:5].sum(0))
        self.flags["slip"] = bool(self.match.get("ok") and corr > 0.12 and corr > 0.5 * max(legs, 0.05))
        self.flags["lidar_poor"] = bool(self.match.get("ok") is False)

    # ------------------------------------------------------------ outputs
    def pose(self):
        return float(self.p[0]), float(self.p[1]), yaw_of_R(quat_to_R(self.q))

    def odo(self):
        """The odometry-only position (map frame, drifting): differences of it are distance moved."""
        return float(self.p_odo[0]), float(self.p_odo[1])

    def R(self):
        return quat_to_R(self.q)

    def est_for_policy(self, qj, qdj, gyro_mean):
        R = quat_to_R(self.q)
        return R, R @ self.v_b, np.asarray(gyro_mean) - self.bias, qj, qdj

    def camera_pose_map(self):
        """The head camera's position and rotation in the map frame (from the estimate)."""
        R = quat_to_R(self.q)
        pos = R @ self.cam_pos
        Rc = R @ quat_to_R(self.cam_quat)
        return np.asarray([self.p[0] + pos[0], self.p[1] + pos[1], self.z + pos[2]]), Rc
