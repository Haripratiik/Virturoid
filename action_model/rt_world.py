"""The live runtime's world. One body on the locked action network (z) in a room (rt_scene), carrying the
sensors a real legged robot carries, each with its own noise:
  IMU (gyro and accelerometer, with a drifting gyro bias), joint encoders, foot contact (force) sensors, touch
  sensors on the trunk's four sides, a 16-beam 360-degree lidar, and a head camera giving colour and depth.
The robot is never given its pose, the map or object labels. The truth (pose, contacts by object, door angles) is
kept apart, for judging and for drawing only."""
import math
import os

import mujoco
import numpy as np

import commands as D
import eval_policy as E
import rt_scene as S
from legs_core import ACLIP, ASCALE, DECIM, DT_CTRL, G, body_consts, leg_phases, mj_model, observe, pd_torque

NET = os.environ.get("RT_NET") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets", "z.npz")
class _Tasks(dict):
    def __missing__(self, k):
        if isinstance(k, str) and k.startswith("dev:"):
            _, room, x, y, yaw = k.split(":")
            return {"room": room, "start": (float(x), float(y), float(yaw)), "push": {"door"},
                    "words": "(mechanics test: scripted sub-goals)", "max_s": 400.0}
        raise KeyError(k)


TASKS = _Tasks({
    "door_left": {"room": "door_room", "start": (1.2, 1.2, 180.0), "push": {"door"},
                  "words": "Walk to the door, open it, and walk left outside the room: end in the hallway outside, "
                           "with your centre at least 1.25 m to the left of the doorway's middle (left as you walk "
                           "out).", "max_s": 150.0},
    "find_box": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                 "words": "Find the orange box and stop next to it: end with your centre within 0.75 m of its centre.", "max_s": 240.0},
    # the ladder (simple to complex) around the two tasks above
    "door_walk": {"room": "door_room", "start": (1.2, 1.2, 180.0), "push": set(),
                  "words": "Walk to the door and stop in front of it, inside the room, without opening it: end with "
                           "your centre within 1 m of the middle of the doorway.", "max_s": 90.0},
    "find_blue": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                  "words": "Find the blue box on the floor and stop next to it: end with your centre within 0.75 m of its centre.",
                  "max_s": 180.0},
    "two_boxes": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                  "words": "Go to the blue box on the floor, then to the orange box, and stop next to the orange box. "
                           "A visit counts when your centre comes within 0.75 m of the box's centre; end with your centre within 0.75 m of the orange box's centre.",
                  "max_s": 300.0},
    "box_and_back": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                     "words": "Go to the orange box, then go back to where you started. The visit counts when "
                              "your centre comes within 0.75 m of the box's centre; end with your centre within 0.75 m of your start point.", "max_s": 300.0},
    "three_stops": {"room": "warehouse", "start": (1.0, 1.0, 0.0), "push": set(),
                    "words": "Go to the grey box on the floor, then to the orange box, then come back to where you "
                             "started. A visit counts when your centre comes within 0.75 m of the box's centre; end with your centre within 0.75 m of your start point.",
                    "max_s": 420.0},
    # the yard: trenches across the room (rt_scene.TRENCHES), crossed only with a skill the robot makes
    "yard_green": {"room": "yard", "start": (1.0, 3.0, 0.0), "push": set(),
                   "words": "Cross the narrow trench ahead and stop next to the green box beyond it: end with your "
                            "centre within 0.75 m of its centre.", "max_s": 360.0},
    "yard_green_back": {"room": "yard", "start": (1.0, 3.0, 0.0), "push": set(),
                        "words": "Go to the green box beyond the narrow trench, then come back to where you started. "
                                 "The visit counts when your centre comes within 0.75 m of the box's centre; end with "
                                 "your centre within 0.75 m of your start point.", "max_s": 480.0},
    "yard_orange": {"room": "yard", "start": (1.0, 3.0, 0.0), "push": set(),
                    "words": "Go to the orange box beyond both trenches and stop next to it: end with your centre "
                             "within 0.75 m of its centre.", "max_s": 480.0},
    # the ledge room: a raised floor across the room (rt_scene.LEDGES), 7 cm up at x = 4.6 m
    "ledge_box": {"room": "ledge", "start": (1.0, 3.0, 0.0), "push": set(),
                  "words": "Go up onto the raised floor ahead and stop next to the orange box on it: end with your "
                           "centre within 0.75 m of its centre.", "max_s": 360.0},
    "ledge_back": {"room": "ledge", "start": (1.0, 3.0, 0.0), "push": set(),
                   "words": "Go to the green box up on the raised floor, then come back down to where you started. "
                            "The visit counts when your centre comes within 0.75 m of the box's centre; end with your "
                            "centre within 0.75 m of your start point.", "max_s": 480.0},
    "ledge_recall": {"room": "ledge", "start": (1.0, 3.0, 0.0), "push": set(),
                     "words": "Go to the orange box up on the raised floor, then come back down to the blue box on "
                              "the start side and stop next to it. The visit counts when your centre comes within "
                              "0.75 m of the box's centre; end with your centre within 0.75 m of the blue box's "
                              "centre.", "max_s": 600.0},
    "yard_recall": {"room": "yard", "start": (1.0, 3.0, 0.0), "push": set(),
                    "words": "Go to the orange box beyond both trenches, then come back to the blue box on the start "
                             "side and stop next to it. The visit counts when your centre comes within 0.75 m of the "
                             "box's centre; end with your centre within 0.75 m of the blue box's centre.",
                    "max_s": 600.0},
    # tours: longer routes in the rooms above (memory, and one skill used again and again)
    "ledge_tour": {"room": "ledge", "start": (1.0, 3.0, 0.0), "push": set(),
                   "words": "Go to the green box up on the raised floor, then down to the blue box on the floor where "
                            "you started, then up again to the orange box, then come back down to where you started. "
                            "A visit counts when your centre comes within 0.75 m of the box's centre; end with your "
                            "centre within 0.75 m of your start point.", "max_s": 900.0},
    "yard_tour": {"room": "yard", "start": (1.0, 3.0, 0.0), "push": set(),
                  "words": "Go to the green box beyond the narrow trench, then to the orange box beyond the second "
                           "trench, then back to the green box, then come back to where you started. A visit counts "
                           "when your centre comes within 0.75 m of the box's centre; end with your centre within "
                           "0.75 m of your start point.", "max_s": 900.0},
    # the terrace: a 7 cm step up, then a trench on the raised floor with a way round at one end (rt_scene.TERRACE)
    "terrace_blue": {"room": "terrace", "start": (1.0, 3.0, 0.0), "push": set(),
                     "words": "There are two blue boxes. Go to the blue box up on the raised floor, then come back to "
                              "the blue box on the floor where you started and stop next to it. The visit counts when "
                              "your centre comes within 0.75 m of the box's centre; end with your centre within 0.75 m "
                              "of that second blue box's centre.", "max_s": 720.0},
    "terrace_tour": {"room": "terrace", "start": (1.0, 3.0, 0.0), "push": set(),
                     "words": "Go to the green box, then to the blue box on the raised floor, then come back to where "
                              "you started. A visit counts when your centre comes within 0.75 m of the box's centre; "
                              "end with your centre within 0.75 m of your start point.", "max_s": 720.0},
})
CAM_W, CAM_H, CAM_FOVY, CAM_PITCH = 512, 384, 62.0, math.radians(12.0)
LIDAR_EL = np.radians(np.arange(-15.0, 15.1, 2.0))     # 16 beams, -15 to +15 degrees
LIDAR_AZ = np.radians(np.arange(0.0, 360.0, 1.0))      # 1 degree
LIDAR_MIN, LIDAR_MAX = 0.15, 10.0
SKILL = {"walk": ("trot", D.TROT), "run": ("trot", D.RUN)}


class World:
    def __init__(self, seed, task, net=NET, noise_seed=0, est_obs=False):
        self.seed, self.task = seed, task
        T = TASKS[task]
        xml, p, c, q0, z_st = E.body(seed)
        self.p, self.c, self.q0, self.z_st = p, c, np.asarray(q0, float), float(z_st)
        self.s_scale = math.sqrt(G * self.z_st)
        hx, hz = float(p["hx"]), float(p["hz"])
        sens = (f'<camera name="ego" pos="{hx + 0.005:.4f} 0 {2 * hz + 0.012:.4f}" '
                f'xyaxes="0 -1 0 {math.sin(CAM_PITCH):.5f} 0 {math.cos(CAM_PITCH):.5f}" fovy="{CAM_FOVY}"/>'
                f'<site name="imu" pos="0 0 {hz:.4f}" size="0.01"/>'
                f'<site name="lidar" pos="{0.3 * hx:.4f} 0 {2 * hz + 0.045:.4f}" size="0.01"/>')
        for zone, (px, py, sx, sy) in {"front": (hx, 0, 0.012, 0.9 * float(p["hy"])),
                                       "back": (-hx, 0, 0.012, 0.9 * float(p["hy"])),
                                       "left": (0, float(p["hy"]), 0.9 * hx, 0.012),
                                       "right": (0, -float(p["hy"]), 0.9 * hx, 0.012)}.items():
            sens += f'<site name="touch_{zone}" type="box" pos="{px:.4f} {py:.4f} {hz:.4f}" size="{sx:.4f} {sy:.4f} {hz * 1.05:.4f}" rgba="0 0 0 0"/>'
        tag = '<freejoint name="torso_free"/>'
        assert xml.count(tag) == 1
        xml = xml.replace(tag, tag + sens)
        sensors = ('<sensor><gyro name="gyro" site="imu"/><accelerometer name="acc" site="imu"/>'
                   + "".join(f'<touch name="touch_{z}" site="touch_{z}"/>' for z in ("front", "back", "left", "right"))
                   + "</sensor>")
        assert xml.count("</mujoco>") == 1
        xml = xml.replace("</mujoco>", sensors + "\n</mujoco>")
        xml, self.names, self.door_names = S.scene_xml(xml, self.q0, T["room"], T["start"])
        self.low = float(S.EXTRA.get(T["room"], {}).get("low", 0.0))   # a floor this far under the start's
        m = self.m = mj_model(xml)
        self.scene_geom = {}
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            b = int(m.geom_bodyid[g])
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if nm.startswith("scene_"):
                m.geom_contype[g], m.geom_conaffinity[g] = 1, 2      # the floor's bits (see scene-walls memory)
                self.scene_geom[g] = nm[6:]
            elif nm.startswith("deco_"):
                m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
            elif nm.startswith("floor_"):
                m.geom_contype[g], m.geom_conaffinity[g] = 1, 2      # walked on, not 'touched'
            elif b != 0 and not bname.startswith("scene_door_"):
                m.geom_group[g] = 1                                  # the robot: not seen by its own lidar
        m.vis.map.znear = 0.02 / max(1e-6, float(m.stat.extent))
        for i in range(m.ngeom):                                     # the floor drawn wide (physics untouched)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
                grow = 60.0 / max(1e-6, float(m.geom_size[i][0]))
                m.geom_size[i][:2] *= grow
                if m.geom_matid[i] >= 0 and not m.mat_texuniform[m.geom_matid[i]]:
                    m.mat_texrepeat[m.geom_matid[i]] *= grow
        self.lit = [j for j in range(m.nlight) if m.light_bodyid[j] == 0]
        self.light0 = m.light_pos.copy()
        self.door_adr = {n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"scene_hinge_{n}")])
                         for n in self.door_names}
        self.cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "ego")
        self.site_lidar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "lidar")
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.sadr = {n: (int(m.sensor_adr[i]), int(m.sensor_dim[i]))
                     for i, n in ((i, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i)) for i in range(m.nsensor))}
        # the feet by name in THIS model: the room's static pieces belong to the world body, so they come before
        # the robot's geoms and every robot geom id differs from the body-only model's
        self.feet = np.asarray(body_consts(m, p)["feet"])
        self.pol = D.pol(net)
        self.NQ_R, self.NV_R = 7 + m.nu, 6 + m.nu
        self.est_obs = est_obs
        self.rng = np.random.default_rng(1000003 * seed + noise_seed)
        self.gyro_bias = self.rng.normal(0, 0.003, 3)                # rad/s; walks while the robot runs
        self.acc_bias = self.rng.normal(0, 0.05, 3)
        self.ren = None
        self.on_substep = None                    # f(world) after every physics step, for recorders; None: off
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        m = self.m
        d = self.d = mujoco.MjData(m)
        d.qpos[:] = 0.0
        d.qpos[:len(self.q0)] = self.q0
        mujoco.mj_forward(m, d)
        self.a_prev, self.phase, self.t = np.zeros(12), 0.0, 0.0
        self.a_stand = np.asarray(self.q0[7:self.NQ_R], float) / ASCALE      # the standing pose as an action
        self.imu_buf = []                                            # (t, gyro, acc) at the physics rate
        self.touch_by = {}                                           # truth: seconds of contact per scene object
        self.door_max = {k: 0.0 for k in self.door_adr}
        self.fell = False
        self.cmd = None

    def step(self, cmd, est=None, stand=0.0, resid=None):
        """One control step (50 Hz): the network reads the observation and sets joint targets; PD holds them for
        DECIM physics steps. est = the state estimator's (R, v_world, gyro, q_joints, qd_joints) when the network
        reads estimates (est_obs) instead of the simulator's true trunk state. stand (0..1) blends the joint targets
        toward the standing pose: the robot's stand mode (all four feet planted, PD holds the pose), as a real
        legged robot stands while it waits instead of stepping in place."""
        m, d = self.m, self.d
        cmd_t = E.fit_cmd(self.pol, cmd)
        self.cmd = cmd_t
        phi = leg_phases(np, np.asarray([self.phase]), cmd_t[None])
        if est is not None and self.est_obs:
            R, v_w, w_b, qj, qdj = est
            qpos = np.concatenate([d.qpos[:7], qj])[None]
            qvel = np.concatenate([v_w, w_b, qdj])[None]
            R = np.asarray(R, float).reshape(1, 3, 3)
        else:
            R = d.xmat[self.torso].reshape(1, 3, 3)
            qpos, qvel = d.qpos[None, :self.NQ_R], d.qvel[None, :self.NV_R]
        obs = observe(np, R, qpos, qvel, self.a_prev[None], phi, cmd_t[None], self.c["desc"][None],
                      np.asarray([self.s_scale]))
        a = E.act(self.pol, obs[0])
        if resid is not None:                    # a running skill's own joint motion (skill_motion.with_resid)
            a = np.clip(a + resid, -ACLIP, ACLIP)
        if stand > 0.0:
            a = (1.0 - stand) * a + stand * self.a_stand
        self.a_prev = a
        self.phase = (self.phase + float(cmd_t[1]) * DT_CTRL) % 1.0
        dt = float(m.opt.timestep)
        ga, aa = self.sadr["gyro"][0], self.sadr["acc"][0]
        for _ in range(DECIM):
            d.ctrl[:] = pd_torque(np, a, d.qpos[7:self.NQ_R], d.qvel[6:self.NV_R], self.c["kp"], self.c["kd"],
                                  self.c["tau"])
            mujoco.mj_step(m, d)
            self.t += dt
            self.gyro_bias += self.rng.normal(0, 2e-4 * math.sqrt(dt), 3)
            gyro = d.sensordata[ga:ga + 3] + self.gyro_bias + self.rng.normal(0, 0.01, 3)
            acc = d.sensordata[aa:aa + 3] + self.acc_bias + self.rng.normal(0, 0.05, 3)
            self.imu_buf.append((self.t, gyro.copy(), acc.copy()))
            hit = set()
            for i in range(d.ncon):
                g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
                for ga_, gb_ in ((g1, g2), (g2, g1)):
                    if ga_ in self.scene_geom and gb_ not in self.scene_geom and int(m.geom_bodyid[gb_]) != 0:
                        hit.add(self.scene_geom[ga_])
            for nm in hit:
                self.touch_by[nm] = self.touch_by.get(nm, 0.0) + dt
            for k, adr in self.door_adr.items():
                self.door_max[k] = max(self.door_max[k], float(d.qpos[adr]))
            if self.on_substep is not None:      # a recorder's hook after every physics step (substep patch)
                self.on_substep(self)
        up = 1.0 - 2.0 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        if up < 0.4 or d.qpos[2] < 0.45 * self.z_st - self.low:
            self.fell = True

    # ------------------------------------------------------------ sensors (what the robot gets)
    def imu(self):
        """IMU samples since the last call: (t, gyro rad/s in the trunk frame, accelerometer m/s^2)."""
        out, self.imu_buf = self.imu_buf, []
        return out

    def encoders(self):
        d = self.d
        q = d.qpos[7:self.NQ_R] + self.rng.normal(0, 5e-4, 12)
        qd = d.qvel[6:self.NV_R] + self.rng.normal(0, 0.02, 12)
        return q, qd

    def foot_contacts(self):
        """Per foot (fl, fr, hl, hr): the normal force (N) its force sensor reads, from every contact on that foot."""
        m, d = self.m, self.d
        f = np.zeros(4)
        fr = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            for k, g in enumerate(self.feet):
                if con.geom1 == g or con.geom2 == g:
                    mujoco.mj_contactForce(m, d, i, fr)
                    f[k] += abs(fr[0])
        return f * (1 + self.rng.normal(0, 0.05, 4)) + self.rng.normal(0, 0.3, 4)

    def touch(self):
        """Force (N) on each side of the trunk (front, back, left, right), from the touch sensors there."""
        d = self.d
        return {z: float(d.sensordata[self.sadr[f"touch_{z}"][0]]) for z in ("front", "back", "left", "right")}

    def lidar(self):
        """One sweep: (points in the lidar's own frame (N, 3), valid mask). The lidar turns with the trunk."""
        m, d = self.m, self.d
        el, az = np.meshgrid(LIDAR_EL, LIDAR_AZ, indexing="ij")
        dirs_l = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).reshape(-1, 3)
        R = d.site_xmat[self.site_lidar].reshape(3, 3)
        dirs_w = dirs_l @ R.T
        n = len(dirs_w)
        geomid = np.full(n, -1, np.int32)
        dist = np.zeros(n)
        pnt = d.site_xpos[self.site_lidar].copy()
        grp = np.asarray([1, 0, 1, 0, 0, 0], np.uint8)               # the room and its detail; not the robot
        mujoco.mj_multiRay(m, d, pnt, dirs_w.reshape(-1), grp, 1, self.torso, geomid, dist, None, n, LIDAR_MAX)
        ok = (geomid >= 0) & (dist > LIDAR_MIN) & (dist < LIDAR_MAX)
        r = dist + self.rng.normal(0, 0.015, n)
        ok &= self.rng.random(n) > 0.02                              # dropped returns
        return dirs_l * r[:, None], ok

    def lidar_pose_in_trunk(self):
        """Where the lidar sits on the trunk (fixed, known from the robot's design)."""
        m = self.m
        return m.site_pos[self.site_lidar].copy(), m.site_quat[self.site_lidar].copy()

    def camera(self, depth=True, seg=False):
        """Colour (H, W, 3) uint8 and depth (H, W) metres, with noise; seg only for building training labels."""
        if self.ren is None:
            self.ren = mujoco.Renderer(self.m, CAM_H, CAM_W)
        d = self.d
        for j in self.lit:
            self.m.light_pos[j][:2] = self.light0[j][:2] + d.qpos[:2]
        self.ren.update_scene(d, camera=self.cam)
        rgb = self.ren.render().copy()
        out = {"rgb": rgb, "t": self.t}
        if depth:
            self.ren.enable_depth_rendering()
            self.ren.update_scene(d, camera=self.cam)
            dep = np.asarray(self.ren.render(), np.float32).copy()
            self.ren.disable_depth_rendering()
            dep += self.rng.standard_normal(dep.shape, dtype=np.float32) * (0.002 + 0.002 * dep * dep)
            dep[(dep > 12.0) | (self.rng.random(dep.shape, dtype=np.float32) < 0.01)] = 0.0   # no return: 0
            out["depth"] = dep
        if seg:
            self.ren.enable_segmentation_rendering()
            self.ren.update_scene(d, camera=self.cam)
            out["seg"] = np.asarray(self.ren.render()).copy()
            self.ren.disable_segmentation_rendering()
        return out

    def depth(self):
        """A depth frame only (one render pass, the same noise as camera()): the terrain map's frames."""
        if self.ren is None:
            self.ren = mujoco.Renderer(self.m, CAM_H, CAM_W)
        for j in self.lit:
            self.m.light_pos[j][:2] = self.light0[j][:2] + self.d.qpos[:2]
        self.ren.enable_depth_rendering()
        self.ren.update_scene(self.d, camera=self.cam)
        dep = np.asarray(self.ren.render(), np.float32).copy()
        self.ren.disable_depth_rendering()
        dep += self.rng.standard_normal(dep.shape, dtype=np.float32) * (0.002 + 0.002 * dep * dep)
        dep[(dep > 12.0) | (self.rng.random(dep.shape, dtype=np.float32) < 0.01)] = 0.0
        return dep

    def camera_intrinsics(self):
        f = 0.5 * CAM_H / math.tan(math.radians(CAM_FOVY) / 2)
        return f, CAM_W / 2, CAM_H / 2

    def camera_pose_in_trunk(self):
        m = self.m
        return m.cam_pos[self.cam].copy(), m.cam_quat[self.cam].copy()

    # ------------------------------------------------------------ truth (judge and drawing only)
    def true_pose(self):
        """(x, y, yaw) in the room frame."""
        d = self.d
        q0 = self.q0
        h0 = math.atan2(2 * (q0[3] * q0[6] + q0[4] * q0[5]), 1 - 2 * (q0[5] ** 2 + q0[6] ** 2))
        dx, dy = d.qpos[0] - q0[0], d.qpos[1] - q0[1]
        px, py = math.cos(-h0) * dx - math.sin(-h0) * dy, math.sin(-h0) * dx + math.cos(-h0) * dy
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - h0
        sx, sy, syaw = TASKS[self.task]["start"]
        a = math.radians(syaw)
        return (sx + math.cos(a) * px - math.sin(a) * py, sy + math.sin(a) * px + math.cos(a) * py,
                (yaw + a + math.pi) % (2 * math.pi) - math.pi)

    def door_deg(self):
        return {k: math.degrees(float(self.d.qpos[a])) for k, a in self.door_adr.items()}


def command_full(gait, v, f, duty, swing, yaw):
    """Any point of the action layer's command space: a gait's footfall offsets, its knobs, speed and yaw rate."""
    return E.make_cmd(gait, v, f, duty, swing, yaw=yaw)


def command(skill, v, yaw):
    """The action layer's 13-number command: a gait's knobs, the speed (command units), the yaw rate (rad/s)."""
    gait, kn = SKILL[skill]
    return E.make_cmd(gait, v, kn["f"], kn["duty"], kn["swing"], yaw=yaw)
