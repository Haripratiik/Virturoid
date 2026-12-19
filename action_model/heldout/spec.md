# Shared formats for the held-out action test (version 2): the ROOM and the RECORD

Both the method (search, imagination, checks) and the referees use exactly these two formats. Nothing else is shared.

## Frame and units

The robot starts standing still at the origin, facing +x. x is forward, y is to the robot's left, z is up; the floor
is the plane z = 0. Metres, kilograms, seconds. Angles in degrees unless a field says otherwise.

The robot: a four-legged robot whose trunk is a box about 0.34 m long (x), 0.19 to 0.22 m wide (y) and 0.11 m thick
(z). Standing, the trunk's centre is about 0.27 m above the floor (its top about 0.32 m, its bottom about 0.21 m). The
whole robot is about 0.39 to 0.45 m long, 0.25 to 0.28 m wide and 0.36 m tall. Each leg has a hip-side upper leg
and a lower leg ending in a rounded foot. **Only the trunk and the four lower legs touch things**: the upper legs pass
through objects and the floor. The robot's parts are named "trunk", "FL", "FR", "HL", "HR" (front left, front right,
hind left, hind right: each the lower leg with its foot).

## ROOM: a JSON object

```json
{"objects": [ OBJECT, ... ], "pushes": [ PUSH, ... ]}
```

"pushes" is optional (default: none). PUSH = {"t": seconds after the command when it starts, "duration": seconds,
"force": [fx, fy, fz] newtons in the room frame}: that force acts on the trunk's centre for that time, as a bump or a
shove by someone in the room. Several pushes may be listed.

OBJECT fields:
- "name": unique, lowercase letters, digits and "_". Not "floor", "trunk", "FL", "FR", "HL", "HR".
- "shape": "box" | "sphere" | "cylinder" | "capsule". There is no cone: approximate one (for example a cylinder).
- "size": half sizes. box: [hx, hy, hz]; sphere: [radius]; cylinder and capsule: [radius, half_length] (axis along
  the object's own z).
- "pos": [x, y, z] of the object's centre. "yaw": optional, degrees about z (default 0). "pitch" and "roll":
  optional tilts in degrees (default 0), applied after the yaw: positive pitch raises the object's own +x end,
  positive roll raises its own +y side (for example a ramp: a fixed box with a pitch). They are read the same way
  as the angles in the record.
- "fixed": true (default) = attached to the world, never moves. false = free: it slides, rolls and falls under physics
  and needs "mass". Free objects are held still exactly where the room puts them while the robot settles, and are
  released at the command (t = 0); from then on they move freely.
- "mass": kg, for a free or jointed object.
- "visual": true = painted or drawn only: nothing touches it (floor marks, rings, bays). Default false.
- "joint": optional, for an object attached to the world by one joint (a door, a button):
  `{"type": "hinge" | "slide", "axis": [x, y, z], "anchor": [x, y, z], "range": [lo, hi], "stiffness": k,
  "damping": c}`. axis in the room frame. anchor: a point on a hinge's axis (ignored for slide). range: degrees for
  a hinge, metres for a slide. stiffness: a spring pulling the joint back to 0 (N m per radian for a hinge, N per
  metre for a slide). The joint's value starts at 0. Positive hinge angles turn the object counter-clockwise about
  the axis (right-hand rule); positive slide moves it along the axis.
- "friction": optional sliding friction coefficient (default 0.8). "rolling": optional rolling friction in metres
  for free objects (default 0.003 for spheres, 0 otherwise).
- "rgba": optional colour [r, g, b, a] in 0..1.

Free objects touch the floor, the robot and each other. Fixed objects and jointed objects touch the robot and free
objects, not each other.

## RECORD: what one try produced (a Python dict)

Sampled 50 times a second (dt = 0.02). Frame i is time t[i] seconds after the command; the robot was standing still at
the start for 1 s before t = 0. A try ends when its time is up or when the robot fell.

```text
rec["dt"]        0.02
rec["t"]         [t0, t1, ...]  seconds after the command
rec["trunk"]     dict of lists, one value per frame:
                 "x", "y", "z": the trunk's centre (m)
                 "roll", "pitch", "yaw": degrees. pitch: nose up positive. roll: left side up positive.
                                         yaw: heading, left positive, 0 = the start heading.
                 "top", "bottom": the highest and lowest point of the trunk box (m above the floor)
rec["stand_z"]   the trunk centre's height standing still just before the command (about 0.27)
rec["contacts"]  one list per frame of [a, b] pairs touching in that frame (any time within the frame).
                 When the robot is involved, a is the robot part ("trunk", "FL", "FR", "HL", "HR") and b is "floor"
                 or an object name. Pairs of objects are [object, other] with other "floor" or an object name.
rec["feet"]      {"FL": {"x": [...], "y": [...], "z": [...]}, "FR": ..., "HL": ..., "HR": ...}: each foot's
                 lowest point per frame
rec["objects"]   {name: {"x", "y", "z", "roll", "pitch", "yaw": lists per frame (centre and angles as for the
                 trunk), "q": list per frame, only for jointed objects: the joint's value (hinge degrees, slide
                 metres)}} for every object that is not visual
rec["fell"]      True if the robot fell: rolled more than 75 degrees onto its side, pitched more than 80 degrees
                 onto its nose or its tail, turned upside down, or the physics broke down. The try stops at the
                 fall.
rec["room"]      the ROOM this try ran in (with its "pushes", if any)
```
