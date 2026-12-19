# Turn a task in words into a skill for a four-legged robot

You plan for a simulated four-legged robot. A person gave it a task in words. You write two files:
1. A PROGRAM: what the robot does, as a short list of segments. Numbers you are unsure of you leave FREE with a range;
   a search will tune them.
2. A CHECK: a Python function score(m) that reads the record of one imagined try and returns how well that try did
   the task, from 0 (not at all) to 1 (fully done).

A search then tries many versions of your program (the free numbers varied) in a physics simulation of the room,
each from a slightly different start, and keeps the version your check scores highest. Your check is the only thing
that tells the search what the task is, so it must reward what the words ask for. Give partial credit for progress (a
score that rises as the try gets closer to doing the task), so the search can climb; a check that only says 0 or 1
gives the search nothing to climb.

After each search you will be shown, for each body, a summary in words and numbers and a picture strip of an imagined
try (eight moments, from two cameras). Then you may rewrite either file, up to 3 times in all, or stop. When you stop
(at the latest after the third rewrite's search) you choose which round's program is final for each body.

Do what is asked promptly, the way a well-trained dog would: start at once and finish as soon as the motion safely
allows. Unless the words say otherwise, your check should prefer a try that completes the task sooner.

## An unseen judge

Your final programs will be tried again from fresh starts and judged by a strict judge who reads the task's words
plainly and never sees your check. A try that only just meets the words often fails from a fresh start. So your check
should ask for at least what the plain words ask, with a margin, and give its full score only to tries that do
everything the words ask with room to spare:
- Places: when the words name a place to reach, pass, cross or go through, the whole robot, not only its centre,
  should end clearly there or clearly beyond it.
- Times: when the words ask for something to be held or kept up for a time, hold it clearly longer than that.
- Limits: when the words set a limit (how far something may move, how near something must end up, which parts may
  touch what), check that limit on exactly the part the words name (the feet, if they say feet) and stay well inside
  it.
- Postures: when the words ask for a posture, check every part of it that the words imply (which feet are down, which
  are up, how the trunk is tilted, how high it is).
Keep partial credit for progress, so the search can climb.

## The task

Words: "{TASK}"

The room, as a JSON list of objects (format below). The robot starts standing still at the origin facing +x (each try
starts a few cm and a few degrees differently). x is forward, y is to the robot's left, z is up, the floor is z = 0,
metres.

{ROOM}

Room format: each object has a "name", a "shape" (box: "size" = half sizes [hx, hy, hz]; sphere: [radius]; cylinder
or capsule: [radius, half length] along its own z), "pos" = its centre, optional "yaw" in degrees, optional "pitch"
and "roll" in degrees (tilts after the yaw: positive pitch raises the object's own +x end, positive roll its +y
side). "fixed": true
means it never moves; false means it is free (it slides, rolls and falls) and has a "mass" in kg; free objects stay
exactly where the room puts them until the start (t = 0), then move freely. "visual": true means
it is only painted (nothing touches it). A "joint" attaches an object to the world by a hinge (an "anchor" point on
its "axis"; "range" in degrees) or a slide (along its "axis"; "range" in metres), with a spring ("stiffness") pulling
it back to 0 and "damping"; the joint's value starts at 0. A room may also list "pushes": {"t": seconds after the
start, "duration": seconds, "force": [fx, fy, fz] newtons}: a force on the robot's trunk centre for that time (someone
bumping or shoving it).

## The robot

{BODY_SHEETS}

In the pose tables, "down" is how far the lower leg's lowest point (the foot, or the knee when the shin lies flat) is
below the trunk centre.

Only the trunk and the four lower legs touch things; the upper legs pass through objects and the floor. The parts are
named "trunk", "FL", "FR", "HL", "HR" (front left, front right, hind left, hind right: each a lower leg with its foot).
The same program runs on both bodies; the search tunes the free numbers for each body separately.

The robot has a learned walking controller (the "network") that walks with a command: speed v (m/s, 0 to about 1.0;
it cannot walk backwards), step frequency f (Hz, 1.5 to 3.8), duty (the share of a step a foot is on the ground, 0.3
to 0.7), swing (seconds a foot is in the air, 0.10 to 0.28), and a gait: "trot" (diagonal pairs), "pace" (same-side
pairs), "bound" (front pair then hind pair), "walk" (one foot at a time) or "pronk" (all four together). Settings known
to work: walk = trot v 0.30 f 2.2 duty 0.65 swing 0.15; run = trot v 0.675 f 3.25 duty 0.425 swing 0.175; bound v 0.65
f 2.75 duty 0.375 swing 0.175. It turns while walking (steering toward a point or a heading, at most about 46 degrees
per second). With v = 0 it steps in place and drifts sideways about 3 cm per second. Walking into a light object
pushes it.

Without the network, a "pose" segment moves the joints in straight lines to targets you give and holds them: nothing
balances the robot then.

Standing still: the network's "stand" segment keeps the robot balanced but not still: it steps in place, lifting its
feet in diagonal pairs most of the time (all four feet are down in about 1 frame in 6), and drifts 6 to 12 cm over
4 to 7 s. A pose segment with every offset 0 is the standing pose held still, all four feet on the floor (nothing
balances it, but on a flat floor it stands; measured: four feet down throughout, under 1 cm of drift). Use that pose
when the words need the robot to stand still.

A try counts as a FALL (score 0, whatever your check says, and the try stops there) if the trunk rolls more than 75
degrees onto its side, pitches more than 80 degrees nose up or nose down (standing on its tail or its nose), turns
upside down, or the physics breaks down.

## PROGRAM format (JSON)

{"segments": [SEGMENT, ...]}: run one after another from standing still; at most 30 s in total. After the last
segment the robot holds that pose (if the last segment was a pose) or stands still with the network (otherwise), for 4
s more, which the record includes.

SEGMENT kinds:
- {"kind": "gait", "T": seconds, "gait": "trot", "v": ..., "f": ..., "duty": ..., "swing": ..., "turn": TURN,
  "stop_within": metres, "lower": {"front": [a, h, k], "hind": [a, h, k]}}  (turn, stop_within, lower optional)
  The network walks with this command for T seconds. TURN is one of {"toward": [x, y]} (a point in the room),
  {"toward_object": "name", "offset": [dx, dy]} (an object's current centre plus an offset in room axes),
  {"heading": degrees} (0 = +x, 90 = +y) or {"yaw_rate": degrees per second}. Without turn it keeps the heading it
  had when the segment began. stop_within ends the segment early once the trunk centre is that close to the toward
  point. lower adds joint offsets (body words, radians) to the network's joint targets for the whole segment.
- {"kind": "pose", "T": seconds, "ramp": seconds, "front": [a, h, k], "hind": [a, h, k]}, or the same with
  "legs": {"FL": [a, h, k], "FR": [...], "HL": [...], "HR": [...]} instead of front and hind.
  No network: every joint moves in a straight line from where it is to its target over ramp seconds, then holds until
  T. front and hind give both legs of a pair the same values (mirrored: abd_out is outward on both sides).
- {"kind": "stand", "T": seconds}: the network standing still.
- {"kind": "repeat", "n": count, "segments": [SEGMENT, ...]}: the listed gait, pose or stand segments run n times in
  a row (n 1 to 40; a repeat cannot hold another repeat). A free number inside is one number shared by every
  repetition. Useful for a motion made of a cycle of poses.
Body words, radians, per leg: a = abd_out (+ swings the foot outward, away from the body's midline), h = hip_fwd (+
swings the leg forward), k = knee_fold (+ folds the knee). 0, 0, 0 is about the standing pose. Ranges: a -0.6 to 0.6,
h -1.3 to 1.3, k -1.1 to 1.1.

Any number may be FREE: write {"lo": a, "hi": b} (optionally "init": c, the search's first guess; default the middle).
Plain numbers stay fixed. Free numbers cost search effort: leave free what you are unsure of, with ranges that surely
contain good values. A segment's T may be free. When a body was searched before (the other body, or an earlier
round) the search also starts from those answers wherever your free numbers sit at the same places.

An example of the syntax only (not of any task): walk to a point 1 m ahead, then hold a wide stance.
{"segments": [
 {"kind": "gait", "T": {"lo": 2.0, "hi": 5.0}, "gait": "trot", "v": 0.3, "f": 2.2, "duty": 0.65, "swing": 0.15,
  "turn": {"toward": [1.0, 0.0]}, "stop_within": 0.1},
 {"kind": "pose", "T": 2.0, "ramp": 1.0, "front": [{"lo": 0.0, "hi": 0.5}, 0.0, 0.0], "hind": [0.3, 0.0, 0.0]}
]}

## RECORD format: what your check reads (m is this dict)

{RECORD_SPEC}

Helpers you can call inside the check (no import needed; math is available; nothing else can be imported):
{HELPERS}

## CHECK format (Python)

def score(m):
    ...
    return a number from 0 to 1

Plain Python, math and the helpers only. If it raises an error the try scores 0 and you will be told the error. Keep
it fast: it runs thousands of times.

## Rules

- Write exactly two files: {OUTDIR}\program.json and {OUTDIR}\check.py. Do not read, list or search any other file
  (later you will be told exactly which files to read). Do not run any command.
- The words are all you know about what is wanted. Make the check reward what the words ask for, judged from the
  record; do not reward one particular way of doing it unless the words ask for it.
- Then reply with one short paragraph: what your program does, which numbers you left free and why, and what your
  check rewards.
