# What changed recently

Each entry says what was wrong, what it is now, and what was measured. Most of it was measured on descriptions of real
robots from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). None of it was measured on a
physical robot.

- [The action model](#the-action-model)
- [Walking, and how it is judged](#walking-and-how-it-is-judged)
- [Your robot in, your robot out](#your-robot-in-your-robot-out)
- [Bodies, parts and scenes](#bodies-parts-and-scenes)
- [Using it](#using-it)

## The action model

**A second half.** The [action model](../action_model/README.md) is new: a network that drives bodies it never trained on, a
command space where motions add, a live runtime on the robot's own sensors with a language model on top, and 24
held-out sentences that say how far it generalizes. Its numbers are in its own README and its own results folder.

**Walk and run can be told apart.** The skill library still serves both with one policy scored by forward speed.
Rollouts now report how long and how often the body leaves the ground, and
[`task_verdicts.py`](../src/virturoid/services/task_verdicts.py) names the task from that timing, so a run that is
really a walk gets called a walk. Arms have judges of the same kind:
[`arm_tasks.py`](../src/virturoid/services/arm_tasks.py) decides from physics whether a humanoid reached, waved, clapped
or folded a cloth.

## Walking, and how it is judged

**The fit tunes the controller that ships.** The per-body fit used to tune a crawl law the export never ran: it
let joint targets run up to 1 rad past the joint's range and recomputed them every physics step, where the
shipped controller clamps to the range and updates at 50 Hz. Every fit, verify and walk verdict now runs the
shipped controller (only goal steering keeps the old law, because the shipped controller has no steering input).
It costs walks. On a 32-body corpus, 19 bodies walk under the shipped controller against 24 under the old law,
and none walks only under the shipped one. Of the five lost (a deer, fox, giraffe, horse and small four-legged
robot), the three checked, the deer, fox and giraffe, fail at every control rate once their targets are clamped
to the joint range, so those walks could not have shipped. On the 19 that walk under both, the shipped walk is
slower: median 2.77 m against 4.72 m in 12 s. Fitted with it, a freshly composed offline dog, cat and horse
reach credible walks of 5.2, 6.5 and 1.9 m.

**The gait lifts the foot it means to lift.** The crawl gait added the same knee offset during swing on every
body, and on every anatomy-compiled walker and every Menagerie quadruped tried, that pressed the foot into the
floor instead of lifting it. Each leg's lift direction is now measured, as its stride direction already was.
Measured under the earlier crawl law, the product's search on the native Go2 went from 2.4 m to between 5.9 and
19.1 m over three seeds, and the design schema's hexapod from 2.5 m backwards to walking forwards.

**The walk verdict got harder to satisfy.** A robot travelling in a closed circle used to score CREDIBLE
WALK. Verdicts now require sustained heading and net-over-path straightness, so circling and milling are
named as what they are. A genuine 60° turn still passes.

**A robot that flips over has fallen.** A body upside down for 32% of its run read LURCHES and counted as
surviving: survival was judged by trunk height, and roll read at gimbal lock. Tilting past 90° is now a fall by
flip-over in every rollout path.

**Distance now means distance in the direction you asked for.** A signed-versus-unsigned comparison had
crept into four decision sites, so a robot travelling backward could out-score one travelling forward, and
in one of them it was actively doing so, then banking the result as an improvement. Fixed at every site, with
the tests that certified the old behaviour rewritten to fail on it.

## Your robot in, your robot out

**A URDF imports as the robot it describes.** URDF cannot say that a base is free, and it has no resting pose. Of the nine
quadruped URDFs Unitree publishes, six were refused, over a macro inside a comment, a licence header or a lidar declared at
1e-15 kg. The other three came in as robot arms bolted to a table, without the mass of their trunk: a Go2 declaring 16.1 kg
weighed 9.0. All nine now import free to move, within 8% of the declared mass, standing with their legs bent inside
their own joint limits.

**Your controller is measured at its own numbers.** It used to be clamped into the search's bounds first, so a controller
running at 3.45 Hz was run at 3.2 Hz and the result was reported as yours.

**Your robot arrives as your robot.** Ingesting a Unitree Go2 preserves its mass to three decimals
(15.206 kg, `delta_kg 0.0`), its torque limits read from all three places MJCF can declare them, its own
meshes, and its link placement verified against the source model, with a worst error across the corpus of 0.000017 m,
385× under budget. Closed kinematic loops carry the source's own solver reference, and coupled joints are
emitted as native URDF `<mimic>` (24 of 24 across the corpus, validated by driving the joint the written file
names and requiring it to reproduce what MuJoCo actually solves).

**A robot that cannot be simulated cannot produce numbers.** Every import is compiled, settled and excited
inside its own declared limits before anything downstream runs. Sweeping all 63 Menagerie packages found four
multi-root models whose editable twin was silently broken, and three of them had been reporting success.

**Training now reaches the robot.** Previously a trained controller was computed and discarded, and the
product then re-measured the untrained one. Every training door (`train_held`, `train_reward`, `learn_gait`,
`adapt_gait`, `apply_gait`, `adopt_control_script`) now lands its result, gated on the run's own un-gameable
verdict, disclosed when it declines, and undoable. A job that produced nothing reports `no_output` rather than
`succeeded`. `train_held` runs the build path's own per-body fit, judged over the same 6000 steps a walk is
judged at: through MCP, one `train_held` call leaves an ingested Go2 carrying a credible walk of +15.9 m, found
in 29 rollouts and about a minute, where the default gait crouches it. The old door
judged every candidate over 600 steps, which can certify only a walk faster than 0.25 m/s, and found none at
8 or 96 evaluations.

**An exported package runs the robot that was verified.** Export re-tuned its own gait and ignored the
body's, so a trained robot shipped a fallback trot that crouched and went 0.25 m backwards, and it re-derived a
payload mass the user had stated (2 kg became 3.925 kg). The export now ships the operating point that was
measured and its certificate checks it, so what is deployed is what was measured.

**Amending keeps what you brought.** Adding a limb adds that limb's mass and nothing else
(`n_existing_links_remassed: 0`), mounts where the request says, and names any finding it refuses on.

**Sim-to-real has a front door.** Six tools cover the whole path: plan the bench experiment for your
hardware, simulate a log if you have none, measure the per-joint gap, fit actuator parameters, and revert in
one call. Actuation delay is identified exactly from a torque log, from a current log via the datasheet
torque constant (stated, never silent), or from a position-only log.

## Bodies, parts and scenes

**Bodies differ because the prompt differs.** Proportion (leg length, limb thickness, stance width, trunk
length and width) and leg counts from 1 to 12 are honoured, and limbs can attach anywhere along a parent,
which is what makes a segmented crawler a chain of body segments rather than limbs radiating from one disc.
Structurally distinct legged bodies: 20 → 189.

**Bodies look like what was asked for.** Heads were capped at half the torso's height rather than its length,
which shrank them about twofold; a humanoid's four limbs read as four legs and it was sized as a quadruped; and
the octopus collided as a 0.13 m sphere under a 0.58 m drawn mantle. The gallery on the [front page](../README.md#the-simulator) is the result.

**Reach is measured from the shoulder's axis.** Over the 14 Menagerie arms with a published reach, measuring
from the base anchor was off by a median 6% but by up to +44%, always long. From the first joint's axis the
median is 9%, the worst 16%, and the error no longer leans one way.

**A small rover is a small rover.** "A six-wheeled rover", a 0.36 m deck on 6 cm wheels, weighed 70 kg: any
four-wheeled body took a warehouse robot's mass envelope and filled it with estimated wiring, and its parts list
bought every wheel motor twice plus a caster it does not have. It now weighs what its parts do, 7 kg, and its
parts list fell from $4,644 to $1,116. Its motors are certified on the navigation drive the package ships, which
no longer commands a motor's last 20%, and "a warehouse robot" now composes a wheeled base instead of a
20-segment quadruped.

**The parts list stopped double-counting.** Motors were being billed once as structure and again as
actuators; a G1 whose real mass is 33.341 kg shipped a 94.176 kg BOM. Simulated mass and BOM mass now agree
exactly on every generated body.

**Scenes keep their objects and their floor.** Drawing the README's pictures found two defects. A scene's home
keyframe covered only the robot's joints, so resetting a sorting scene to it dropped both blocks into the arm's
base. And the navigation course's walls had been widened while its floor had not, leaving 0.7 m of void inside
each long wall, where the planner was free to route. Both are fixed and tested.

**The wheeled base drives in a room.** The package for a two-wheel base has a scene writer of its own. It knew crates and
zones, and made a 4 cm ball of everything else: the four walls, and the floor, which became a ball in the middle of the
route. The base drove up onto it and stuck. With the room built as a room, and the same steering, it reaches its goal in
39 of 40 generated rooms instead of 26.

**The design critique stopped flagging defects that are not there.** A 20-prompt sweep raised 15 false alarms:
seams measured on bare colliders instead of the drawn body, welded parts missed, a support polygon built from
foot centres (so every biped "would topple"), and vertical yaw hinges asked to lift the body. The sweep is now
clean apart from one real finding, the giraffe's mass.

## Using it

**A fresh install works again.** The install asked for any MuJoCo from 3.0 up. Newer releases dropped two fields this
code reads, so on a new machine importing a robot failed. MuJoCo is now capped at 3.9, the release everything here
was measured on. PyYAML is declared too: without it a controller's YAML was not read.

**A machine without a display can draw.** On Linux with no screen the first picture failed, and the second one ended the
Python process, so an agent lost its session on its second edit. The way to draw is now chosen before MuJoCo loads. A
machine that cannot draw at all says so, and the work carries on.

**The surfaces agree with each other now.** An engineer walked the whole journey (ingest, look, amend,
verify, train, calibrate, export) and found nine places where two individually-correct parts of the system
described the same robot differently. A build reported four different forward distances, three of them
inside the export bundle, because three writers ran three rollouts with three controllers at three horizons
from three reset poses. Applying a trained controller could quietly evict the mined gait it was measured
against. And an imported Go2 was told it had an Intel RealSense camera and billed $334 for it, on a model
that declares no camera at all. Each of those passed every test that existed, because each part was right on
its own; they are now checked against each other.

**A long build says what it is doing.** The first thing a new user runs used to range from 0.5 s to 634 s
with no output in between. Builds now stream their stage and elapsed time, and the per-body gait search takes
a wall-clock budget: when it runs out, it says so and reports what it found rather than silently adopting
nothing.
