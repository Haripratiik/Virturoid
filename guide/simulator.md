# How the simulator works

One pipeline with two front doors: a robot you already have, or a robot you describe. Everything after them is shared,
and every stage leaves a file you can open.

![Virturoid pipeline: from a prompt to a trained, buildable robot](../assets/architecture.svg)

1. [Bring your own robot](#1-bring-your-own-robot)
2. [From a sentence to a body](#2-from-a-sentence-to-a-body)
3. [Real parts](#3-real-parts)
4. [Learning to move](#4-learning-to-move)
5. [Running a task](#5-running-a-task)
6. [Two places for a language model](#6-two-places-for-a-language-model)
7. [The memory](#7-the-memory)
8. [Changing a robot](#8-changing-a-robot)
9. [The export, and the gate in front of it](#9-the-export-and-the-gate-in-front-of-it)
10. [How often it works](#10-how-often-it-works)
11. [Where to start in the code](#11-where-to-start-in-the-code)

## 1. Bring your own robot

Drop in a project folder: a URDF or MJCF model and, if you have them, a bill of materials, CAD meshes, a control script
and a plain-English description such as *"aluminum chassis, carbon-fiber legs, carries a 5 kg payload"*. One ingestion
agent turns it into a single editable robot. It recovers the structure even when referenced meshes are missing, turns the
description into typed materials and payload, and keeps the parts list with its provenance.

**You are told what happened to your robot.** Every import writes a report with three lists: what was understood, what
was guessed (with the reason, and how to correct it), and what was dropped and why.

**Two copies are kept.** Your model is loaded, repaired only where a strict loader needs it, and kept. An editable version
is derived from it, so the edit and training tools can work. Verdicts, parts, cost and exports come from stepping the editable version, and the
report says so.

How close the two are, measured on a Unitree Go2 with the controller that ships:

- The mass agrees to three decimals (15.206 kg).
- Under one shared gait the editable version travels 2.63 m and the original 2.60 m.
- At the faster gaits a search finds for the original (8.0 to 18.8 m over three seeds) both earn the same verdict, but
  the distances differ by 27 to 99%.

**What it refuses.** A robot is verified at its real scale. If no gait walks it, the answer is *"no credible gait yet at
this scale"* and an offer to learn one for the real body. Your robot is never swapped for a template.

**What a URDF leaves out.** URDF cannot say that a robot's base is free, so MuJoCo merges the trunk into the ground, and
it has no resting pose. A robot that stands on its legs gets both back: a free trunk with its declared mass, and legs bent
inside their own joint limits. Checked on the nine quadruped URDFs Unitree publishes:

- All nine import as four-legged robots that can move. Three match the declared mass to the gram. The rest are 1 to 8%
  heavier, because MuJoCo weighs a link that declares no mass by its volume.
- The pose comes from the geometry alone. For the A1, Go1 and Go2 it is the one Unitree itself ships in its MuJoCo models.
- A humanoid's URDF still arrives fixed to its base, because two limbs on the ground also describe a gripper. Bring its
  MJCF instead.

**Formats.** URDF and MJCF load. A xacro template must be expanded first, and the importer prints the command for it. SDF
and USD are recognized and named, not loaded. The masses in an imported parts list are kept as a record and are not yet
written into the simulated links.

**Where your files go.** Nowhere. The import runs on your machine, with no upload and no network access while it scans.
Results land in your own `build/` folder. Your models stay yours, exports made from them inherit your license, and an
import is never source material for generated bodies. This is a local tool for one user: tenant isolation and deletion
controls are not built.

## 2. From a sentence to a body

A language model turns the request into an **anatomy graph**: limbs, segments, joints, their proportions and how they
connect. The model is your own agent through MCP, or a backend you configure. Without one, a deterministic composer builds
the same kind of graph offline and marks every choice as a default.

One **anatomy compiler** turns the graph into geometry. The same code makes a dog, a hexapod and a robot arm, so there are
no per-species templates. Its output is the **Robot Genome**, the specification every later stage reads. An optional
co-design step tunes the body in physics before it is built.

| | |
|---|---|
| **Covered** | 1 to 12 legs, arms, mobile bases, humanoids, mobile manipulators |
| **Not covered** | Fixed and flapping wings (a flight request becomes a rotor platform, and the build says so), wheels on legs, soft bodies |
| **One exception to "every body is original"** | If a composed legged body cannot walk even with a controller fitted to it, the engine may substitute a shared reference quadruped. The output is labelled and the robot's own notes record it |

## 3. Real parts

- **Motors.** Each joint is matched to an off-the-shelf actuator by the torque and speed it needs.
- **Bill of materials.** Actuators, sensors, compute and power. On generated bodies, the simulated mass and the mass of
  the parts list agree exactly.
- **CAD.** Parametric geometry from build123d on OpenCascade, exported as STEP and STL.
- **Materials** follow the task: steel for load, carbon for agility.

## 4. Learning to move

The Genome compiles to a MuJoCo model. What ships today is a **scripted gait, tuned for each body by search**.

**The gait** lifts one leg at a time, so the feet on the ground always hold the centre of mass. It drives three or more
legs. A two-legged body stands on one foot for the whole cycle, so this gait cannot balance it, and the product says so.

**The search** fits the gait's numbers to the body with the cross-entropy method. Travel scores in full only for a
credible walk. Anything else that stays up scores 30% of its distance, which lets the search find its way to motion. Only
a credible walk, run again from its stored numbers, is adopted. Leg stiffness turned out to decide the most: on one thin
body the same gait slides at `kp=32` and walks at `kp=250`.

**The verdict** is the part to understand, because distance is easy to fake. A robot can slide, lurch or drive in circles
and still cover ground. [`gait_quality.py`](../src/virturoid/services/gait_quality.py) counts the distance only for a
credible walk and gives everything else its name:

| Verdict | What the robot did |
|---|---|
| `CREDIBLE WALK` | Stayed up, kept a real step cadence, held its course, kept its loaded feet planted |
| `SKATES` | A loaded foot slid at least half as far as the robot travelled |
| `SLIDE` | Moved without really stepping |
| `WALKS IN A CIRCLE`, `TURNS OFF COURSE`, `MILLS AROUND`, `WALKS BACKWARD` | Walked, but not where it was meant to go |
| `LURCHES`, `CROUCH` | Survived, badly tilted or too low |
| `DRIFTS THEN STALLS` | Started well and stopped |
| `FELL by ...` | Went down, and how. Past 90 degrees of tilt counts as a fall |

Steps are counted on one foot per leg at its lowest point that can touch the ground, and the slide of each foot is read
from the contact itself. Milder dragging still passes: one crab that drags two feet 43 to 46% of its travel reads as a
walk, and its rollout reports each foot's slide.

**Learned controllers.** With a CUDA machine attached, MJX runs PPO over thousands of robots at once, behind a check that
GPU and CPU physics agree. A policy is stored only if it earns a credible verdict on the CPU path that ships. PPO
converges in simulation but has not closed that last gap, so no learned policy ships as the default here. One network
design, with a token per joint, trains on a quadruped, a hexapod or an arm without new code. Reusing one trained policy
across bodies is built and not yet shown end to end.

The [action model](../action_model/README.md) is where a learned network does drive the body. It has its own family of
generated quadrupeds and is not wired into this pipeline yet.

**Arms** learn a contact grasp, and can sort objects by colour.

**Your own controller.** Drop in a control script, a parameter file or an ONNX policy. Virturoid reads the parameters,
starts a search from them, and keeps the result only if it beats yours on the same verdict. The script's code is read, not
run, and the tool says so.

## 5. Running a task

A robot is judged by whether it can do the job. Virturoid proposes a task that can be checked, compares it with the body,
generates a scene for it, and runs the matching skill. The result is measured, and a build that fails its task is reported
as failing.

![Each task generates its own scene, sized to the robot: sort, stack, push, lift, navigate, maze](../assets/scene_generation.png)

[`scripts/render_readme_images.py`](../scripts/render_readme_images.py) draws this picture and the robot gallery, and
lists the prompts.

## 6. Two places for a language model

- **Body designer.** It turns the sentence into the anatomy graph.
- **Reward author.** Your agent writes the training objective in a small reward language that is parsed and bounded, never
  executed. The loop trains, splits the reward into its terms and names the one that saturated or went flat. The agent
  proposes again. A reward that led to a certified body is stored with the body's shape and offered to the next similar
  one.

Success never belongs to the reward. The verdict decides whether a run counts, so an agent cannot write its way to a pass.
Rewards written this way steer the search on CPU today. They do not steer the GPU training by default.

## 7. The memory

Each verified gait is stored as a few numbers: the parameters that worked, the verdict, and the error bar that admitted
it. The key is the body's shape, a fingerprint of the kinematic graph plus the mass. A new robot is compared with bodies
that stand on the same number of legs, and its search starts from the nearest one.

```mermaid
flowchart LR
    new["a new body"] --> near["its nearest verified bodies,<br/>by skeleton and mass"]
    near -->|"their tuned numbers"| search["search on this body,<br/>in physics"]
    search --> verdict{"credible walk,<br/>re-run from its<br/>stored numbers?"}
    verdict -->|"yes"| bank["banked: numbers,<br/>verdict, error bar"]
    verdict -->|"no"| named["named for what it is:<br/>skates, circles, lurches, falls"]
    bank --> near
```

What that is worth today: recall works, and most of the time it changes nothing.

| Question | Measured |
|---|---|
| Does a hint mined from the bank help? | 2163 uses: 246 wins, 283 losses, 1634 ties |
| Does a search improve on the stored numbers it starts from? | By about 0.08 m, over 594 reuses. No search from a cold start was run to compare |
| Does the shape key separate kinds of robot? | Yes: 0.72 between two quadrupeds, 0.015 between a quadruped and a snake |
| Does it predict what transfers between two quadrupeds? | No, which is why every robot still gets its own search |
| Can rules for all bodies be mined from the bank? | No. Zero of five parameters clear the evidence gates |

The limit is how many different bodies are in the bank. The number of rows matters less: the signal got weaker as more
distinct bodies came in. The test that would show the library compounding, a held-out success curve against shuffled
controls, is built and has not been run at full scale.

## 8. Changing a robot

Edit in plain language: make it taller, give it carbon-fiber legs, make it carry 10 kg. The body is engineered again, with
bigger motors and an updated parts list, and then verified again.

- On an imported robot, an edit names every figure of yours that it replaced, side by side: `FL_calf: your 0.241 kg, our
  derived 2.191 kg`.
- A payload your motors cannot carry is refused, with the joint and the margin. No limit is raised to make it fit.
- Every edit is one undo step.

## 9. The export, and the gate in front of it

A build is ready to export only when there is evidence on disk for each stage: CAD, a physics pass, the parts list, motor
sizing, valid schemas, a compiled simulation and a measured task. One stage is checked for presence only: the exported
controller. Its own verdict travels inside the control program as `verified_walk`, so read that field to know whether the
controller in your package walks.

| In the package | What it holds |
|---|---|
| **ROS 2** | A runnable package. A legged robot ships its tuned, verified gait. An arm ships a reach controller and a scripted grasp; the learned grasp is not in the export yet |
| **Control stack** | Built from the robot's own parts list: sensor fusion that names the states its sensors cannot observe, an observation assembler, a safety filter clamped to datasheet torque, a state machine, a watchdog and a calibration routine. Every script is compiled and dry-run, and the result is in the package |
| **Isaac Sim and Isaac Lab** | An OpenUSD articulation written from the model that was simulated and read back to check it, an `ArticulationCfg` with real motor limits, a spawn script, and for legged robots a velocity-tracking environment on Isaac Lab's own task |
| **The robot** | CAD, parts list, MJCF, URDF, and reports to open in a browser |

## 10. How often it works

On 20 deliberately hard and unusual prompts, the path with a language model answered 10. One earned a credible verdict,
five bodies did not move, and four were refused. Those prompts are harder than the ones in the demos. Keep the number in
mind when reading the rest.

The offline design bench reads 0.50. It is a tripwire for regressions in the compiler and the physics, and not a measure
of what Virturoid can do.

## 11. Where to start in the code

All of these are in [`src/virturoid/services/`](../src/virturoid/services).

| Stage | Files |
|---|---|
| Import | `robot_import.py` |
| Sentence to body | `anatomy_designer.py`, `anatomy_compiler.py` |
| Parts and CAD | `component_catalog.py`, `bom_builder.py`, `cad_geometry.py` |
| Control | `gait_search.py`, `gait_quality.py`, `morph_policy.py`, `learn_locomotion.py`, `gpu_trainer.py` |
| Tasks | `task_proposer.py`, `task_verifier.py`, `task_executor.py` |
| Memory | `morphology_embedding.py`, `design_flywheel.py`, `skill_flywheel.py` |
| Export | `readiness_ledger.py`, `ros2_exporter.py`, `usd_exporter.py`, `isaac_lab_exporter.py` |
