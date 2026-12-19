# Virturoid

**The backbone of robot intelligence: a simulator that builds a robot and judges it, and an action model that moves it from words.**

[Try it](#try-it) · [The action model](#the-action-model) · [The simulator](#the-simulator) · [Use it from your agent](#use-it-from-your-own-ai-agent) · [What works](#what-works-and-what-does-not-yet) · [The repo](#the-repo) · [Roadmap](#roadmap)

Virturoid began as a simulator you could talk to. Bring a robot you already have, or describe one in a sentence. It
grounds the body in real parts, checks it in real physics, fits a controller to it, and exports the package.

It is now growing the layer above that: an action model for legged robots. One network holds how a body moves. An action
is 13 numbers in that network's command space, so motions can be added, searched and remembered. A language model turns a
sentence into those numbers, tries them in an imagined copy of the world, and drives the robot on a live clock from the
robot's own sensors.

![Two layers: the simulator builds and judges the body, the action model turns words into motion and imagines in the same physics](assets/robot_intelligence.svg)

The simulator composes the bodies the network learns on, and its physics is the imagination the robot plans in. One rule
holds in both halves: a result is measured by something that did not want it to pass. Everything here happens in
simulation, and nothing on this page has been checked on a physical robot.

## Try it

Python 3.10 or newer. No GPU and no API key.

```bash
git clone https://github.com/Haripratiik/Virturoid.git && cd Virturoid
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[sim]"           # MuJoCo and real CAD: 3 to 4 minutes, 700 MB
```

| Run this | What you get | Time |
|---|---|---|
| `python action_model/demo.py` | Eight motions from one network, then a skill written from words. Two GIFs. | under a minute |
| `python scripts/run_mvp_demo.py --mini` | Two robots built from a sentence, each with the verdict it earned. Open `build/demo/index.html`. | 2 to 10 minutes |
| `python scripts/run_ui.py --ui studio --web --port 8765` | The Studio app with four robots to look at, at <http://127.0.0.1:8765/studio/> | seconds |
| `claude mcp add virturoid -- python -m virturoid.mcp_server` | The same tools inside your own AI agent | seconds |

Every other command, the optional extras and the settings are in **[guide/usage.md](guide/usage.md)**.

## The action model

![Claude Haiku sends the robot over a trench to a box and back: the true world on the left, the robot's own map on the right](assets/action_live_trench.gif)

*"Go to the green box beyond the narrow trench, then come back to where you started."* Claude Haiku plans and the robot
does the rest. Left is the true world, right is what the robot itself knows. The clock never stops: red on the timeline
is the robot standing still while the language model thinks.

**Motions add.** Training gave one network a space of movements and then stopped. A run that turns is a run plus a turn.
Every skill since then is a search over 13 numbers, with the network locked.

![A run plus a turn is a run that turns: the command numbers and the measured paths](assets/action_arithmetic.svg)

**The fast loops never wait for the language model.** It is woken only when something needs a decision. It reads a page
of words and numbers, never the simulator's true state.

```mermaid
flowchart LR
    llm["<b>language model</b><br/>sub-goals in words"]
    exec["<b>executor</b>, 10 Hz<br/>paths, stopping, checks"]
    imag["<b>imagination</b><br/>tries a jump 12 to 36 times<br/>before it is made"]
    net["<b>body network</b>, 50 Hz<br/>13 numbers to 12 joints"]
    robot["<b>robot</b><br/>real time"]
    know["<b>what it knows</b><br/>own position, objects,<br/>trenches, steps, map"]
    llm -->|"go to box 1 across trench 2"| exec
    exec <-->|"safe, or refused"| imag
    exec --> net --> robot
    robot -->|"IMU, joints, feet,<br/>lidar 10 Hz, camera 5 Hz"| know
    know --> exec
    know -.->|"a page, only when needed"| llm
```

**A new action is written, imagined and refereed.** For a new sentence, Haiku writes a program with free numbers and a
check that scores a try. Search in imagination tunes the numbers. A referee written beforehand, by an agent that never
saw the method, decides.

| Go under the bar and come out the other side. | Open the door and go through. |
|---|---|
| ![One body passes under the bar, the other touches it and fails](assets/action_under_the_bar.gif) | ![Both bodies push the door open and walk through](assets/action_open_the_door.gif) |

| What was asked | Result |
|---|---|
| One of 13 single commands, on 12 bodies the network never trained on | 141 of 156 |
| Two commands at once, such as running while turning | 105 of 108 |
| Nine tasks in rooms, planned by a Claude agent from words alone | 106 of 108, no falls |
| Haiku drives live, over a trench to a box and back | 8 of 8, 16 jumps, no falls |
| Haiku drives live, to a box beyond two trenches | 7 of 8, 11 crossings, no falls |
| Claude solving motion tasks through the action layer, against writing joint code itself | the same 33 of 36, for a third of the tokens, in 54 minutes instead of 194 |
| Sentences nobody had tried before, three sets of eight | **2, 2 and 0 of 8 learned** |

The last row is the one that matters, and it reads *not yet*. The locked network knows gaits on flat ground. It has no
input for stepping sideways, tilting or placing one foot, and it was never taught to climb, so no planner can ask it to.
The next network is being taught the body itself.

**[Read the whole story in action_model/README.md](action_model/README.md)**: the live runtime, how the body was taught,
how to run your own sentence, and the raw rows behind every number above.

## The simulator

![Virturoid pipeline: from a prompt to a trained, buildable robot](assets/architecture.svg)

Hand it a Unitree Go2 and ask it to carry more: it re-sizes the motors, updates the parts list and checks the result in
physics. Or write *"a four-legged robot that walks"*: it composes an original body, picks real motors and sensors for it,
and fits a gait to that body.

| | |
|---|---|
| **Bring a robot** | Import a URDF, an MJCF or a whole project folder. A report says what was understood, what was guessed and what was dropped. |
| **Or describe one** | One general compiler builds bodies with 1 to 12 legs, arms, mobile bases and humanoids. There are no per-species templates and nothing is copied from a real robot. |
| **Real parts** | Every joint gets a motor from a catalog, and the robot gets a bill of materials and real CAD in STEP and STL. |
| **Its own controller** | A gait is searched for that one body. The verdict can see it fall, skate or walk in circles, and then does not credit the distance. |
| **A memory** | What passed is stored by body shape, so the next similar robot starts from numbers that worked. |
| **Export** | A ROS 2 package, a hand-off to Isaac Sim and Isaac Lab, CAD, the parts list, and the controller that was measured. |
| **Sim to real** | It plans a bench experiment for your hardware, then reads your log and names the joints where the simulator differs. |

It is tested on descriptions of real machines from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie):
Unitree Go2, G1, H1 and A1, Boston Dynamics Spot, ANYmal C, Franka Panda, UR5e, PAL Talos, Agility Cassie and ALOHA.

![Robots generated from prompts: a manipulator, quadruped, hexapod, mobile base, humanoid, and octopus](assets/robot_gallery.png)

*Each of these was generated offline from a one-line prompt by the same pipeline.*

**[guide/simulator.md](guide/simulator.md)** explains each stage, what it refuses, and how often it succeeds.
**[guide/sim_to_real.md](guide/sim_to_real.md)** covers measuring the gap to your own hardware.

## Use it from your own AI agent

Virturoid runs on your agent and your keys. It spends no language-model tokens of its own, and the `llm_spend` tool shows
you the count.

```mermaid
flowchart LR
    agent["<b>your agent</b><br/>Claude Code, Codex,<br/>any MCP client"]
    robot["<b>the robot</b><br/>body, parts, controller"]
    phys["<b>physics</b><br/>MuJoCo"]
    out["<b>export_held</b><br/>ROS 2 package, Isaac hand-off,<br/>CAD, parts list"]
    agent -->|"ingest_project, submit_design"| robot
    agent -->|"edit_robot, train_held, run_task"| robot
    robot --> phys
    phys -->|"verify_robot: a verdict,<br/>and the numbers behind it"| agent
    robot --> out
```

```bash
claude mcp add virturoid -- python -m virturoid.mcp_server
```

Then ask for the work in words: *"Import the robot in ~/robots/go2, make it carry 3 kg, check that it still walks, and
export it for ROS 2."* Sixteen tools are in the menu, and 59 more can be called by name.
**[guide/agent.md](guide/agent.md)** lists what each one does.

## What works, and what does not yet

| Works | Not yet |
|---|---|
| Real URDF and MJCF robots come in with their masses, joint limits and meshes intact | A controller for two legs. The gait engine cannot balance a biped |
| A fitted walk for bodies with three or more legs: 19 of 32 in the test corpus | Most unusual prompts. Of 20 hard ones, one earned a credible verdict, five bodies did not move, four were refused and ten got no answer |
| One learned network drives four-legged bodies it never saw | That network inside the build pipeline, which still ships searched gaits |
| Live tasks from a sentence: find an object, push through a door, cross a trench, come back | Most actions nobody has tried: 2, 2 and 0 of 8 learned |
| A per-joint sim-to-real reading, tested on simulated logs | A log from a physical robot |

## The repo

```
virturoid/
├── action_model/       the action model: the network, the live runtime, the held-out tests, the result rows
├── src/virturoid/      the simulator
│   ├── schemas/        typed data: robot, parts, CAD, scenes, tasks, verdicts
│   ├── services/       the engine: body compiler, CAD, parts, physics, gaits, tasks, memory, exports
│   ├── mcp_server.py   the tools your agent calls
│   └── ui_server.py    the backend of the Studio app
├── frontend/           the Studio app (React). The built app is committed, so it needs no npm
├── guide/              how the simulator works, every command, the agent tools, what changed
├── scripts/            demos, training, evaluation and one-off measurements
└── tests/              420 test modules
```

Five files carry the ideas:

| Read | For |
|---|---|
| [`rt_control.py`](action_model/rt_control.py) | The robot's half of the live loop: it plans on what it has seen, stops for what it has not, and imagines a jump before making it |
| [`gait_quality.py`](src/virturoid/services/gait_quality.py) | The verdict. Distance counts only if the robot stayed up, stepped, held its course and kept its loaded feet planted |
| [`agent_tools.py`](src/virturoid/services/agent_tools.py) | The surface an agent drives, and what every tool must disclose |
| [`morphology_embedding.py`](src/virturoid/services/morphology_embedding.py) | How a new robot finds the robots most like it |
| [`sysid/fit.py`](src/virturoid/services/sysid/fit.py) | System identification that declines to write what the experiment could not measure |

To work on it:

```bash
pip install -e ".[sim,test]" "jax>=0.4"
python scripts/ci_gate.py run --tier fast     # the tests every change must pass, about 4 minutes
python -m pytest -q                           # everything, more than an hour
```

## Roadmap

```mermaid
flowchart LR
    a["<b>works</b><br/>simulator: ingest, build,<br/>verify, export"] --> b["<b>works</b><br/>one network, motions that add,<br/>live tasks from words"]
    b --> c["<b>now</b><br/>a network that knows the body:<br/>slopes, stairs, objects, getting up"]
    c --> d["<b>next</b><br/>a fourth set of held-out sentences,<br/>then arms and hands"]
    d --> e["<b>then</b><br/>the action model drives any robot<br/>the simulator builds"]
    e --> f["<b>and then</b><br/>a physical robot"]
```

- **A general body network.** It takes velocity in any direction, height, tilt and the place of one foot, and is taught on
  slopes, stairs, gaps, loose objects and falls. It replaces the locked network only if it wins at least 7 of 11 body
  tests by a margin and still walks as well.
- **Generalization, measured the same way.** A fourth set of held-out sentences, written by a separate agent, waits for
  that network.
- **Arms, then any robot you bring.** The same idea for reaching and grasping, then an ingested Go2, then MCP tools like
  the rest.
- **Hardware.** Running the bench experiment on a physical robot needs a design partner. If you have a robot and want to
  try, open an issue.

What changed recently, with the measurements, is in **[guide/changes.md](guide/changes.md)**.
