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

This page tells the whole story. Each part links to a page that goes deeper.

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

### An action is 13 numbers

One network moves all 12 joints of a four-legged body, 50 times a second. It reads the body's state, its proportions and
a command:

| In the command | What it sets |
|---|---|
| speed | how fast, as a share of the body's own natural speed, so one value means the same gait on every body |
| step rate, duty, swing height | how the legs cycle |
| 4 footfall offsets | when each foot lands, which is what makes a trot, a bound or a jump |
| 4 leg switches | which legs take part |
| turn rate | to the left or the right |

Numbers add, and here the motions add with them. A run that turns is a run plus a turn:

![A run plus a turn is a run that turns: the command numbers and the measured paths](assets/action_arithmetic.svg)

The network was taught once and then locked. Teachers for walking, running, jumping and turning trained on a GPU, on 128
bodies that the simulator made up, and one student learned from all of them. Every skill since then is a search over the
13 numbers. A new one costs minutes of imagination instead of a training run, and it can be stored and called by name.

![128 bodies, four kinds of teacher, one student, then the network is locked](assets/how_it_was_taught.svg)

### The world does not wait

If the language model thinks for ten seconds, ten seconds pass. So the fast loops never wait for it, and it is woken only
when something needs a decision.

![The live loop: the language model gives sub-goals, the executor and the body network run without waiting for it, and a jump is tried in imagination first](assets/live_loop.svg)

The robot builds its own picture of the world from its joints, an inertial sensor, a lidar and a camera. Neither the
network nor the language model ever sees the simulator's true state. The language model gets the robot's picture as a page
of words, with lines such as *"#2 trench, 0.15 m wide, 1.2 m ahead"*. It answers with sub-goals such as *"go to #1 across
#2 with hopa"*, where `hopa` is a jump the robot has stored.

A jump is tried in the robot's head before it is made. If it falls there too often, the robot refuses and says why, and
the model has to think of something else.

![The same jump, real and imagined](assets/action_imagined_and_real.gif)

*The same jump, real and imagined. The thin lines are the 12 tries in the robot's head, the thick one is what happened.*

### A new action is written, imagined and refereed

Some actions are not a gait at all: crouching under a bar, leaning on a door. For those, Haiku writes two short files: a
program with free numbers, and a check that scores a try. Search in imagination tunes the numbers. A referee written
beforehand, by an agent that never saw the method, decides.

![From a sentence to a learned action: write, search in imagination, try again fresh, and let a referee decide](assets/learn_an_action.svg)

| Go under the bar and come out the other side. | Open the door and go through. |
|---|---|
| ![One body passes under the bar, the other touches it and fails](assets/action_under_the_bar.gif) | ![Both bodies push the door open and walk through](assets/action_open_the_door.gif) |

### How well it does

| What was asked | Result |
|---|---|
| One of 13 single commands, on 12 bodies the network never trained on | 141 of 156 |
| Two commands at once, such as running while turning | 105 of 108 |
| Nine tasks in rooms, planned by a Claude agent from words alone | 106 of 108, no falls |
| Haiku drives live, over a trench to a box and back | 8 of 8, 16 jumps, no falls |
| Haiku drives live, to a box beyond two trenches | 7 of 8, 11 crossings, no falls |
| Claude solving motion tasks through the action layer, against writing joint code itself | the same 33 of 36, for a third of the tokens, in 54 minutes instead of 194 |
| Sentences nobody had tried before, three sets of eight | **2, 2 and 0 of 8 learned** |

Each row is a count over a file in [`action_model/results`](action_model/results).

### Where it stops

The last row is the one that matters, and it reads *not yet*. The locked network knows gaits on flat ground. It has no
input for stepping sideways, tilting or placing one foot, and it was never taught to climb, so no planner can ask it to.

![What the locked network can do, and where it stops: flat ground and small steps pass, steep slopes, rough ground and pushing do not](assets/action_reach.svg)

Adding the missing motions one at a time would only move the wall. The next network is being taught the body itself, and
the [roadmap](#roadmap) says what it has to beat.

**In depth: [action_model/README.md](action_model/README.md)** takes the live runtime apart piece by piece, shows how to
run your own sentence, and links the raw rows behind every number above.

## The simulator

![Virturoid pipeline: from a prompt to a trained, buildable robot](assets/architecture.svg)

Hand it a Unitree Go2 and ask it to carry more: it re-sizes the motors, updates the parts list and checks the result in
physics. Or write *"a four-legged robot that walks"*: it composes an original body, picks real motors and sensors for it,
and fits a gait to that body.

### Bring a robot, or describe one

**Bring one.** Give it a URDF, an MJCF or a whole project folder, with the parts list, CAD and description if you have
them. You get back a robot you can edit and a report with three lists: what was understood, what was guessed and why, and
what was dropped. Your files stay on your machine, and your robot is never swapped for a template.

**Describe one.** A language model turns the sentence into a graph of limbs, segments and joints, and one compiler turns
the graph into a body. The same code makes a dog, a hexapod, an arm and a humanoid. There are no per-species templates and
nothing is copied from a real robot. With no language model at hand, an offline composer builds the same kind of graph.

![Robots generated from prompts: a manipulator, quadruped, hexapod, mobile base, humanoid, and octopus](assets/robot_gallery.png)

*Each of these was generated offline from a one-line prompt by the same pipeline.*

**Real parts.** Every joint gets a motor from a catalog that can deliver the torque and speed it needs. Sensors, compute
and power complete the bill of materials, and a generated robot weighs in physics exactly what its parts weigh. The
geometry is real CAD, exported as STEP and STL.

### A walk has to earn the name

A gait is searched for that one body, in physics. Distance is easy to fake: a robot can slide, lurch or drive in circles
and still cover ground. So each of those has a name of its own, and only a credible walk is credited with its distance.

| Verdict | What the robot did |
|---|---|
| `CREDIBLE WALK` | Stayed up, kept stepping, held its course and kept its loaded feet planted |
| `SKATES` | A loaded foot slid at least half as far as the robot travelled |
| `WALKS IN A CIRCLE`, `TURNS OFF COURSE` | Walked, but not where it was meant to go |
| `LURCHES`, `CROUCH` | Survived, badly tilted or too low |
| `FELL by ...` | Went down, and how |

A credible walk is stored under the shape of its body, and the next similar robot starts its own search from there.

![A new body starts its search from its nearest verified bodies, and a credible walk is banked for the next one](assets/gait_memory.svg)

### Give it a task

Say what the robot should do. Virturoid proposes a task that can be checked, builds a scene sized to the robot, runs the
skill in physics and measures the result. A build that fails its task is reported as failing.

![Each task generates its own scene, sized to the robot: sort, stack, push, lift, navigate, maze](assets/scene_generation.png)

### Take it to your hardware

**The export** is a ROS 2 package that runs, a hand-off to Isaac Sim and Isaac Lab, the CAD, the parts list, and the
controller that was measured.

**The gap.** Every simulator is wrong about your robot somewhere. Virturoid plans a bench experiment, one joint at a time,
then reads your log and names the joints where the two differ, and by how much. A correction goes into the model only when
your log supports it, and one call takes it out again.

![From a plan to your log to a fit, which is written to the model only when the log supports it](assets/gap_to_your_robot.svg)

All of this is tested on descriptions of real machines from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): Unitree Go2, G1, H1 and A1, Boston Dynamics Spot,
ANYmal C, Franka Panda, UR5e, PAL Talos, Agility Cassie and ALOHA.

**In depth: [guide/simulator.md](guide/simulator.md)** explains each stage, what it refuses and how often it succeeds.
**[guide/sim_to_real.md](guide/sim_to_real.md)** covers the bench experiment, the fit and what it cannot see.

## Use it from your own AI agent

Virturoid runs on your agent and your keys. It spends no language-model tokens of its own, and the `llm_spend` tool shows
you the count.

![Your agent brings, edits and trains a robot through tools, physics answers with a verdict, and the result is exported](assets/agent_loop.svg)

```bash
claude mcp add virturoid -- python -m virturoid.mcp_server
```

Then ask for the work in words: *"Import the robot in ~/robots/go2, make it carry 3 kg, check that it still walks, and
export it for ROS 2."* Sixteen tools are in the menu, and 59 more can be called by name.

![The tools in order: get a robot, look at it, work on it, prove it, export it](assets/agent_tools.svg)

Each one says which robot it is talking about, gives a verdict together with its numbers, and refuses in words: a payload
the motors cannot carry comes back as a reason, with the joint and the margin.

**In depth: [guide/agent.md](guide/agent.md)** lists what every tool does.

## What works, and what does not yet

| Works | Not yet |
|---|---|
| Real URDF and MJCF robots come in with their masses, joint limits and meshes intact | A controller for two legs. The gait engine cannot balance a biped |
| A fitted walk for bodies with three or more legs: 19 of 32 in the test corpus | Most unusual prompts. Of 20 hard ones, one earned a credible verdict, five bodies did not move, four were refused and ten got no answer |
| One learned network drives four-legged bodies it never saw | That network inside the build pipeline, which still ships searched gaits |
| Live tasks from a sentence: find an object, push through a door, cross a trench, come back | Most actions nobody has tried: 2, 2 and 0 of 8 learned |
| Verified gaits are stored by body shape and recalled for the next robot | A gain from that. Of 2163 recalled hints 246 helped, 283 hurt and the rest changed nothing |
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

**In depth: [src/virturoid/README.md](src/virturoid/README.md)** follows one robot through the simulator's code in a
short script, and says where to add a motor, a skill or a tool. To work on it:

```bash
pip install -e ".[sim,test,web,isaac]" "jax>=0.4"
python scripts/ci_gate.py run --tier fast     # the tests every change must pass, about 4 minutes
python -m pytest -q                           # everything: two and a half hours on one machine
python -m pytest -q --part 1/5                # a fifth of it. CI runs the five parts at the same time
```

## Roadmap

![Roadmap: the simulator and one network work, a body network now, then new sentences, any robot, and hardware](assets/roadmap.svg)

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
