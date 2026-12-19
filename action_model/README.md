# The action model

One network holds how a four-legged body moves. An action is 13 numbers that the network reads, so actions can be
added, compared, searched and remembered. A language model sits on top: it turns a sentence into those numbers, tries
them in an imagined copy of the world, and then drives the robot on a live clock from the robot's own sensors.

Everything here runs in simulation, on bodies that the simulator in [`src/virturoid`](../src/virturoid) composed. No
robot hardware has run any of it yet.

![Claude Haiku sends the robot over a trench to a box and back: the true world on the left, the robot's own map on the right](../assets/action_live_trench.gif)

*Claude Haiku drives on the live clock. Left: the true world. Right: what the robot holds in its own memory. Red on the
timeline is time spent waiting for the language model; the robot stands still and the clock keeps running.*

## Try it

Laptop CPU, no GPU, no API key, nothing to download. It takes well under a minute.

```bash
pip install -e ".[sim]"          # from the repo root: MuJoCo, NumPy, Pillow
python action_model/demo.py
```

```
1. One network, eight commands, body 6164 (trained on bodies 0 to 127 only), 6 s each

   asked for                     feet that move together    travelled     turned  in the air
   trot                          trot                          2.48 m     -5 deg         0 %   up
   turn left on the spot         trot                          0.06 m    186 deg         0 %   up
   back up                       trot                         -2.01 m    -15 deg         0 %   up
   run                           trot                          7.62 m      4 deg        33 %   up
   run + turn left               trot                          5.43 m    148 deg        53 %   up
   bound                         bound                         6.47 m     -7 deg        57 %   up
   bound + turn right            bound                         2.87 m   -120 deg        55 %   up
   jump on the spot + turn left  pronk                         0.04 m    257 deg        76 %   up

2. From words to a skill: "Go under the bar and come out the other side."

   try 1: PASS  the trunk's top came down to 0.18 m (the bar's underside is 0.20 m)
```

![The eight motions of the demo, all from one network](../assets/action_eight_motions.gif)

## 1. Motions add

The network ([`nets/z.npz`](nets/z.npz), 733 thousand weights) reads the body's state, its proportions and a command, 50
times a second, and answers with a target for each of the 12 joints. The command is 13 numbers:

| Numbers | Meaning |
|---|---|
| speed | as a share of the body's own natural speed, so one value means the same gait on every body |
| step rate, duty, swing height | how the legs cycle |
| 4 footfall offsets | when each foot lands: this is what makes a trot, a bound, a pronk or a walk |
| 4 leg switches | which legs take part |
| turn rate | to the left or the right |

![A run plus a turn is a run that turns](../assets/action_arithmetic.svg)

Training stopped there. Every skill since then is a search over commands, with the network locked. That has two
consequences: a new skill costs minutes of imagination instead of a training run, and the skills can be stored by
name, with their numbers, the words that asked for them and how often they worked.

## 2. The live runtime

The world runs on the wall clock. If the language model thinks for ten seconds, ten seconds pass. So the fast loops
never wait for it.

```mermaid
flowchart LR
    subgraph sense["What the robot senses"]
        imu["IMU, joint encoders,<br/>foot force and touch"]
        lidar["lidar, 10 Hz"]
        cam["head camera<br/>colour and depth, 5 Hz"]
    end
    subgraph know["What it knows"]
        est["state estimate:<br/>where am I, how fast"]
        det["object detector<br/>in its own process"]
        floor["floor shape:<br/>trenches and steps"]
        mem["memory: objects out of view,<br/>map, waypoints, searched floor"]
    end
    subgraph act["What it does"]
        exec["sub-goal executor, 10 Hz:<br/>paths, stopping, checks"]
        imag["imagination:<br/>a jump is tried 12 to 36 times<br/>before it is made"]
        net["body network, 50 Hz"]
        joints["12 joints"]
    end
    llm["language model<br/>woken only when the sub-goals are done,<br/>something blocks the way,<br/>or a search finds its object"]
    imu --> est
    lidar --> est
    cam --> det --> mem
    cam --> floor --> mem
    est --> mem
    mem --> exec
    est --> net
    exec <--> imag
    exec --> net --> joints
    exec -->|"a page of words and numbers"| llm
    llm -->|"sub-goals in words"| exec
```

The language model never sees the simulator's true state, and neither does the network. It reads a page such as
*"#2 trench, 0.15 m wide, 1.2 m ahead"* and answers with sub-goals such as *"go to #1 across #2 with hopa"*. If
imagination says the jump falls too often, the robot refuses and says why, and the model has to think of something else.

| ![An imagined jump beside the real one](../assets/action_imagined_and_real.gif) |
|---|
| *The same jump, real and imagined. The thin lines are the 12 tries in the robot's head, the thick one is what happened.* |

Run it with a fixed plan and no language model:

```bash
python action_model/tools/rt_drive.py action_model/runs/ep1 find_box 6164 seg 1.0 "search orange box; go to it within 0.5; done" WAIT
python action_model/rt_judge.py action_model/runs/ep1                       # did the task succeed, from the true state
python action_model/tools/rt_gif3.py action_model/runs/ep1 action_model/runs/ep1.gif     # the world beside the robot's memory
```

`seg` is a stand-in detector for development: it reads the simulator's object labels and adds misses and jitter. The
measured results use OWLv2, an open-vocabulary detector. Fetch its weights once, then replace `seg` with `owlv2@640`:

```bash
pip install torch transformers
python -c "from transformers import AutoProcessor as P, Owlv2ForObjectDetection as M; r='google/owlv2-base-patch16-ensemble'; P.from_pretrained(r); M.from_pretrained(r, use_safetensors=True)"
```

To let your own agent drive, start the runtime and hand the agent [`rt_agent_brief.md`](rt_agent_brief.md) with `{CLI}`
replaced by `python action_model/rt_cli.py action_model/runs/ep2`. The brief is all that Haiku was given in the results below.

```bash
python action_model/rt_server.py action_model/runs/ep2 yard_green_back 6164 --det owlv2@640
```

## 3. Learning an action from words

Some actions are not a gait at all: crouching under a bar, leaning on a door. For those the language model writes two
short files, and physics does the rest.

```mermaid
flowchart LR
    words["“Go under the bar and<br/>come out the other side.”"] --> write["the language model writes<br/>a program with free numbers<br/>and a check that scores a try"]
    write --> search["search in imagination:<br/>40 candidates, 12 rounds"]
    search -->|"what the best try did, in words"| write
    search --> fresh["16 fresh imagined tries"]
    fresh --> referee["a referee that was written first,<br/>by an agent that never saw the method"]
    referee -->|"12 of 16 or better,<br/>at most 1 fall"| yes["learned"]
    referee -->|"anything less"| no["not learned, and counted as such"]
```

The program is a list of segments (walk like this, hold this pose, push here) whose numbers may be given as ranges. The
check is a function over the record of one try. Both examples in [`examples/`](examples) were written by Claude Haiku
from the sentence, the layout of the room and the reports of its own searches. It never saw a referee's result.

| Go under the bar and come out the other side. | Open the door and go through. |
|---|---|
| ![One body passes under the bar, the other touches it](../assets/action_under_the_bar.gif) | ![Both bodies push the door open and walk through](../assets/action_open_the_door.gif) |
| *Passes on one body (16 of 16). On the other it touched the bar, which counts as a failure.* | *Passes on both bodies (16 of 16 each).* |

The full search of 12 rounds takes about 20 minutes on 6 laptop cores. `--iters 2 --pop 8` shows the loop in seconds.

```bash
E=action_model/examples/under_the_bar
python action_model/tools/gen_search.py --body 6164 --room $E/room.json --prog $E/program.json --check $E/check.py --out action_model/runs/bar
python action_model/tools/gen_judge.py --body 6164 --task 4 --prog action_model/runs/bar/chosen.json --out action_model/runs/bar
```

## 4. How the body was taught

```mermaid
flowchart LR
    bodies["128 original bodies<br/>from the simulator's compiler"] --> ppo
    subgraph ppo["teachers: PPO on the GPU, thousands of robots at once"]
        t1["walk, trot, pace,<br/>back up, turn"]
        t2["run"]
        t3["bound, jump,<br/>lift one leg"]
        t4["runs, bounds and jumps<br/>that turn"]
    end
    ppo --> merge["one student learns from all of them:<br/>each teacher labels only the commands it knows,<br/>a turn may be labelled by its mirror image"]
    merge --> z["one network, locked"]
    z --> skills["every later skill is a search<br/>over its 13 numbers"]
```

The reward for a teacher can itself come from words. [`region_spec.py`](region_spec.py) turns *"run forward"* into ranges
on a measured motion vector, and the distance to those ranges is the reward. A network that starts from random weights,
with a reward built from the words for walking and running, runs on the first try on 12 of 12 unseen bodies after 150
iterations ([rows](results/reward_from_words_run.json)).

## 5. What has been measured

Every row is a count over a file in [`results/`](results). "Unseen" bodies were in no training set. The bars for the live and held-out rows were written down before the runs.

| What was asked | Result | Rows |
|---|---|---|
| 13 single commands, one try on each of 12 unseen bodies | **141 of 156** | [`action_network.json`](results/action_network.json) |
| 9 combined commands (run while turning, jump forward while turning, ...) | **105 of 108** | same file |
| 2 combinations it was never taught (pace while turning) | **0 of 24** | same file |
| 9 tasks in rooms, planned by a Claude agent from words alone, 12 unseen bodies | **106 of 108**, no falls | [`plans_from_words.json`](results/plans_from_words.json) |
| Haiku drives live: over a trench to a box, and back | **8 of 8** tasks, 16 jumps, no falls | [`live_haiku_there_and_back.json`](results/live_haiku_there_and_back.json) |
| Haiku drives live: to a box beyond two trenches that the robot has to find by itself | **7 of 8** tasks, 11 crossings, no falls | [`live_haiku_two_trenches.json`](results/live_haiku_two_trenches.json) |
| Hops found from the word "hop", stored, then called by name | **10 of 12** jumps are true hops, no falls | [`live_banked_hops.json`](results/live_banked_hops.json) |
| The same hops, there and back | **18 of 22** are true hops, 1 fall | [`live_banked_hops_both_ways.json`](results/live_banked_hops_both_ways.json) |
| Held-out actions: three fresh sets of eight sentences, chosen by a separate agent | **2, 2 and 0 of 8** learned | [`heldout_a`](results/heldout_a.json), [`b`](results/heldout_b.json), [`c`](results/heldout_c.json) |

A "true hop" is strict: both hind feet leave the ground within 0.03 s of each other, nothing touches the floor for at
least 0.10 s after that, and no foot goes into the trench.

**What the action layer is worth to a language model.** Twelve motion tasks on three unseen bodies, up to three tries
each, one Claude agent per body:

| | solved | on the first try | tokens | time |
|---|---|---|---|---|
| Claude writes the joint controllers itself | 33 of 36 | 22 | 1.76 million | 194 min |
| Claude writes code that can call the action layer | 33 of 36 | 30 | 0.60 million | 54 min |

It does not solve more tasks. It solves the same ones sooner, for a third of the tokens. One agent ran per body, so the
spread between agents is not measured. Rows: [`claude_with_and_without.json`](results/claude_with_and_without.json).

## 6. Where it stops

![What the locked network can do, and where it stops](../assets/action_reach.svg)

The held-out rows are the ones to read. The method is frozen, fresh agents get eight sentences that nobody has tried, and
a referee written beforehand decides. Learned means at least 12 of 16 tries with at most one fall. It learned to go under
a bar, open a door, sit on a mark and hold its ground when bumped. It did not learn to push a ball onto a mark, climb onto
a platform, knock a block off a tower, or anything in the third and hardest set. By the rule set before those tests, that
reads: **it does not generalize yet.**

Most of those failures have one cause. The locked network knows gaits on flat ground. It has no input for stepping
sideways, tilting or lowering the body while it walks, or placing one foot, and it was never taught to climb or to get up.
No planner can ask for a motion the body does not have. Adding the missing motions one by one would only move the wall, so
the next network is taught the body itself:

```mermaid
flowchart LR
    cmd["command: velocity forward and sideways,<br/>turn rate, height, tilt,<br/>where one foot should go"] --> gb["general body network<br/>(train/train_gb.py)"]
    world["slopes, stairs, gaps, rough ground,<br/>loose boxes and balls, shoves,<br/>starts from lying on the floor"] --> gb
    sym["left and right mirrored<br/>inside the network, so it cannot limp"] --> gb
    gb --> bar["replaces the locked network only if it wins<br/>at least 7 of 11 body tests by a margin,<br/>and still walks as well"]
```

It is in training. No version has met that bar, so `nets/z.npz` is still the network everything above runs on.

## Files

| | |
|---|---|
| [`demo.py`](demo.py) | start here |
| [`commands.py`](commands.py), [`eval_policy.py`](eval_policy.py), [`legs_core.py`](legs_core.py) | the command space, the rollout, and the physics and observation that training and evaluation share |
| [`quad_family.py`](quad_family.py) | the bodies: one seed, one original quadruped, built by the simulator's own builder |
| [`motion_vec.py`](motion_vec.py), [`motion_bands.py`](motion_bands.py) | a motion as 65 measured numbers, and the meanings of words as ranges on them |
| [`words_reader.py`](words_reader.py), [`region_spec.py`](region_spec.py), [`motion_db.py`](motion_db.py) | words to meanings, meanings to a training reward, and the nearest known motion to a meaning |
| [`rt_server.py`](rt_server.py) and the other `rt_*.py` | the live runtime: sensors, estimate, memory, floor, executor, skills, judge |
| [`gen_core.py`](gen_core.py), [`gen_check.py`](gen_check.py), [`tools/gen_search.py`](tools/gen_search.py) | programs written from words, their checks, and the search |
| [`heldout/`](heldout) | the 24 held-out sentences, their rooms and their referees |
| [`tools/probes.py`](tools/probes.py) | the body tests behind the chart above |
| [`train/`](train) | the trainers: `python train/assemble.py gb OUT.py` packs one into a single file for a GPU machine |

[`tests/test_action_model.py`](../tests/test_action_model.py) checks that the network, the example and the trainer still
work, and that the numbers in this file match the rows.
