# Using Virturoid

- [Install](#install)
- [The demos](#the-demos)
- [Virturoid Studio, the app](#virturoid-studio-the-app)
- [The command line](#the-command-line)
- [Long builds](#long-builds)
- [Settings](#settings)

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Haripratiik/Virturoid.git && cd Virturoid
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[sim]"
```

That is the install to start with. Two clean installs on a Windows laptop took 159 and 223 seconds and about 700 MB, most
of it OpenCascade, which is what makes the CAD real.

Add extras when you need them:

| Extra | Brings | For |
|---|---|---|
| `sim` | MuJoCo, Pillow, build123d, PyYAML | **Start here.** Physics, verdicts, renders, CAD |
| `desktop` | PySide6, pywebview | Studio in its own window instead of a browser tab |
| `web` | FastAPI, uvicorn | The FastAPI web app. Studio does not need it |
| `rl` | JAX, PyTorch | GPU training |
| `isaac` | usd-core | The OpenUSD and Isaac Lab hand-off |
| `llm` | openai, anthropic, requests | Letting a language model design bodies without an agent |
| `test` | pytest, and the HTTP client the web app's tests use | Running the tests |
| `all` | Everything above but `test` | Several GB |

The package lives in `src/`, so `import virturoid` needs the install, or `PYTHONPATH=src`. The core alone
(`pip install -e .`) needs only NumPy and gives you the library and the commands.

To try only the action model, `pip install mujoco numpy pillow` is enough for its demo.

## The demos

**The action model**, under a minute:

```bash
python action_model/demo.py
```

It prints what the robot did and draws two GIFs in `action_model/runs/demo/`. The live runtime, with a fixed plan or with
your own agent driving, is in [action_model/README.md](../action_model/README.md#2-the-live-runtime).

**The simulator**, two robots from two sentences:

```bash
python scripts/run_mvp_demo.py --mini      # writes build/demo/index.html
```

Four timed runs took 144, 212, 336 and 579 seconds. Almost all of it is one step: searching for a gait that fits the
quadruped, against a verdict that can see it fall. The run reports what it is doing as it goes:

```
[0:00]    [1/2] a quadruped robot dog
[0:00]       create_robot ... (compose -> ground the mass -> fit an operating point to THIS body ...)
[0:15]         ... still running: create_robot (15s)
[2:10]       done verify_robot (quick) in 1.0s
[2:10]    -> CREDIBLE WALK  (130.4s for this robot)
```

The page shows every robot with the verdict it earned, including the ones that fail.

| Option | Does |
|---|---|
| *(no `--mini`)* | Seven robots and a comparison of three quadrupeds from the same family, about 12 minutes |
| `--no-compare`, `--no-learn` | Leave out the comparison, or the learning passes |
| `--llm` | Let the configured language model design the bodies. The same prompt can then give a different body each time: 1 of 5 repeated prompts gave the same outcome |

**A robot you already have**, from a folder with a model, a parts list, CAD, a description and a controller:

```bash
python scripts/demo_ingest_customer.py
```

It runs the controller that came with the robot, tunes it, puts 2 kg on the robot's back and does both again. The first
run also builds a quadruped to play the part of your robot, which takes a few minutes. After that it takes about two, and
prints this:

| Distance walked | Its own controller | After tuning |
|---|---|---|
| As imported, 13.0 kg | 1.02 m | 1.56 m |
| With 2 kg on its back | 0.33 m | 1.33 m |

## Virturoid Studio, the app

```bash
python scripts/run_ui.py --ui studio --web --port 8765     # http://127.0.0.1:8765/studio/
python scripts/run_ui.py --ui studio                       # in its own window, needs the desktop extra
```

A fresh clone opens with four demo robots: `arm_sort`, `dog_walk`, `hexapod_walk` and `humanoid`. Most read `UNVERIFIED`
until you verify them. Describe a robot to the assistant and it is built in the 3D view. **Episode** replays the motion,
**Memory** shows how robots relate across builds, and **Analysis** has the measurements.

The built app is committed, so you need no npm. To change it, work in [`frontend/`](../frontend):

```bash
cd frontend && npm install && npm run dev      # http://localhost:5173/studio/, next to the server above
npm run build                                  # what the server ships
```

The older build console is at `/legacy`. [`site/`](../site) is the marketing site and not part of the app.

## The command line

```bash
# Compose a robot, tune its body in physics, and measure it on its task
python -m virturoid.compose --offline-template --prompt "warehouse arm to move 2 kg boxes with 0.9 m reach" --co-design --evaluate --build build/arm

# From a sentence to a working simulated robot in one command
python -m virturoid.autobuild --prompt "a tabletop arm that sorts red and blue blocks into matching bins" --output build/sorter

# Build, train a controller, and export it with a runnable ROS 2 package
python -m virturoid.build --train --prompt "a tabletop arm that sorts blocks" --output build/arm_train

# Import a URDF or MJCF robot and get an editable one back
python -m virturoid.import_robot path/to/robot.urdf --save-gene build/imported/gene.json
```

`--offline-template` uses the built-in composer. Leave it out once a language model is [configured](#settings), and the
model designs the body.

Every build writes a whole package: the robot specification, the MuJoCo model, scenes, the parts list, CAD, the
controller and reports. Open `reports/index.html` in it.

Published URDFs often do not load in a strict simulator. The importer repairs what it can (materials, mesh paths), lists
every change, and keeps your link names and structure.

## Long builds

Fitting a gait can take minutes. Every stage says what it is doing, with a line every 15 seconds while it searches, and
tells you up front what a rollout costs on your robot. `gait_budget_s` and `gait_max_evals` set a limit. A search that
stopped early says so and is never reported as a finished one.

## Settings

Everything runs offline by default, and you can ignore this section until you want a language model without an agent.

```bash
cp .env.example .env
```

| Variable | Purpose |
|---|---|
| `VIRTUROID_LLM_BACKEND` | `off` (default), `openai`, `claude` or `local` |
| `OPENAI_API_KEY`, `VIRTUROID_OPENAI_MODEL` | Your key and model for `openai` |
| `ANTHROPIC_API_KEY`, `VIRTUROID_CLAUDE_MODEL` | Your key and model for `claude` |
| `VIRTUROID_LOCAL_LLM_URL`, `VIRTUROID_LOCAL_LLM_MODEL` | Address and model for `local`: Ollama, vLLM or any OpenAI-compatible server |
| `VIRTUROID_NO_INTERNAL_LLM` | `1` turns off every language-model call Virturoid could make itself |
| `VIRTUROID_GPU_SSH` | A GPU machine for training, as `user@host` |

The chat box in Studio has its own model, for free-form talk only. Building a robot from the chat box needs none of this.

| Variable | Purpose | Default |
|---|---|---|
| `VIRTUROID_ASSISTANT_PROVIDER` | The only provider so far is `ollama` | `ollama` |
| `VIRTUROID_ASSISTANT_MODEL` | The model it asks for | `llama3.2` |
| `OLLAMA_HOST` | Where Ollama runs | `http://127.0.0.1:11434` |

Your keys stay on your machine.
