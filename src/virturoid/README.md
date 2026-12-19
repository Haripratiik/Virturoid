# Inside the simulator

This page is for reading and changing the code: how one robot moves through it, where each stage lives, and where to add
something. What every stage promises and refuses is in [guide/simulator.md](../../guide/simulator.md).

![Virturoid pipeline: from a prompt to a trained, buildable robot](../../assets/architecture.svg)

## One robot, start to finish

Every stage passes the same record along: a `RobotGene` from [`schemas/gene.py`](schemas/gene.py). It is a tree of
segments joined by typed joints, and it carries its materials, its parts and where each number came from. This script
needs no API key and no GPU:

```python
from virturoid.services.bom_builder import build_bom
from virturoid.services.gait_flywheel import fit_gait_for_body
from virturoid.services.gene_build import ground_and_repair
from virturoid.services.gene_compiler import compile_gene_to_mjcf
from virturoid.services.morphology_composer import compose_robot
import mujoco

dog = compose_robot("a robot dog")                   # a body with 20 segments
ground_and_repair(dog)                               # real materials, masses and motors, changed in place
parts = build_bom(dog)["lines"]                      # the parts list
model = mujoco.MjModel.from_xml_string(compile_gene_to_mjcf(dog))
print(model.nu, "motors,", round(model.body_mass.sum(), 2), "kg")       # 14 motors, 12.96 kg

fit = fit_gait_for_body(dog, bank=False)             # a gait of its own, searched in physics: one to two minutes
print(fit["verdict"], fit["forward_m"], "m")         # CREDIBLE WALK 5.186 m
```

To start from a robot you already have, replace the first line:

```python
from virturoid.services.robot_import import import_robot
dog = import_robot("path/to/robot.urdf")["gene"]     # "warnings" in the same result says what was guessed or dropped
```

## Where things are

| Folder or file | What is in it |
|---|---|
| [`schemas/`](schemas) | Typed records that check themselves: robots, parts, CAD, scenes, tasks, rewards, verdicts |
| [`services/`](services) | The engine, about 310 modules. Each one takes records and returns records or files |
| [`services/sysid/`](services/sysid) | Sim to real: plan the experiment, read the log, measure the gap, fit, undo |
| [`mcp_server.py`](mcp_server.py) | Serves the agent tools over MCP |
| [`ui_server.py`](ui_server.py) | Serves the Studio app, whose source is in [`frontend/`](../../frontend) |
| `build.py`, `compose.py`, `import_robot.py`, `autobuild.py`, `mvp.py` | The command-line programs, listed in [guide/usage.md](../../guide/usage.md) |
| [`fixtures/`](fixtures), [`data/`](data) | The curated parts and starter bodies that make a build work offline |

## The engine, stage by stage

All of these are in [`services/`](services).

| Stage | Start reading at |
|---|---|
| A robot comes in | `robot_import.py`, and `input_classifier.py` for whole project folders |
| A sentence becomes a body | `anatomy_designer.py` asks a language model for a graph of parts, `morphology_composer.py` writes one offline, `anatomy_compiler.py` turns either into a gene |
| The body gets real numbers | `gene_build.py`, `grounded_physics.py`, `component_catalog.py`, `bom_builder.py`, and `bom_certificate.py`, which asks whether those motors could really have made the motion |
| A gene becomes a model | `gene_compiler.py` for MuJoCo, `gene_urdf.py` for URDF, `cad_geometry.py` for STEP and STL |
| It learns to walk | `morph_policy.py` holds the gait and its rollout, `gait_search.py` searches its numbers, `gait_flywheel.py` starts from the memory and decides what to adopt |
| The walk is judged | `gait_quality.py`. Nothing that searches or trains may credit itself with a walk: it asks here |
| It learns on a GPU | `gpu_trainer.py`, `learn_locomotion.py`, and `reward_loop.py` for rewards an agent writes |
| It gets a task | `task_proposer.py`, `task_verifier.py`, `task_executor.py`, with the skills in `capability_registry.py` |
| It gets a scene | `scene_generator.py`, `scene_themes.py`, `scene_validity.py` |
| It is edited | `edit_operators.py`, with undo in `session_state.py` |
| It is remembered | `memory_db.py`, `morphology_embedding.py`, `robotics_vector_memory.py`, `gait_hints.py` |
| It is exported | `readiness_ledger.py` is the gate. Then `ros2_exporter.py`, `control_script_compiler.py`, `sensor_fusion_compiler.py`, `usd_exporter.py` and `isaac_lab_exporter.py` |
| An agent drives it | `agent_tools.py` finds and calls every tool. The tools are in `agent_design_tools.py`, `ai_native_tools.py`, `input_training_tools.py` and `sysid/tools.py` |

## Adding something

| To add | Do this |
|---|---|
| A motor, a sensor or a material | Add a row to `component_catalog.py` with the numbers from its datasheet. The parts list, the mass and the motor sizing follow from it |
| A skill that tasks can use | Add a `SkillSignature` to `REGISTRY` in `capability_registry.py`: which bodies can run it, which facts it can establish, and the function that runs it in physics |
| A tool for agents | Add an entry to the tool table of the module it belongs to: a description, a JSON schema and a handler. Say in the result what was refused or left out |
| A rule that must keep holding | Write the test first and watch it fail. If every change has to pass it, add it to [`scripts/ci_gate.py`](../../scripts/ci_gate.py) with the defect it was written for |

## Two things that surprise people

- **Import `virturoid` before `mujoco`.** MuJoCo decides how it draws at the moment it is first imported. On a Linux
  machine with no display, the wrong order leaves you without pictures.
- **The memory is a file in `build/memory/`.** Set `VIRTUROID_MEMORY_DIR` to another folder for an experiment, and what
  you try will not be stored next to your real results. The tests do this for themselves.

## Tests

The 420 modules in [`tests/`](../../tests) are named after what they guard. `python scripts/ci_gate.py list` prints the 28
that can block a change, each with the defect it was written for. Run the fast ones before you push:

```bash
pip install -e ".[sim,test,web,isaac]" "jax>=0.4"
python scripts/ci_gate.py run --tier fast
```
