# Driving Virturoid from your own agent

Virturoid is an MCP server. Your agent (Claude Code, Claude Desktop, Codex or any other MCP client) does the thinking on
your subscription, and Virturoid does the robotics and the physics.

```bash
claude mcp add virturoid -- python -m virturoid.mcp_server     # Claude Code
python -m virturoid.mcp_server                                  # any other client, over stdio
```

Use the Python of the environment you installed Virturoid in. If your client starts it from somewhere else, give the full
path, for example `.venv/bin/python`.

## Things to ask for

- *"Design a six-legged robot that can carry a camera over rough ground, check that it walks, and show me a picture."*
- *"Import the robot in ~/robots/go2, make it carry 3 kg, check that it still walks, and export it for ROS 2."*
- *"This arm should sort red and blue blocks. Build the scene, run the task and tell me what went wrong."*
- *"Plan a bench experiment for this robot, then measure how far the simulator is from my log."*

## The sixteen tools in the menu

```mermaid
flowchart LR
    subgraph get["get a robot"]
        a1["get_design_schema,<br/>submit_design"]
        a2["ingest_project"]
    end
    subgraph look["look at it"]
        b1["get_robot, render_view,<br/>critique_design"]
    end
    subgraph work["work on it"]
        c1["edit_robot"]
        c2["train_held, get_job"]
        c3["create_scene, run_task"]
    end
    subgraph prove["prove it"]
        d1["verify_robot"]
        d2["calibrate_to_hardware"]
    end
    get --> look --> work --> prove
    prove -->|"not good enough"| work
    prove --> e["export_held"]
```

| Tool | What it does |
|---|---|
| `get_design_schema` | Teaches your agent the language for describing a robot body, with two worked examples |
| `submit_design` | Compiles the body your agent wrote, or returns an error that says what to change |
| `ingest_project` | Brings in an existing robot from a folder or a zip: URDF or MJCF, parts list, CAD, a description |
| `get_robot` | A short summary: kind of robot, limbs, height, mass |
| `critique_design` | A picture with findings on engineering, anatomy and contact |
| `render_view` | Draws the robot, either as it looks or as the physics sees it |
| `edit_robot` | Changes one thing at a time, returns what changed, and can be undone |
| `train_held` | Fits a controller to this body. Returns a job to poll |
| `get_job` | Progress and result of a job |
| `create_scene` | Builds a scene for a task: warehouse, house, kitchen, lab or yard |
| `run_task` | Takes a goal in plain language, plans skills for it, runs them in physics and scores the goal |
| `verify_robot` | The verdict on how it walks, with the measurements and a GIF |
| `calibrate_to_hardware` | Measures and closes the gap to a physical robot. See [sim_to_real.md](sim_to_real.md) |
| `export_held` | Writes MJCF, URDF, CAD, ROS 2, the parts list, OpenUSD or an Isaac Lab package |
| `recall_knowledge` | What worked on robots like this one |
| `llm_spend` | How many language-model calls Virturoid itself has made. After an agent's session it should read zero |

## The other fifty-nine

They can all be called by name. `list_tools` returns each one with its arguments.

| For | Tools |
|---|---|
| Building | `create_robot`, `build_robot`, `evaluate_robot`, `evaluate_held`, `design_search`, `start_training` |
| Measuring and checking a body | `probe_robot`, `assert_design`, `diagnose_body`, `describe_robot`, `interpret_prompt` |
| Editing | `edit_ops`, `scope_amend`, `undo_robot`, `list_parts`, `part_specs`, `pin_part` |
| Gaits and rewards | `simulate_gait`, `learn_gait`, `adapt_gait`, `apply_gait`, `flywheel_hints`, `train_reward` |
| Tasks and scenes | `list_skills`, `submit_task`, `submit_scene_spec`, `edit_scene`, `ask_episode`, `classify_failure` |
| Bringing things in | `inspect_project_bundle`, `import_robot_model`, `import_bom`, `import_cad`, `import_controller_interface`, `import_dataset` |
| Your own controller | `adopt_control_script`, `sandbox_policy`, `import_onnx_policy` |
| Training plans and data | `plan_training`, `amplify_demonstrations`, `train_camera_policy`, `check_perception_leakage` |
| What ships with the robot | `generate_control_scripts`, `generate_fusion`, `export_isaac` |
| Sim to real | `plan_bench_experiment`, `simulate_bench_log`, `measure_sim_to_real_gap`, `fit_actuators`, `calibration_status`, `sim_to_real_transfer` |
| Memory | `search_memory`, `nearest_bodies`, `design_brain`, `recall_shape_word`, `bank_shape_word`, `data_dividends` |
| The platform | `list_tools`, `capabilities` |

## What every tool promises

- **It says which robot it is talking about.** If your model could not be imported and a body was generated instead, the
  answer starts with that.
- **A verdict comes with its numbers**, and with what it does not cover.
- **It refuses in words.** A payload the motors cannot carry or a task the body cannot do comes back as a reason.
- **It spends nothing of its own.** `VIRTUROID_NO_INTERNAL_LLM=1` switches off every language-model call Virturoid could
  make, and the agent loop is tested with it set.

Driving the action model live is separate for now. How to connect an agent to it is in
[action_model/README.md](../action_model/README.md#2-the-live-runtime).
