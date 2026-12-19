# Scripts

Run them from the repo root, with the environment from the [README](../README.md#try-it) active. Each file starts with a
few lines that say what it does and how to call it.

## Start here

| Script | What it does |
|---|---|
| [`run_mvp_demo.py`](run_mvp_demo.py) | Builds robots from sentences, verifies each one and writes a gallery page. `--mini` builds two |
| [`demo_ingest_customer.py`](demo_ingest_customer.py) | Takes in a folder with a robot and its controller, tunes the controller, changes the robot, tunes again |
| [`run_ui.py`](run_ui.py) | Starts the Studio app, in the browser with `--ui studio --web` |
| [`virturoid_mcp.py`](virturoid_mcp.py) | The tools for an AI agent, the same server as `python -m virturoid.mcp_server` |

## Checking and measuring

| Script | What it does |
|---|---|
| [`ci_gate.py`](ci_gate.py) | The tests every change must pass. `list` shows the failure each one exists to catch |
| [`suite_parts.py`](suite_parts.py) | Splits the full test suite into parts that take about as long, for `python -m pytest --part 2/5` and for CI |
| [`design_bench.py`](design_bench.py) | Scores designs for a fixed set of prompts, family by family |
| [`verify_gait.py`](verify_gait.py) | Judges a walk over the whole run, and renders it |
| [`audit_gait_bank.py`](audit_gait_bank.py), [`bank_provenance.py`](bank_provenance.py), [`moat_status.py`](moat_status.py) | What is in the memory, where it came from and whether it still works |
| [`embedding_scorecard.py`](embedding_scorecard.py), [`eval_morph_transfer.py`](eval_morph_transfer.py) | Whether a similar body really makes a good starting point |
| [`smoke_test.py`](smoke_test.py) | A quick offline check that everything starts |

## Training

| Script | What it does |
|---|---|
| [`mjx_morph_ppo.py`](mjx_morph_ppo.py), [`mjx_morph_attention.py`](mjx_morph_attention.py), [`mjx_morph_vel.py`](mjx_morph_vel.py) | Walking policies for composed bodies, on a GPU |
| [`mjx_residual_push.py`](mjx_residual_push.py), [`mjx_residual_grasp.py`](mjx_residual_grasp.py), [`mjx_reach_train.py`](mjx_reach_train.py) | Pushing, grasping and reaching |
| [`train_gene_gnn.py`](train_gene_gnn.py), [`generate_surrogate_data.py`](generate_surrogate_data.py) | The network that predicts how well a design will do |
| [`flywheel_runner.py`](flywheel_runner.py), [`corpus_factory_night.py`](corpus_factory_night.py) | Many builds in a row, so the memory has something to learn from |

The action model is trained from its own folder: [`action_model/`](../action_model/README.md).

## Pictures

[`render_readme_images.py`](render_readme_images.py) draws the README's robots from the current generator.
[`walk_filmstrip.py`](walk_filmstrip.py) and [`inspect_robot.py`](inspect_robot.py) show one robot in detail.

## Everything else

Files named `*_probe.py`, `*_check.py` or starting with `_` answered one question once and are kept so the answer can be
checked. `overhaul/` and `overhaul2/` hold body generators that were compared and not adopted. `ops/` and `gpu_box/`
run long jobs on a separate machine.
