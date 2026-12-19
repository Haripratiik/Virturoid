# Measuring the gap to your own robot

Every simulator is wrong about your robot somewhere. This path finds where, per joint, in radians, milliseconds and
newton-metres. It changes the model only where your log supports the change.

No number from this path comes from a physical robot yet. So far every log came from a simulated stand-in.

```mermaid
flowchart LR
    plan["<b>plan</b><br/>one joint at a time,<br/>inside its own limits"] --> robot["<b>your robot</b><br/>runs the plan"]
    robot --> log["<b>your log</b><br/>torque, current<br/>or position"]
    log --> gap["<b>the gap</b><br/>which joint, which<br/>parameter, how much"]
    gap --> fit["<b>the fit</b><br/>damping, inertia, friction,<br/>each with an interval"]
    fit -->|"tracks your log better,<br/>and no single number<br/>explains it"| apply["written to your model,<br/>undone in one call"]
    fit -->|"anything else"| hold["withheld,<br/>and the reason named"]
```

`calibrate_to_hardware` is the entry point for your agent. Each step is also a tool of its own.

| Step | Tool |
|---|---|
| 1. Plan the bench experiment | `plan_bench_experiment` |
| 2. Run it on your robot, or on a stand-in | your bench, or `simulate_bench_log` |
| 3. Measure the gap | `measure_sim_to_real_gap` |
| 4. Fit the joints | `fit_actuators` |
| 5. See what is attached, or take it out | `calibration_status`, with `revert: true` to undo |

## The experiment

A short sequence of commands, one joint at a time. Amplitudes stay inside each joint's declared limits. Frequencies stay
inside what the datasheet says its motor can do. A joint that cannot be moved safely is reported and not commanded.

## Reading the gap

- **Where the torque goes.** Your commands are replayed in the simulator to compare trajectories. Then the simulator's own
  inverse dynamics are subtracted from your measured torque, and what remains is traced back to joints and parameters.
- **Delay** is read from the applied torque in your log against the control law the plan shipped. No dynamics model is
  involved, so the answer holds even if the fit does not.
- **What a log needs.** Torque is best. A current log is converted with the motor's datasheet constant, and says so. From
  positions alone, the torque is recovered by inverse dynamics.

## The fit, and when it declines

Each joint gets a viscous damping, a reflected inertia and a dry friction, each with a confidence interval. Four things
stop a number from reaching your model:

| It is withheld when | Because |
|---|---|
| the experiment never loaded that parameter | a guess is not a measurement |
| the fit does not track your log better than before | it changed the model without improving it |
| one number explains the log as well as all the joint parameters do | that points at a wrong gear ratio, torque constant or inertia, so you are sent to the drivetrain or the CAD |
| the log itself is not physically plausible | no verdict can be built on it |

The third rule matters most. A wrong gear ratio is partly absorbed by damping and friction, so a wrong fit can improve
tracking and look right. Raising the bar does not help: a correct fit was measured below a wrong one. So the engine
replays your old model with a single scaled gear, and declines when that does as well.

Every applied calibration stores the values it replaced, and one call takes it out again.

## What it cannot see

Every verdict, pass or fail, carries a field called `what_this_gate_does_not_catch`. Two entries matter most: a drivetrain
error on top of a real change in friction, and an error in only some of the joints.

The three joint parameters are written into your model. The measured delay is only reported, because MuJoCo has no
transport delay to write it into.

## No hardware yet?

The same journey runs against a deliberately altered copy of the model. Every result is labelled as a simulation. That
tests the pipeline and the estimator. It does not test the physics, because both sides are MuJoCo.

Have a robot and want to run the first real log? [Open an issue](https://github.com/Haripratiik/Virturoid/issues).
