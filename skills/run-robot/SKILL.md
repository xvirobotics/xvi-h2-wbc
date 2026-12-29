---
name: run-robot
description: Hand over XVI-H2-WBC to the person operating the robot. Starting order, buttons, how to stop, and where the logs are, for motion replay and teleoperation. Use before any command that moves the robot.
---

# Running the robot

**An agent never runs the commands in this skill.** Give them to the person at the robot, together with the stop control.

## Before every start

- Robot on a harness, feet touching the floor, floor clear, nobody within its reach.
- Unitree's own motion program is not controlling the robot; no other controller is running.
- The operator holds the stop control and has said so.
- Ankles are cool. Check temperatures between runs (`H` in replay or keyboard mode).

## Stop

| Where | Action |
|---|---|
| Unitree gamepad | **Select** |
| Terminal of the controller | **O** |
| PICO | **A+B+X+Y** together |

All three switch to damping: the robot goes soft and **sinks down**, so the harness must hold it.
Ctrl+C, `SIGTERM`, and `SIGHUP` also trigger damping shutdown, though Select / `O` / `A+B+X+Y` remain the primary stops.

## Motion replay + Gamepad Locomotion Planner

`./h2wbc replay --list`, then `./h2wbc replay <clip>` (unified GPU `PLANNER ↔ REPLAY` with Unitree gamepad), `./h2wbc replay --no-planner <clip>` (static gamepad replay), or `./h2wbc replay --keyboard <clip>` (Unitree Select still e-stops in `--keyboard` mode).
First runs: `squat`, `lunge`, one at a time. Then `dance`, which loads the ankles more.

| Action | Gamepad (`./h2wbc replay`) | Keyboard (`--keyboard`) |
|---|---|---|
| Start control (stand) | Start | `]` |
| Play clip | A | `T` |
| Reset to frame 0 (REPLAY) / Stand & settle (PLANNER) | B | `R` |
| Previous / next clip (or pre-select in PLANNER) | L1 / R1 | `P` / `N` |
| Toggle `REPLAY ↔ PLANNER` (walk/turn via L/R sticks) | X or F1 | — (`M` in replay-planner terminal) |
| Re-align heading | Y | `I` |
| Stop (damping) | Select | `O` |

Let a clip finish before choosing another one or toggling `PLANNER`.

## Teleoperation

Starting order: tracking service, `./h2wbc holo up <mode>` if the view or controller grasp is used, then one of
`./h2wbc teleop body`, `./h2wbc teleop holo`, `./h2wbc teleop hands`, `./h2wbc teleop wuji live`, `./h2wbc teleop wuji-holo live`.

1. Wait for `Init Done`. Stand upright with upper arms at your sides, forearms raised forward ~90° (palms facing
   inward), look straight ahead, and press **A+B+X+Y**: calibrates and starts PLANNER, standing.
2. **A+B** allows walking, **X+Y** returns to standing. Left stick: direction and speed. Right stick: turning.
3. **A+X** switches between PLANNER and POSE (your body drives the robot). Before switching: release the sticks, stand
   still, and match your posture to the robot's current pose.
4. In POSE, hold the left menu button to pause. Before releasing left menu to resume, match your body and arm posture
   to the robot's held pose (resuming from pause does not run the 2.0 s mode-transition blend).
5. **A+B+X+Y** again stops with damping.

First session: 2 minutes standing and slow walking without hands. Then POSE. Add the hands last.

Order for stopping: controller first, then `./h2wbc holo down`.

## Logs

- `logs/<UTC time>-...`: controller, one folder per start
- `runs/`: teleoperation sessions
- `~/.local/state/xvi-teleop/h2ctl_up.log`: view, neck and hands
