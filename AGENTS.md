# XVI-H2-WBC: guide for coding agents

Whole-body control for the Unitree H2 and H2-Plus: motion replay, PICO teleoperation, holographic first-person view and
Wuji Hand 2 control. This file and `skills/` are enough to set it up. Read this file first, then only the skill you need.

## What a user can run

| Feature | Command | Extra hardware | Skills |
|---|---|---|---|
| Motion replay | `./h2wbc replay <clip>` | none | setup-h2plus, run-robot |
| Body teleoperation | `./h2wbc teleop body` | PICO | + pico-headset |
| Holographic view + head follow | `./h2wbc holo up full`, then `./h2wbc teleop holo` | + head stereo camera | + stereo-camera |
| Controller grasp | `./h2wbc holo up hands-only`, then `./h2wbc teleop hands` | + Wuji Hand 2 | + wuji-hand2 |
| Bare-hand gestures | `./h2wbc teleop wuji live` (with the view: `./h2wbc teleop wuji-holo live`) | + Wuji Hand 2 | + wuji-hand2 |

Hardware-verified in v1.0 on: **Unitree H2-Plus** with Jetson AGX Thor (JetPack 7.1, Ubuntu 24.04, Python 3.12, CUDA 13.0,
TensorRT 10.13), SENSING Astra S56C head camera, PICO 4 Ultra, Wuji Hand 2 firmware 3.0.0 to 3.3.0.

**No TensorRT / Standard Unitree H2 (`x86_64` PC2)**: `./h2wbc prepare` (`--backend auto`) and the locomotion planner
automatically fall back to **ONNX Runtime 1.22.0 CPU** (`--backend ort`, `0.0` exact 24-case parity; earlier H2 real-robot
builds validated ONNX CPU inference, while v1.0 unified hardware runs used H2-Plus Thor TensorRT). Follow Path B in
`skills/setup-h2plus/SKILL.md`, and note that GMSL2 stereo FPV (`holo up full`) requires Jetson AGX Thor. Anything else is
untested; say so.

## Rules

1. **Never start motors or hands yourself.** Do not run `./h2wbc replay` (except `--list`, `--dry-run`),
   `./h2wbc teleop body|hands|holo` (except `check`), `./h2wbc teleop wuji|wuji-holo live`, `./h2wbc holo head-bench`, or `./h2wbc holo up` with
   `hands-only` or `--hands-controller` (**this enables the hands as soon as they connect**).
   Prepare everything, then give the exact command to the person standing next to the robot.
2. Before that person runs it: robot on a harness, clear floor, one hand on the stop control (see `run-robot`).
3. **Show every `sudo` command and get a yes first.** Never flash the Jetson, never run
   `install.sh` in `~/.Unitree`, never edit files in `~/.Unitree`, never reboot without asking.
4. Calibration and hand serial numbers belong to one robot. Never copy them from another robot, an example or a log.
5. Never `kill -9` the holographic runtime. A killed runtime can leave a hand enabled. Use `./h2wbc holo down`.
6. Files listed in `configs/manifest.json` are checked at every start. After an intended edit run
   `python3 scripts/update_manifest.py`, then `./h2wbc prepare --keep-engines`.
7. Do not commit or upload `host.env`, `logs/`, `runs/` or recordings.

## Order of work

1. Ask which features the user wants and which hardware is connected.
2. `./h2wbc check` (read-only). It lists what is missing and which skill fixes it.
3. Follow `skills/setup-h2plus/SKILL.md`, then the skills for the chosen features.
4. Run the motor-free checks in each skill. Report real output; do not call anything working that was not run.
5. Hand over with `skills/run-robot/SKILL.md`.

## Skills

| Skill | Use it for |
|---|---|
| `skills/setup-h2plus` | host packages, build, TensorRT or ONNX CPU fallback, `host.env`, PICO service |
| `skills/stereo-camera` | head camera driver, calibration, streaming, picture problems |
| `skills/wuji-hand2` | hand network, serial numbers, SDK check, first enable, faults |
| `skills/pico-headset` | headset app, trackers, connecting to the robot |
| `skills/run-robot` | starting order, buttons, stopping, logs |
| `skills/motion-replay` | run and score reference motion replay clips (`squat`, `lunge`, `dance`) |

## Where things are

- `configs/xvi-teleop/teleop.h2-*.json`: one file per `./h2wbc holo up` mode (resolution, bitrate, neck limits, ports)
- `configs/control_env.json`: controller settings
- `host.env`: this robot's paths, serial numbers, addresses (created by the installer, not in git)
- `models/`, `models/planner/`, `reference/`: policy, planner, motion clips
- `logs/`, `runs/`, `~/.local/state/xvi-teleop/`: controller, session and holographic logs
