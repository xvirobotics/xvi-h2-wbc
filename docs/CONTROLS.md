# Control & Keybinding Reference

## Gamepad Locomotion Planner and Motion Replay

`./h2wbc replay [clip]` starts the GPU locomotion planner alongside local reference motion replay (no PICO required). Use `--no-planner` for static offline gamepad replay without the planner sidecar.

### In `REPLAY` state (default after `Start`)

| Input | Action |
|---|---|
| **Start** (or terminal `]`) | Start control — enter RL standing hold at frame 0 of the selected clip |
| **A** (or terminal `T`) | Play clip to completion (captures live heading; pressing again while playing is ignored) |
| **B** (or terminal `R`) | Reset to frame 0, paused (ignored while clip is playing) |
| **L1 / R1** (or terminal `P` / `N`) | Previous / next reference clip (ignored while clip is playing) |
| **X** or **F1** (or terminal `M`) | Switch to **`PLANNER`** locomotion mode (ignored while clip is playing) |
| **Y** (or terminal `I`) | Re-align heading (recapture live IMU yaw, zero delta heading) |
| **D-pad Left / Right** (or terminal `Q` / `E`) | Turn heading left / right (`±0.1 rad` per press) |
| Terminal **`H`** / **`F`** | Print all 31 H2 motor temperatures & announce top-3 hottest motors over robot speaker |
| **Select** / Terminal **`O`** / **`Ctrl-C`** | **Universal hardware emergency stop** → immediate passive damping (`kp=0, kd=8`) & exit |

### In `PLANNER` state (toggled via `X` / `F1`)

| Input | Action |
|---|---|
| **Left Stick** | Omnidirectional walk & lateral strafe (`0.25–0.70 m/s` forward/back/strafe, matching PICO `PLANNER`; release to stand) |
| **Right Stick (Left / Right)** | Smooth yaw turn in place or while walking (`±0.55 rad/s`, matching PICO `PLANNER`) |
| **B** (or terminal `R`) | Immediate stand & settle at current heading |
| **L1 / R1** (or terminal `P` / `N`) | Pre-select next / previous reference clip (loaded automatically upon returning to `REPLAY`) |
| **X** or **F1** (or terminal `M`) | Command safe stand & settle, then return to **`REPLAY`** with live heading re-aligned |
| **Select** / Terminal **`O`** / **`Ctrl-C`** | **Universal hardware emergency stop** → immediate passive damping (`kp=0, kd=8`) & exit |

## Keyboard Motion Replay

Start static offline replay in keyboard mode with `./h2wbc replay --keyboard [clip]` (no planner sidecar).

| Key | Action |
|---|---|
| `]` | Start control — initialize PD standing posture |
| `T` | Play clip to completion (no mid-clip pause; pressing again while playing has no effect) |
| `R` | Back to frame 0, paused (only when clip is finished/paused) |
| `P` / `N` | Previous / next reference clip (only when clip is finished/paused) |
| `I` | Reset heading (recapture IMU yaw, zero delta heading) |
| `Q` / `E` | Turn heading left / right (`±0.1 rad` per press) |
| `H` | Print all 31 H2 motor temperatures & announce top-3 hottest motors over robot speaker |
| `O` / `Ctrl-C` | Immediate passive damping (`kp=0, kd=8`) & exit |
| Gamepad **Select** | **Always active** hardware e-stop even in `--keyboard` mode |

## PICO Whole-Body Teleoperation

Applies to `./h2wbc teleop body live`, `./h2wbc teleop hands live`, `./h2wbc teleop holo live`, `./h2wbc teleop wuji live`, and `./h2wbc teleop wuji-holo live`.

| Input | Action |
|---|---|
| **A + B + X + Y** | Calibrate & start `PLANNER` (press again to trigger damping exit) |
| **A + X** | Toggle `PLANNER` ↔ `POSE` (2.0 s smooth upper-body transition) |
| **A + B** | Enable walking (`0.25–0.70 m/s` omnidirectional) |
| **X + Y** | Return to idle standing |
| **Left Stick** | Omnidirectional velocity (forward/back/strafe) |
| **Right Stick** | Yaw turn rate |
| **Left Menu (hold)** | Pause while in `POSE` (release to resume) |
| **Grip / Trigger** (in `hands` / `holo` controller-grasp mode) | Continuous 0–1 finger close (`Grip` = index, `Trigger` = middle/ring/pinky, thumb coupled) |
| **Right Trigger hold 1.0 s** (in `wuji` / `wuji-holo` mode) | Authorize bare-hand gesture switching (release sticks/buttons for 0.5 s first, then set controllers down and bring bare hands into view; tap right trigger to reclaim) |
| **Unitree Select / Terminal `O` / `Ctrl-C`** | Immediate passive damping & exit (single PICO `X` does not exit) |

**Calibration & Mode-Switch Posture Notes:**

- **`A + B + X + Y` calibration posture**: Stand upright facing straight ahead with upper arms down at your sides, forearms raised forward ~90° (elbows bent, palms facing inward), and head level looking straight ahead before pressing `A + B + X + Y`.
- **Entering `POSE` (`A + X`) and resuming from `Left Menu` pause**: Before pressing `A + X` into `POSE` — and especially before releasing **Left Menu** pause while in `POSE` (resuming from pause does not run the 2.0 s `PLANNER ↔ POSE` mode-transition blend) — match your body and arm posture to the robot's current pose.
