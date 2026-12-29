# Hardware Safety & Emergency Stop

Read this document before enabling motors or dexterous hands on a physical Unitree H2.

## Mandatory Pre-Run Rules

1. **Overhead Safety Harness Required**: Always run live motion replay or teleoperation under an overhead gantry/harness with a clear workspace and a human spotter.
2. **Universal Hardware E-Stop**: Keep a paired Unitree wireless gamepad powered on. Pressing **Select** immediately enters passive damping (`kp = 0, kd = 8`) in **every** controller mode, including `./h2wbc replay --keyboard` and PICO teleoperation.
3. **Explicit Operator Arming**: Motors remain in passive/idle state until the operator explicitly presses **Start** / **`]`** (replay) or **A+B+X+Y** (teleop).
4. **Clean Signal Shutdown**: Sending `Ctrl-C` (`SIGINT`), `SIGTERM`, `SIGHUP`, or pressing terminal `O` commands passive damping before exiting.
5. **No Mid-Clip Motion Switching**: In replay mode, `Previous`, `Next`, and `Restart` are ignored while a clip is actively playing to avoid large reference discontinuities; wait for the clip to finish before switching.
6. **Never `kill -9` the Holographic / Hand Stack**: Force-killing `xvi_teleop` can leave Wuji Hand 2 joints enabled. Always stop via `./h2wbc holo down` (SIGTERM-only, waits up to 30 s and verifies `STOPPED stop_confirmed=True`).
7. **Single-Owner Hand Lock**: Both bare-hand mode (`./h2wbc teleop wuji`) and controller-grasp mode (`./h2wbc holo up hands-only`) share the same exclusive lock file (`/tmp/xvi-h2-wbc-wuji-<user>.lock`) so two processes cannot drive the hands simultaneously.

## Ankle Roll Thermal Protection (`H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD`)

`configs/control_env.json` sets `"H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD": "0.08"` by default across both replay and teleoperation. Verify `ankle_roll_err_clamp_rad=0.08` in the controller startup output before every live session:

- **Known Policy Bias (Do Not Disable for This Policy)**: The released WBC policy exhibits a persistent stance bias on the left ankle roll joint (confirmed across two different Unitree H2 robots, whereas earlier policies stayed cool on the same hardware). Without the clamp, continuous left ankle roll stall torque drove motor temperature up to **127 °C** across 7 teleoperation sessions; with the `±0.08 rad` tracking-error clamp enabled (applied symmetrically to both ankle roll joints, indices 4 and 10), motor temperatures stayed at **≤ 43 °C** across four clamped real-robot teleoperation sessions (3–30 min, zero falls) and **≤ 48 °C** across a full unified motion replay pass (zero falls).
- **Override**: Keep `"H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD": "0.08"` enabled for this policy. Only override (`H2WBC_ANKLE_ROLL_ERR_CLAMP_RAD=0`) when evaluating a different policy that does not exhibit ankle bias, while monitoring motor temperatures closely.

## Spoken Speaker Alerts & Thermal Monitoring (`audio_thread`)

The C++ controller runs an onboard speaker alert thread (via Unitree SDK2 `AudioClient`) covering all **31 H2 joints**:

- **Automatic High-Temperature Warning**: Triggers at `>= 90 °C` (winding or driver) and announces the overheating H2 joint name(s) over the robot speaker approximately every **5 seconds** (plus `[HighTemp]` in the terminal every ~1 s) until the joint cools below `85 °C`.
- **Motor Fault, Data-Loss & Late-State Alerts**: Announces newly faulted H2 joint names (from `ErrorMonitor`), teleop streaming data dropouts (`>= 400 ms` debounced), and late `LowState` telemetry.
- **Manual Top-3 Temperature Query**: Press **`H`** (replay keyboard mode) or **`F`** (teleop terminal) to print all 31 H2 motor temperatures and speak `"Hottest motors: ..."` for the top 3 hottest joints.

## High-Velocity Safety Cutoff

The C++ controller enforces a 35 rad/s joint-velocity safety cutoff (`GatherRobotStateToLogger`). If a sensor glitch or impact trips this threshold, the controller immediately enters passive damping and logs the triggering joint index.
