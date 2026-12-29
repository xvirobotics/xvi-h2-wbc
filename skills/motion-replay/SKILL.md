---
name: motion-replay
description: Run and score Unitree H2 reference motion replay clips (squat, lunge, dance) using ./h2wbc replay and scripts/eval_replay_log.py. Use when verifying motion replay, adding custom clips, or computing tracking, completion, stumble, torque, and thermal metrics from controller logs.
---

# Reference Motion Replay

Three reference trajectories totaling 27.26 s @ 50 Hz (`squat`, `lunge`, `dance`) are bundled under `reference/`, retargeted to Unitree H2 from Bones Studio motion data (see `reference/README.md` for attribution and CSV schema).

## Rules

- **Never start motors yourself.** Run only `--list`, `--dry-run`, and log scoring. Hand live `./h2wbc replay` commands to the person standing next to the robot (harness attached, clear floor, stop control ready).

## 1. Pre-check (motor-free)

```bash
./h2wbc replay --list                 # must list: dance, lunge, squat
./h2wbc replay --dry-run squat        # checks MANIFEST, FINAL_PREFLIGHT, NIC, no competing controller
```

## 2. Run on robot (performed by operator at the robot)

Recommended ascending ankle-load order: `squat` -> `lunge` -> `dance`.

```bash
./h2wbc replay squat                  # live replay (gamepad Start to stand, A to play)
# Unitree gamepad: Start (stand) -> A (play) -> wait until clip finishes -> R1 (next) -> A (play)
# Emergency stop at any time: Select (gamepad), O (terminal), or Ctrl-C
```

Each run writes a timestamped session folder under `logs/<UTC>-h2-wbc-v1-replay-.../`.

## 3. Score a session log (read-only)

```bash
./h2wbc eval logs/<session-dir>          # Markdown summary table
./h2wbc eval logs/<session-dir> --json   # Machine-readable JSON
```

Reported metrics (full definitions in `docs/MOTION_REPLAY.md`):
- `completed` (`completion_ratio >= 0.95` and pelvis tilt `<= 55 deg`)
- `stumble_pct` (% frames with tilt `> 15 deg`, `||omega|| > 3.0 rad/s`, or mean lower-body error `> 0.35 rad`)
- `lower_mae_rad` / `lower_rmse_rad` (12 leg joints) and `upper_mae_rad` / `upper_rmse_rad` (3 waist + 14 arm joints)
- `ankle_roll_tau_p99_nm` / `ankle_roll_tau_max_nm` and `ankle_roll_temp_max_c` / `motor_temp_max_c`

## 4. Convert custom clips (optional)

```bash
python3 scripts/convert_motion_npy.py path/to/clip.npy --out reference
```
