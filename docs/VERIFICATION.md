# Motor-Free Verification Suite

Every command below runs **without enabling robot motors or Wuji Hand 2 actuators**.

## 1. Lint & Code Style

```bash
./h2wbc lint                # ruff==0.17.6 + black==26.10.1
```

## 2. Host Diagnostics & C++/TensorRT 24-Case Preflight

```bash
./h2wbc check               # Verify OS, JetPack, NIC, apt pkgs, calibration, hands (read-only)
./h2wbc prepare --backend auto --keep-engines --jobs 4
```

`./h2wbc prepare` compiles `h2_deploy_onnx_ref`, `h2_hardware_contract_test`, `h2_state_logger_test`, `libh2wbc_planner_trt.so`, and `libholo_gpu.so`, runs the 24-case golden inference parity probe (`token_within_tol=true`, `action_max_abs_diff < 2e-4`, `logger_on_off_bitexact=true`), and validates both `--mode teleop --dry-run` and `--mode replay --dry-run`.

## 3. Python Unit, Integration & Planner Replay Tests

```bash
# Holographic video, head kinematics, XR bus, and Wuji Hand 2 safety/lock tests
pytest runtime/xvi_teleop/tests -q

# Source gate, body pose guard, planner unit, PICO XRT hardening & gamepad planner tests
PYTHONNOUSERSITE=1 /usr/bin/python3 tests/test_source_gate.py
PYTHONNOUSERSITE=1 /usr/bin/python3 tests/test_body_pose_guard.py
pytest tests/test_planner_unit.py tests/test_pico_xrt_hardening.py tests/test_gamepad_replay_planner.py -q

# End-to-end synthetic 600-frame teleop & hand IK shadow replay
PYTHONNOUSERSITE=1 /usr/bin/python3 tests/check.py
PYTHONNOUSERSITE=1 /usr/bin/python3 tests/entry_replay.py

# Native H2 GPU TensorRT locomotion planner live ZMQ stress test
PYTHONNOUSERSITE=1 PYTHONPATH=.deps/planner /usr/bin/python3 tests/test_planner_replay.py --fast

# CLI launcher motor-free checks
./h2wbc replay --list
./h2wbc replay --dry-run squat
./h2wbc teleop body check
./h2wbc teleop holo check
./h2wbc teleop wuji check
./h2wbc teleop wuji-holo check
```
