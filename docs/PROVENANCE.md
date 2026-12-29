# Provenance & Third-Party Inventory

| Component | Path | Origin & License |
|---|---|---|
| C++20 WBC Controller & DDS Runtime | `cpp/src/h2/h2_deploy_onnx_ref/`, `cpp/src/TRTInference/` | Adapted by XVI Robotics from NVIDIA `GR00T-WholeBodyControl` (Apache-2.0; upstream texts in `licenses/NVIDIA-GR00T-WBC-*.txt`) |
| Unitree SDK2 | `cpp/thirdparty/unitree_sdk2/` (git submodule @ `74e915b6`) | Unitree Robotics (`https://github.com/unitreerobotics/unitree_sdk2`, BSD-3-Clause) |
| H2 Multi-Encoder WBC Policy | `models/h2_wbc/*.onnx` | Trained by XVI Robotics ([`MITNC-1.1`](../LICENSE)) on H2-retargeted motion data from BONES-SEED (Motion Data by Bones Studio); raw dataset not included |
| H2 Locomotion Planner Runtime & Weights | `runtime/planner/`, `models/planner/` | 3-stage MaskGIT architecture & runtime adapted from NVIDIA [MotionBricks](https://github.com/NVlabs/motionbricks) / `GR00T-WholeBodyControl` (Apache-2.0 code) with C++ TensorRT FP16 wrapper (`trt_wrapper.cpp`). `models/planner/h2_locomotion_planner.onnx` is trained/fine-tuned on Unitree H2 retargeted locomotion trajectories and distributed under the **NVIDIA Open Model License Agreement** (`licenses/NVIDIA-Open-Model-License.txt`). `models/planner/h2_ref_bank.npz` is a retargeted H2 locomotion bank (not Apache-2.0) |
| Reference Motions | `reference/{squat,lunge,dance}/` | Retargeted by XVI Robotics from Motion Data by Bones Studio (<https://bones.studio/>) for reference motion replay; not covered by MITNC-1.1 or Apache-2.0 (see `reference/README.md`) |
| PICO Full-Body Teleop & SMPL FK | `runtime/h2wbc_teleop/`, `runtime/sidecar/`, `runtime/integration/` | Adapted by XVI Robotics from NVIDIA `GR00T-WholeBodyControl` (Apache-2.0) |
| XRoboToolkit PC Runtime & Python SDK | `runtime/sidecar/xr/lib/libPXREARobotSDK.so`, `runtime/sidecar/xr/python/`, `runtime/hands/build/` | Official NVIDIA / XRoboToolkit v1.0.0 prebuilt runtime (`libPXREARobotSDK.so`, Apache-2.0 / MIT; `licenses/XRoboToolkit.LICENSE`) |
| Wuji Hand 2 SDK & Driver | `.deps/wuji_sdk/` (PyPI), `runtime/hands/` | Wuji Tech `wuji-sdk==2026.11.9` installed from PyPI with SHA-256 check (MIT; `licenses/wuji-sdk.LICENSE`) + XVI Robotics safe position/torque wrapper |
| Holographic Stereo FPV, Head Follow & Recorder | `runtime/xvi_teleop/`, `scripts/holo/` | XVI Robotics ([`MITNC-1.1`](../LICENSE)) |
| Unitree H2 URDF / MJCF / STL Models | `runtime/planner/assets/h2_description/`, `runtime/h2wbc_teleop/data/assets/robot_description/urdf/h2/` | Unitree Robotics (`unitree_ros`, BSD-3-Clause) |
| Embedded C++ Utilities (`cnpy`, `picosha2`, `xml.h`) | `cpp/src/h2/h2_deploy_onnx_ref/{include/cnpy.h,src/cnpy.cpp,include/xml.h}`, `cpp/src/TRTInference/picosha2.h` | Carl Rogers (`cnpy`, MIT — `licenses/cnpy.LICENSE`); okdshin (`picosha2`, MIT); Vlad Krupinskii (`xml.h`, MIT) |
| Geometric Transforms & SMPL Skeleton Metadata | `runtime/h2wbc_teleop/trl/utils/kornia_transform.py`, `runtime/h2wbc_teleop/data/human/human_joints_info.pkl` | Adapted via NVIDIA `GR00T-WholeBodyControl` from Kornia / SMPL utilities (Apache-2.0) |
| Agent Guide, Skills & Unified CLI | `AGENTS.md`, `skills/`, `h2wbc`, `runtime/cli/` | XVI Robotics ([`MITNC-1.1`](../LICENSE)) |
