<div align="center">

<a href="https://wbc.xvirobotics.com/"><img src="docs/assets/hero.webp" alt="XVI-H2-WBC: an H2 humanoid doing a backflip on the Moon with Earth behind it, in physics simulation" width="820"></a>

<br>

**Whole-body control, teleoperation, dexterous hands, and holographic view for Unitree H2 and H2-Plus.**

[**🌐 Project Page**](https://wbc.xvirobotics.com/) &nbsp;·&nbsp; [**🎬 Video**](https://x.com/XVIRobotics/status/2137916533561237546)

[![Release](https://img.shields.io/badge/Release-v1.0-D6C7F7?style=flat&labelColor=334155)](docs/CHANGELOG.md)
[![Robot](https://img.shields.io/badge/Robot-H2_%C2%B7_H2--Plus-A8D8EA?style=flat&labelColor=334155)](docs/GETTING_STARTED.md)
[![Runtime](https://img.shields.io/badge/Runtime-TensorRT_%C2%B7_ONNX-B5E4CA?style=flat&labelColor=334155)](docs/MODEL_CARD.md)
[![Stack](https://img.shields.io/badge/Stack-C%2B%2B20_%C2%B7_Python-F9CBB8?style=flat&labelColor=334155)](docs/VERIFICATION.md)
[![Agent](https://img.shields.io/badge/Agent-6_Skills-F4C2D7?style=flat&labelColor=334155)](AGENTS.md)
[![License](https://img.shields.io/badge/License-MITNC--1.1-F5E1A4?style=flat&labelColor=334155)](LICENSE)

</div>

---

## 🔥 News

- **`2026-12`** &nbsp;🎉 **v1.0** — Initial release for Unitree H2 & H2-Plus ([Changelog & Roadmap](docs/CHANGELOG.md)).

## ✨ Features

<p align="center">
  <a href="docs/CONTROLS.md#pico-whole-body-teleoperation"><img src="docs/assets/pose.webp" alt="Full-body pose: H2 side-steps together with its operator" width="256"></a>&nbsp;
  <a href="skills/wuji-hand2/SKILL.md"><img src="docs/assets/hands.webp" alt="Dexterous hands: operator and H2 touch the thumb to each finger in turn" width="256"></a>&nbsp;
  <a href="docs/HOLOGRAPHIC_TELEOP.md"><img src="docs/assets/holo.webp" alt="Holographic view: looking around and inspecting the robot’s own hands" width="256"></a>
</p>
<p align="center">
  <a href="docs/CONTROLS.md#gamepad-locomotion-planner-and-motion-replay"><img src="docs/assets/planner.webp" alt="Planner walking: H2 walking" width="256"></a>&nbsp;
  <a href="docs/MOTION_REPLAY.md"><img src="docs/assets/replay.webp" alt="Motion replay: H2 performing lunges" width="256"></a>&nbsp;
  <a href="docs/CHANGELOG.md#roadmap"><img src="docs/assets/agentic.webp" alt="Agentic simulation: loco-manipulation in Isaac Sim (coming soon)" width="256"></a>
</p>

| Feature | Capability | Hardware |
| :--- | :--- | :--- |
| [**Full-Body Pose**](docs/CONTROLS.md#pico-whole-body-teleoperation) | Whole-body tracking | H2 / H2-Plus · PICO + trackers |
| [**Dexterous Hands**](skills/wuji-hand2/SKILL.md) | Bare-hand gestures or controller 0–1 grasp | H2 / H2-Plus · PICO · **Wuji Hand 2 only** |
| [**Holographic View**](docs/HOLOGRAPHIC_TELEOP.md) | Dual-camera stereo FPV (`MechaPico`) + head follow | **H2-Plus only** (Thor stereo cam) · PICO |
| [**Planner Walking**](docs/CONTROLS.md#gamepad-locomotion-planner-and-motion-replay) | Omnidirectional walking (TRT GPU / ORT CPU) | H2 / H2-Plus (PICO or Unitree gamepad) |
| [**Motion Replay**](docs/MOTION_REPLAY.md) | Reference replay (`squat`, `lunge`, `dance`) | H2 / H2-Plus (Unitree gamepad / keyboard) |
| [**Agentic Simulation**](docs/CHANGELOG.md#roadmap) | Loco-manipulation in Isaac Sim | Physics simulation (coming soon) |

## 🚀 Quick Start

> [!NOTE]
> Always use an overhead harness, keep a Unitree gamepad ready (**Select** = e-stop, robot goes limp), and read [Safety & Interlocks](docs/SAFETY.md) before enabling motors or hands.

**Prerequisites:** [Miniforge](https://github.com/conda-forge/miniforge) (`conda` on `PATH`) · **H2-Plus**: JetPack 7.1 · **PICO modes**: PICO headset with [`MechaPico`](docs/PICO_APP.md) (+ waist/leg motion trackers for Full-Body Pose) · **Hands**: Wuji Hand 2 serials in `host.env` ([Getting Started](docs/GETTING_STARTED.md)).

**1. Install & Preflight**

```bash
# Clone with submodules (GitHub "Download ZIP" omits unitree_sdk2; no Git LFS needed)
git clone --recursive https://github.com/xvirobotics/xvi-h2-wbc.git && cd xvi-h2-wbc

# Install host deps & download v1.0 models (x86_64 H2: scripts/install_pc2_x86.sh)
bash scripts/install_thor.sh

# Build controller, engines (auto ORT CPU if no TensorRT), 24-case parity & check
./h2wbc prepare                     # offline x86_64: add --backend ort --skip-dry-run
./h2wbc check
```

**2. Run a Mode (pick one)**

Motion Replay & Planner Walking (Unitree gamepad — run `--dry-run` first):

```bash
./h2wbc replay --dry-run squat      # motor-free pre-check
```

```bash
./h2wbc replay squat                # live replay (clips: squat, lunge, dance)
```

Full-Body Pose & Planner Walking (PICO + waist/leg trackers):

```bash
./h2wbc teleop body
```

Dexterous Hands (Wuji Hand 2 only — hands power on as soon as they connect):

```bash
./h2wbc teleop wuji                 # bare-hand gestures
```

```bash
# Controller 0–1 grasp (stops hand daemon automatically on exit)
./h2wbc holo up hands-only && ./h2wbc teleop hands; ./h2wbc holo down
```

Holographic Stereo FPV (H2-Plus Thor — prefix `XVI_ENABLE_GMSL_LOAD=1` after cold boot):

```bash
# FPV + head follow
./h2wbc holo up full && ./h2wbc teleop holo; ./h2wbc holo down
```

```bash
# FPV + head follow + Wuji Hand 2 controller 0–1 grasp (hands power on on connect)
./h2wbc holo up full --hands-controller && ./h2wbc teleop holo; ./h2wbc holo down
```

```bash
# FPV + head follow + Wuji Hand 2 bare-hand gestures (hands power on on connect)
./h2wbc holo up full && ./h2wbc teleop wuji-holo; ./h2wbc holo down
```

See [Getting Started](docs/GETTING_STARTED.md) for per-robot `host.env`, `x86_64` flags, and offline release bundles.

## 📚 Documentation

| Guide | Covers |
| :--- | :--- |
| [**Getting Started**](docs/GETTING_STARTED.md) | Prerequisites, `host.env`, x86 ORT setup, offline bundles |
| [**Safety & Interlocks**](docs/SAFETY.md) | E-stop matrix, `0.08 rad` ankle clamp, 31-joint voice alerts |
| [**Controls Reference**](docs/CONTROLS.md) | Gamepad, keyboard, PICO bindings, calibration posture |
| [**Motion Replay**](docs/MOTION_REPLAY.md) | Reference clips (`squat`, `lunge`, `dance`), custom clip conversion, 31-joint map |
| [**Holographic FPV**](docs/HOLOGRAPHIC_TELEOP.md) · [**PICO App**](docs/PICO_APP.md) | Stereo streaming, EEPROM calibration, head follow, `MechaPico` |
| [**Model Card**](docs/MODEL_CARD.md) · [**Architecture**](docs/assets/architecture.svg) | Policy & planner I/O, system diagram, latency, thermal guardrails |
| [**Verification**](docs/VERIFICATION.md) · [**Security**](SECURITY.md) | Motor-free tests, CI suite, vulnerability & safety reporting |
| [**Provenance**](docs/PROVENANCE.md) | Pinned third-party versions, origins, and license inventory |
| [**Agent Onboarding**](AGENTS.md) · [**Skills**](skills/) | End-to-end robot setup & diagnostics for coding agents (6 skills) |

## ⭐ Acknowledgements

Built on open-source robotics work (see [Provenance](docs/PROVENANCE.md) for pinned versions and licenses):

- [**Unitree Robotics**](https://github.com/unitreerobotics/unitree_sdk2) — Unitree H2 humanoid platform and `unitree_sdk2`.
- [**NVIDIA SONIC (GR00T-WholeBodyControl)**](https://github.com/NVlabs/GR00T-WholeBodyControl) — Whole-body control deployment and teleoperation foundation.
- [**NVIDIA MotionBricks**](https://github.com/NVlabs/motionbricks) — Real-time latent generative locomotion planner architecture.
- [**SuperMimic**](https://github.com/HybridRobotics/supermimic) & [**BlinkMimic**](https://github.com/fuyichen0725/blinkmimic) — Motion-tracking training architecture and fast training pipeline for our H2 policy.
- [**roto**](https://github.com/qiayuanl/roto) — Human-to-humanoid motion retargeting used to prepare H2 training trajectories.
- [**Teleopit**](https://github.com/BotRunner64/Teleopit) — Reference design for PICO bare-hand gesture tracking and dexterous-hand teleoperation.
- [**Bones Studio**](https://bones.studio/) — BONES-SEED motion dataset used for retargeted training.
- [**Wuji Hand**](https://pypi.org/project/wuji-sdk/) & [**XRoboToolkit**](https://github.com/XR-Robotics/XRoboToolkit-PC-Service) — Dexterous hand and PICO headset tracking interfaces.
- **Hero Imagery** — Earth from [NASA Blue Marble](https://visibleearth.nasa.gov/collection/1484/blue-marble), Moon terrain from NASA/GSFC/MIT LOLA, clouds by [Solar System Scope](https://www.solarsystemscope.com/textures/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), rendered by XVI Robotics. *(Use of NASA data does not imply NASA endorsement.)*

## 📝 Citation

If you use XVI-H2-WBC in your research, please cite:

```bibtex
@misc{xvi2026h2wbc,
  title        = {{XVI-H2-WBC}: Whole-Body Control for {Unitree} {H2} and {H2-Plus}},
  author       = {{XVI Robotics}},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://github.com/xvirobotics/xvi-h2-wbc}},
  note         = {Project page: \url{https://wbc.xvirobotics.com/}}
}
```

## 📄 License

This repository is licensed under [**MITNC-1.1**](LICENSE) (`MIT + No Capture` — source-available, not an OSI-approved open-source license).
Third-party components, upstream runtime files, and reference motions remain under their respective licenses — see [`NOTICE`](NOTICE), [`licenses/`](licenses/), and [Provenance](docs/PROVENANCE.md).
