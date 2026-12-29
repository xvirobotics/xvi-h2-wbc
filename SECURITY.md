# Security & Hardware Safety Policy

## Reporting a Vulnerability or Safety Defect

Because this repository controls a full-size humanoid robot (**Unitree H2**) and dexterous hands (**Wuji Hand 2**), please treat any defect affecting emergency stops, joint/torque limits, NaN/Inf guards, thermal protection, or network command authorization as **high severity**.

- **Email**: `wrp@mail.nankai.edu.cn`
- **What to include**: Commit hash, reproduction steps (prefer motor-free loopback or offline logs), expected vs. actual behavior, and impact on physical safety or network exposure.
- **Do not** test unverified safety bypasses on an unharnessed robot.

## Network Exposure Guidelines

Teleoperation and holographic FPV services (`configs/xvi-teleop/`, ZMQ ports `5556`/`5557`, stereo video port `26706`, localhost Unity WebSocket RPC port `26800`, localhost web status UI port `26880`) are designed for an **isolated, trusted robot LAN** — never expose them directly to public or untrusted networks. See [`docs/HOLOGRAPHIC_TELEOP.md`](docs/HOLOGRAPHIC_TELEOP.md) and [`docs/SAFETY.md`](docs/SAFETY.md) for binding details and safety interlocks.
