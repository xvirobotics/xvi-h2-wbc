# PICO Headset App (`MechaPico`)

## Version & Protocol Requirement

Holographic stereo/mono FPV streaming requires **`MechaPico` ≥ 0.4.4** (`com.realpilot.mecha.picocandidate`, version code ≥ 19), which implements:

- Control handshake `MECHA_VIDEO_CAPABILITIES`
- Video stream protocol `realpilot.stereo/3` (and `realpilot.raw-stereo/1` for raw calibration preview)
- Default TCP video control port **`26706`**

> Older `0.2.0` APKs only speak `realpilot.stereo/2` and cannot connect to this video server.

## Installation & Connection (PICO)

1. Enable Developer Mode on your PICO headset (tested on PICO 4 Ultra) and install the signed `MechaPico` ≥ 0.4.4 APK from the release attachments (verify SHA-256 before installing):
   ```bash
   adb install -r MechaPico-0.4.4.apk
   ```
2. Connect the headset and Jetson AGX Thor to the same low-latency 5 GHz / Wi-Fi 6 LAN.
3. On the robot, start the holographic service:
   ```bash
   ./h2wbc holo up full [--hands-controller]
   ```
   Note the printed robot LAN IP (internal `192.168.123.x` / `192.168.124.x` NICs are excluded).
4. In `MechaPico` on the headset:
   - Enter `<robot-lan-ip>:26706` for the holographic video server.
   - Enable Full-Body Tracking / PICO Motion Trackers when using `POSE` or controller-grasp hand mode.
5. Start the matching teleop launcher on the robot (`./h2wbc teleop holo` or `./h2wbc teleop wuji-holo live`).
