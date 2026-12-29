---
name: stereo-camera
description: Bring up the H2Plus head stereo camera (SENSING Astra S56C, GMSL2) and stream it to the headset. Use for driver loading, nvargus settings, per-robot calibration, resolution and bitrate, recording, or when the picture is black, garbled, misaligned or slow.
---

# Head stereo camera

Path of a frame: camera -> factory driver (`/dev/video0`, `/dev/video1`) -> `nvargus-daemon` ->
`h2-stereo-cams` user service (2560x1984 per eye, 30 fps) -> `/tmp/h2camL`, `/tmp/h2camR` -> GPU rectification and
HEVC encoding -> headset, TCP 26706.

## 1. Driver

Already installed by Unitree in `~/.Unitree/YUSHU_4A_AGTH_G2Y_7.1` (another place: set `XVI_GMSL_DRIVER_DIR`).
Do not run its `install.sh`: it replaces the kernel image.

The modules are not loaded after a reboot, so a missing `/dev/video0` is normal. Pass `XVI_ENABLE_GMSL_LOAD=1 ./h2wbc holo up ...` to load them with `sudo` when needed (off by default). If the directory does not exist, or the camera is not an Astra S56C, stop: this skill does not apply.

## 2. nvargus settings, once per robot (sudo, ask first)

```bash
sudo mkdir -p /etc/systemd/system/nvargus-daemon.service.d
sudo tee /etc/systemd/system/nvargus-daemon.service.d/override.conf >/dev/null <<'CONF'
[Service]
Environment="NVCAMERA_NITO_PATH=CONFIG"
Environment="enableCamInfiniteTimeout=1"
CONF
sudo systemctl daemon-reload && sudo systemctl restart nvargus-daemon
systemctl is-active nvargus-daemon      # must print: active
```

If it is not active, look for older files in the same `.d` directory that depend on a service that no longer exists.

## 3. Calibration, once per robot

Factory values are stored in the camera. Reading them needs no sudo and no loaded driver.

```bash
./h2wbc read-eeprom ~/.config/xvi-teleop/stereo-eeprom.bin        # must print: OK <sha256>
PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/stereo_optics_from_eeprom.py \
  ~/.config/xvi-teleop/stereo-eeprom.bin my-h2 106 ~/.config/xvi-teleop/optics-h2-stereo.json
```

- `106` is the horizontal field of view in degrees and must match the config files.
- The output path is the default of `XVI_HOLO_CALIB_PROFILE`.
- Never use another robot's file. We measured a 46-pixel vertical error between the eyes from doing that.
- If the eyes still differ in height, add a fifth argument: the relative pitch trim in degrees. One of our robots needed
  0.188. Start at 0, compare one distant object in both eyes, and keep the sign that reduces the offset.
- Repeat after a camera change.

## 4. Start and check (nothing moves unless a controller is running; ask first if one is)

```bash
./h2wbc holo up safe                               # prints READY
./h2wbc holo rec start; sleep 5; ./h2wbc holo rec stop    # test clip in ~/holo_recordings
./h2wbc holo down                                  # --keep-cams leaves the cameras running
```

| Mode | Picture | Neck | Use |
|---|---|---|---|
| `safe` | 2560x1984 per eye, 32 Mbps | ±10° | first test |
| `full` | 2560x1984 per eye, 32 Mbps | pitch -22/+38°, yaw ±70° | best detail |
| `full-fpv` | 1280x992 per eye, 16 Mbps | same as `full` | weaker Wi-Fi |
| `mono-fpv` | 2560x1984, left eye only, 32 Mbps | same as `full` | sharp, no depth |

Settings are in `configs/xvi-teleop/teleop.h2-<mode>.json`. Automatic colour correction is on by default (without the GPU
module it is off in `safe` and `full`); `XVI_HOLO_GRADE=0` in `host.env` turns it off.

Ports: 26706 video (LAN), 26880 web status page (localhost `127.0.0.1` by default; use `ssh -L 26880:127.0.0.1:26880`), 26800 Unity WS RPC (localhost `127.0.0.1` by default).

## 5. Problems

| Symptom | Check |
|---|---|
| One eye black | `journalctl --user -u h2-stereo-cams`, then `systemctl --user restart h2-stereo-cams` |
| No picture at all | `systemctl is-active nvargus-daemon`; `ls /dev/video0 /dev/video1 /tmp/h2camL /tmp/h2camR` |
| Headset cannot connect | same Wi-Fi? Use the robot's Wi-Fi address, not 192.168.123.x or 192.168.124.x; `ss -ltn` must show 26706 |
| Purple noise in both eyes | the raw camera image is damaged, not the stream: stop, let a person check camera cable and plugs, start again |
| Eyes at different heights | calibration from another robot, or missing pitch trim (step 3) |
| Stutter | `full-fpv`, 5 GHz Wi-Fi, stop other traffic |
| `cv2` or numpy import error | run with `PYTHONNOUSERSITE=1` |

Logs: `~/.local/state/xvi-teleop/h2ctl_up.log`.
