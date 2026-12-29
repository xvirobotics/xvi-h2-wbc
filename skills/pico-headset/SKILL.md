---
name: pico-headset
description: Install the headset app and connect a PICO headset to the H2Plus for teleoperation and the holographic view. Use for APK installation, trackers, robot address and port, or when the robot sees no headset input.
---

# PICO headset

Tested only on PICO 4 Ultra. Full-body mode (POSE) also needs the PICO motion trackers on waist and legs; without them only
walking mode (PLANNER) is available.

## 1. Install the app

The APK is attached to this repository's Release. On the headset: developer mode and USB debugging on, then accept the prompt.

```bash
sha256sum <file>.apk          # must match the Release page
adb devices                   # exactly one device, state "device"
adb install -r <file>.apk
```

If a differently signed version is installed, `adb` refuses. Removing it deletes its settings, so ask first.

## 2. Robot side

```bash
scripts/run_xrt_service.sh    # tracking service; keep this terminal open
```

`./h2wbc teleop body check` starts it too.

## 3. Connect (done by the person wearing the headset)

1. Headset and robot on the same Wi-Fi, 5 GHz or better.
2. Calibrate the trackers in the PICO system settings.
3. In the app, enter the robot's **Wi-Fi** address. Video port: `26706`. Addresses `192.168.123.x` and `192.168.124.x` are
   internal to the robot and cannot be reached from the headset.
4. For the picture, start `./h2wbc holo up` first (skill `stereo-camera`).

## 4. Check without motors

```bash
./h2wbc teleop body check           # must end with CHECK_PASS
./h2wbc teleop wuji shadow          # needs live headset input; no robot process, no hand connection; Ctrl+C ends it
```

## Problems

| Symptom | Check |
|---|---|
| No tracking input | `pgrep -f RoboticsServiceProcess`; app in the foreground; same network |
| Service exits with a missing `libicu*.so.70` | reinstall with `scripts/install_xrt_service.sh` |
| Only PLANNER, POSE locked | trackers not connected or not calibrated |
| Tracking works, no picture | `./h2wbc holo up` not READY, or wrong port |
