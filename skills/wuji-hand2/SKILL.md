---
name: wuji-hand2
description: Connect and configure Wuji Hand 2 dexterous hands on an H2Plus. Use for hand network addresses, serial numbers, firmware, the Wuji SDK (`wuji-sdk==2026.11.9`), choosing gesture or controller grasp, first enable, and hand faults.
---

# Wuji Hand 2

The Python SDK (`wuji-sdk==2026.11.9`, MIT) is installed from PyPI into `.deps/wuji_sdk` by `scripts/install_thor.sh` with SHA-256 verification. Hands are easy to damage:
**you do the read-only steps, a person does the first enable.**

## 1. Network

On the H2Plus the hands are on Ethernet, on the Thor port with `192.168.124.x`.

```bash
ip -o -4 addr show up | grep 192.168.124.
```

Each hand needs its own address in that subnet, for example left `.110`, right `.111`. New hands may come with another
address (we saw `192.168.1.110`). The official Wuji command-line tool changes it; changing it reboots the hand. If the hand is on another subnet (e.g. `192.168.1.110`), temporarily add an IP in that subnet to the hand NIC first (ask before `sudo`: `sudo ip addr add 192.168.1.10/24 dev <hand-nic>`, run `wuji device set-ip`, then remove the temporary address):

```bash
curl -fsSL https://get.wuji.tech/cli | bash            # installs the tool; ask first
wuji device list                                      # finds hands, shows serial, address and firmware
wuji device set-ip 192.168.124.110 --sn <LEFT_SN>     # ask first
wuji device set-ip 192.168.124.111 --sn <RIGHT_SN>
```

Firmware must be 3.0.0 or newer. Update only if the user agrees: `wuji firmware update --sn <SN>`. Let only one program talk to
a hand at a time.

USB connection instead: `sudo cp scripts/99-wujihand-usb.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger`.

## 2. `host.env`

```
XVI_WUJI_LEFT_SN=<serial printed for the left hand>
XVI_WUJI_RIGHT_SN=<serial printed for the right hand>
XVI_WUJI_LEFT_IP=192.168.124.110
XVI_WUJI_RIGHT_IP=192.168.124.111
```

Left or right is checked against the hand's own firmware; swapped serials are refused. The addresses let the program skip an
unplugged hand quickly.

## 3. Read-only check

```bash
./h2wbc probe-hands    # never enables a hand
./h2wbc check                                            # both hands must answer
```

Every joint must be online with no error code.

## 4. Choose one way to control the hands

They exclude each other; the second one to start is refused.

| | Bare-hand gestures | Controller grasp |
|---|---|---|
| Start | `./h2wbc teleop wuji live` | `./h2wbc holo up hands-only`, wait for READY, then `./h2wbc teleop hands` |
| With holographic view | `./h2wbc holo up safe`, then `./h2wbc teleop wuji-holo live` | `./h2wbc holo up full --hands-controller`, then `./h2wbc teleop holo` |
| Test without robot or hands | `./h2wbc teleop wuji shadow` | none |
| How it works | release sticks and buttons, hold the right trigger 1 s, put the controllers down, show both hands: 20 joints follow | grip closes the index finger, trigger closes the other three; the thumb follows both |
| One hand only | `--hands left` or `--hands right` | `HANDS_SIDES=left` or `right` before `./h2wbc holo up` |
| Limits | 6.0 rad/s, 85 % torque; `WUJI_MAX_SPEED`, `WUJI_TORQUE_FRACTION` | 3.0 rad/s, 85 % torque; `HANDS_MAX_SPEED`, `HANDS_TORQUE_FRACTION` |

## 5. First enable (a person at the robot)

1. One hand, slow and weak, nothing within reach of the fingers:
   `HANDS_SIDES=left HANDS_MAX_SPEED=0.5 HANDS_TORQUE_FRACTION=0.25 ./h2wbc holo up hands-only`
2. **The hand is enabled as soon as this connects.** It first holds its position.
3. Start `./h2wbc teleop hands`. The thumb moves to its open pose (about 2 s at 0.5 rad/s); the open pose is not zero.
4. Press grip and trigger slowly. The thumb must move towards the palm. If not, stop.
5. Stop with `./h2wbc holo down` and wait for `STOPPED stop_confirmed=True` for each hand. Never use `kill -9`.
6. Repeat with the other hand, then both.

## 6. Problems

| Symptom | Meaning |
|---|---|
| Hand enabled but does not move | controller grasp needs full-body tracking in the PICO app to be on |
| `LATCHED` in the log | a joint fault. It does not come back by itself. Find the cause, then `./h2wbc holo down` and start again |
| Stall fault | the finger pushed against something; remove the object first |
| Encoder fault (`Enc1BitRate`) | hardware. The hand cannot be enabled; use the other one and contact Wuji |
| Everything freezes about 5 s, repeatedly | an unplugged hand is being searched: set the hand addresses in `host.env`, or `HANDS_SIDES` to the connected one |
| `not uniform` control mode in the log | some joints kept another mode after a power cycle; both programs reset it themselves, no action needed |

Log: `~/.local/state/xvi-teleop/h2ctl_up.log`, lines starting with `[hands]`.
