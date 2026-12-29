import signal
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

Gst.init(None)

ISP_ARGS = "saturation=1.35 ee-mode=2 ee-strength=0.45 tnr-mode=1 tnr-strength=0.2"

p0 = Gst.parse_launch(
    f"nvarguscamerasrc sensor-id=0 {ISP_ARGS} ! "
    "video/x-raw(memory:NVMM),width=2560,height=1984,framerate=30/1,format=NV12 ! "
    "nvvidconv ! video/x-raw,width=2560,height=1984,format=I420 ! "
    "shmsink socket-path=/tmp/h2camL sync=false wait-for-connection=false shm-size=67108864"
)
p1 = Gst.parse_launch(
    f"nvarguscamerasrc sensor-id=1 {ISP_ARGS} ! "
    "video/x-raw(memory:NVMM),width=2560,height=1984,framerate=30/1,format=NV12 ! "
    "nvvidconv ! video/x-raw,width=2560,height=1984,format=I420 ! "
    "shmsink socket-path=/tmp/h2camR sync=false wait-for-connection=false shm-size=67108864"
)


def on_msg(bus, msg, tag):
    if msg.type == Gst.MessageType.ERROR:
        err, dbg = msg.parse_error()
        print(f"[{tag}] GST_ERROR: {err} | {dbg}", flush=True)
        if "Correctable" in (dbg or "") or "INVALID_SETTINGS" in str(err):
            return
        loop.quit()
    elif msg.type == Gst.MessageType.EOS:
        print(f"[{tag}] EOS", flush=True)
        loop.quit()


loop = GLib.MainLoop()
for tag, p in (("L", p0), ("R", p1)):
    b = p.get_bus()
    b.add_signal_watch()
    b.connect("message", on_msg, tag)

p0.set_state(Gst.State.PLAYING)
time.sleep(0.5)
p1.set_state(Gst.State.PLAYING)
print("DUAL_2560_CRISP_STARTED", flush=True)


def stop(*_):
    p0.set_state(Gst.State.NULL)
    p1.set_state(Gst.State.NULL)
    loop.quit()


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
loop.run()
