"""Shadow-only H2 consumer on private loopback ports. No DDS or device SDK."""

import argparse
import json
import os
import socket
import struct
import time


def shadow_ports():
    # Reserve all TCP numbers together so no two selected endpoints coincide.
    sockets = [socket.socket() for _ in range(3)] + [socket.socket(type=socket.SOCK_DGRAM)]
    try:
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        input_port, output_port, debug_port, feedback_port = [
            str(s.getsockname()[1]) for s in sockets
        ]
        return input_port, output_port, feedback_port, debug_port
    finally:
        for s in sockets:
            s.close()


def serve(out_port, feedback_port, debug_port):
    import msgpack
    import zmq

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"command")
    sub.connect("tcp://127.0.0.1:" + out_port)
    pub = ctx.socket(zmq.PUB)
    pub.bind("tcp://127.0.0.1:" + debug_port)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    parent = int(os.environ["WUJI_PARENT_PID"])
    epoch = idx = 0
    try:
        while os.getppid() == parent:
            try:
                wire = sub.recv(zmq.DONTWAIT)
            except zmq.Again:
                pass
            else:
                start = wire.index(b"{")
                header = json.loads(wire[start : start + 1280].rstrip(b"\0"))
                offset = start + 1280
                for field in header["fields"]:
                    fmt = {"u8": "B", "i32": "i", "i64": "q"}[field["dtype"]]
                    if field["name"] == "stream_epoch":
                        epoch = struct.unpack_from("<" + fmt, wire, offset)[0]
                    offset += struct.calcsize("<" + fmt)
            udp.sendto(
                json.dumps(
                    dict(
                        ready=True,
                        armed=False,
                        epoch=epoch,
                        play=False,
                        frame=0,
                        stamp_ns=time.monotonic_ns(),
                    )
                ).encode(),
                ("127.0.0.1", int(feedback_port)),
            )
            idx += 1
            pub.send(
                b"h2_debug"
                + msgpack.packb(
                    dict(
                        index=idx,
                        body_dq=[0.0] * 31,
                        base_ang_vel=[0.0] * 3,
                        base_quat=[1.0, 0.0, 0.0, 0.0],
                    ),
                    use_bin_type=True,
                )
            )
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        udp.close()
        sub.close(0)
        pub.close(0)
        ctx.term()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("out", "feedback", "debug"):
        ap.add_argument(name)
    a = ap.parse_args()
    serve(a.out, a.feedback, a.debug)
