"""Latest-only hand stream on a per-run local IPC endpoint."""

import struct
import time

import zmq

HEADER = struct.Struct("!Q?")


class Sender:
    def __init__(self, endpoint):
        self.socket = zmq.Context.instance().socket(zmq.PUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.bind(endpoint)
        self.epoch = 0
        self.allowed = False

    def emit(self, allowed, snapshot):
        if allowed != self.allowed:
            self.epoch += 1
            self.allowed = allowed
        self.socket.send(HEADER.pack(self.epoch, allowed) + snapshot, flags=zmq.DONTWAIT)

    def close(self):
        self.emit(False, b"{}")
        self.socket.close(0)


class Receiver:
    def __init__(self, endpoint):
        self.socket = zmq.Context.instance().socket(zmq.SUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.connect(endpoint)
        self.epoch, self.allowed, self.raw = -1, False, b"{}"
        self.at = 0.0

    def poll(self):
        try:
            frame = self.socket.recv(zmq.DONTWAIT)
        except zmq.Again:
            pass
        else:
            self.epoch, self.allowed = HEADER.unpack_from(frame)
            self.raw = frame[HEADER.size :]
            self.at = time.monotonic()
        return self.allowed and time.monotonic() - self.at <= 0.5
