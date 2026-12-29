"""Immutable PICO input sample record shared by the ownership gate and snapshot decoder."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    """One atomic PICO input snapshot observed by the input receiver."""

    seq: int
    captured_s: float  # local monotonic timestamp recorded by the receiver
    source: str  # "controller", "hands", or "unknown"
    body_valid: bool = False
    hands_valid: bool = False
    controller_valid: bool = False
    neutral: bool = False
    aligned: bool = False
    stationary: bool = False
    mode: str = "pose"
