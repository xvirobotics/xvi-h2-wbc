"""Monotonic clock abstractions and independent stream freshness guards."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Monotonic and wall-clock time source for deterministic testing."""

    def monotonic_ns(self) -> int:
        """Returns monotonic time in nanoseconds."""

    def wall_time_s(self) -> float:
        """Returns wall-clock Unix timestamp in seconds."""


class SystemClock:
    """Default production clock backed by ``time.monotonic_ns`` and ``time.time``."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def wall_time_s(self) -> float:
        return time.time()


class ManualClock:
    """Deterministic manually stepped clock for offline tests."""

    def __init__(self, monotonic_ns: int = 1_000_000_000, wall_time_s: float = 1_700_000_000.0):
        self._monotonic_ns = int(monotonic_ns)
        self._wall_time_s = float(wall_time_s)

    def monotonic_ns(self) -> int:
        return self._monotonic_ns

    def wall_time_s(self) -> float:
        return self._wall_time_s

    def advance_ns(self, delta_ns: int) -> None:
        """Advances monotonic and wall clocks by ``delta_ns`` nanoseconds."""
        if delta_ns < 0:
            raise ValueError("ManualClock cannot step backwards")
        self._monotonic_ns += int(delta_ns)
        self._wall_time_s += delta_ns / 1e9

    def advance_ms(self, delta_ms: float) -> None:
        """Advances monotonic and wall clocks by ``delta_ms`` milliseconds."""
        self.advance_ns(int(round(delta_ms * 1_000_000)))


class FreshnessTracker:
    """Tracks monotonic freshness and priming for a single sensor stream.

    Each subsystem stream (headset pose, controller buttons, full-body pose)
    must use its own ``FreshnessTracker`` instance so rapid controller updates
    can never mask a stalled body or headset stream.
    """

    def __init__(
        self,
        *,
        max_age_ns: int,
        min_distinct_samples: int = 2,
        clock: Clock | None = None,
    ) -> None:
        if max_age_ns <= 0:
            raise ValueError("max_age_ns must be positive")
        if min_distinct_samples < 1:
            raise ValueError("min_distinct_samples must be at least 1")
        self._max_age_ns = int(max_age_ns)
        self._min_distinct_samples = int(min_distinct_samples)
        self._clock: Clock = clock or SystemClock()
        self._last_source_stamp_ns: int = 0
        self._last_observed_ns: int = 0
        self._distinct_count: int = 0

    def reset(self) -> None:
        """Clears stream priming state."""
        self._last_source_stamp_ns = 0
        self._last_observed_ns = 0
        self._distinct_count = 0

    def observe(self, source_stamp_ns: int, *, observed_ns: int | None = None) -> bool:
        """Records a new stream observation and returns whether the stream is armed.

        Args:
            source_stamp_ns: Monotonically increasing source sensor timestamp (ns).
            observed_ns: Local monotonic receipt timestamp (defaults to clock).

        Returns:
            ``True`` when the sample strictly advanced ``source_stamp_ns``, did not
            gap beyond ``max_age_ns``, and reached ``min_distinct_samples`` priming.
        """
        if type(source_stamp_ns) is not int or source_stamp_ns <= 0:
            return False
        now_ns = self._clock.monotonic_ns() if observed_ns is None else int(observed_ns)
        if source_stamp_ns <= self._last_source_stamp_ns:
            return False

        gap_ns = (
            now_ns - self._last_observed_ns if self._last_observed_ns > 0 else self._max_age_ns + 1
        )
        self._last_source_stamp_ns = source_stamp_ns
        self._last_observed_ns = now_ns

        if gap_ns > self._max_age_ns:
            self._distinct_count = 1
        else:
            self._distinct_count += 1
        return self._distinct_count >= self._min_distinct_samples

    def age_ns(self, *, now_ns: int | None = None) -> int | None:
        """Returns age in nanoseconds since last valid observation, or ``None``."""
        if self._last_observed_ns <= 0:
            return None
        current = self._clock.monotonic_ns() if now_ns is None else int(now_ns)
        return max(0, current - self._last_observed_ns)

    def age_ms(self, *, now_ns: int | None = None) -> float | None:
        """Returns age in milliseconds since last valid observation, or ``None``."""
        age = self.age_ns(now_ns=now_ns)
        return None if age is None else age / 1e6

    def is_fresh(self, *, now_ns: int | None = None) -> bool:
        """Returns ``True`` iff the stream is primed and within ``max_age_ns``."""
        if self._distinct_count < self._min_distinct_samples:
            return False
        age = self.age_ns(now_ns=now_ns)
        return age is not None and 0 <= age <= self._max_age_ns

    @property
    def last_source_stamp_ns(self) -> int:
        return self._last_source_stamp_ns
