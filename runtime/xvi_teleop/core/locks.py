"""OS-level advisory locking to enforce a single physical rt/lowcmd writer."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import time
from typing import Any


class HardwareLockError(RuntimeError):
    """Raised when another process already holds the physical hardware writer lock."""


def default_lock_path(state_dir: str | Path | None = None) -> Path:
    """Returns the per-user lock file path for physical H2 lowcmd ownership."""
    if state_dir:
        base = Path(state_dir)
    else:
        xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
        if xdg_runtime:
            base = Path(xdg_runtime) / "xvi-teleop"
        else:
            base = Path.home() / ".local" / "state" / "xvi-teleop"
    return base / f"h2wbc-controller-{os.getuid()}.lock"


def _read_boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown"


class HardwareWriterLock:
    """Non-blocking ``flock`` mutual exclusion guard for physical robot writers.

    Prevents a standalone neck bench tool or secondary controller from running
    concurrently with the primary whole-body controller on ``rt/lowcmd``.
    """

    def __init__(
        self,
        owner: str,
        *,
        lock_path: str | Path | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        if not owner or not isinstance(owner, str):
            raise ValueError("owner label must be a non-empty string")
        self._owner = owner
        self._path = Path(lock_path) if lock_path else default_lock_path(state_dir)
        self._fd: int | None = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_held(self) -> bool:
        return self._fd is not None

    def acquire(self) -> None:
        """Acquires the exclusive lock immediately or raises ``HardwareLockError``."""
        if self._fd is not None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            holder = self.inspect_holder()
            os.close(fd)
            raise HardwareLockError(
                f"Hardware writer lock {self._path} already held by {holder}"
            ) from exc
        except OSError:
            os.close(fd)
            raise

        metadata = {
            "owner": self._owner,
            "pid": os.getpid(),
            "uid": os.getuid(),
            "boot_id": _read_boot_id(),
            "acquired_wall_s": round(time.time(), 3),
        }
        payload = json.dumps(metadata, separators=(",", ":")).encode("utf-8") + b"\n"
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, payload)
        os.fsync(fd)
        self._fd = fd

    def release(self) -> None:
        """Releases the exclusive lock if held."""
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def inspect_holder(self) -> dict[str, Any]:
        """Reads diagnostic owner metadata from the lock file without blocking."""
        try:
            text = self._path.read_text(encoding="utf-8").strip()
            if not text:
                return {}
            data = json.loads(text)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def __enter__(self) -> HardwareWriterLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()
