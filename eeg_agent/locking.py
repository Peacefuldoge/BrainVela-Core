"""Process-scoped file locks for local EEG operations."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path


class LockBusy(TimeoutError):
    """Another process owns the requested operation."""


@contextmanager
def exclusive_file(path: Path, *, timeout: float = 0):
    """Hold the same inode until close, even if the process exits abnormally.

    Never unlink the guard file. Removing a locked file would allow another
    process on POSIX to create and lock a different inode at the same path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    with path.open("a+b") as handle:
        # Older versions created a file containing the PID using O_EXCL.
        # Leave such a lock alone until its owner has been accounted for.
        if os.fstat(handle.fileno()).st_size:
            raise LockBusy(f"Legacy lock found ({path}). Check its owner before removing it.")
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError) as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LockBusy(
                        f"Operation still locked ({path}). Wait for the active worker."
                    ) from exc
                time.sleep(min(0.1, remaining))
        yield
