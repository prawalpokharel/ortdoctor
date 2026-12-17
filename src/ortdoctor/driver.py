"""Ask ``nvidia-smi`` for the driver version."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass, field

from .environment import Environment

# How long nvidia-smi may take. A healthy one answers within a few seconds.
SMI_TIMEOUT = 60


@dataclass
class DriverInfo:
    checked: bool = False  # False where the check does not apply (macOS)
    found: bool = False  # nvidia-smi is on PATH, whether or not it ran
    version: str | None = None
    gpus: list[str] = field(default_factory=list)
    error: str | None = None  # what went wrong when it was run
    path: str | None = None
    # With ``error``: "timeout" (no answer), "cannot-run" (it did not start) or
    # "failed" (it ran and reported a problem).
    problem: str | None = None

    @property
    def branch(self) -> int | None:
        """The driver's first number: 550 for ``550.54.15``."""
        m = re.match(r"(\d+)", self.version or "")
        return int(m.group(1)) if m else None


def parse_nvidia_smi(text: str) -> tuple[str | None, list[str]]:
    """Parse ``--query-gpu=driver_version,name --format=csv,noheader`` output."""
    version = None
    gpus: list[str] = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) != 2 or not re.match(r"^\d+(\.\d+)+$", parts[0]):
            continue
        version = version or parts[0]
        gpus.append(parts[1])
    return version, gpus


def query_driver(env: Environment) -> DriverInfo:
    if env.system == "Darwin":
        return DriverInfo(checked=False)
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return DriverInfo(checked=True, found=False)
    command = [exe, "--query-gpu=driver_version,name", "--format=csv,noheader"]
    try:
        # Its own session, so that it and whatever it starts can be stopped together.
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        return DriverInfo(
            checked=True,
            found=True,
            path=exe,
            problem="cannot-run",
            error=exc.strerror or str(exc),
        )
    try:
        stdout, stderr = proc.communicate(timeout=SMI_TIMEOUT)
    except subprocess.TimeoutExpired:
        # A wedged driver can hold nvidia-smi in the kernel, where it cannot be
        # killed, so do not wait for it for ever either.
        _stop(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=5)
        return DriverInfo(
            checked=True,
            found=True,
            path=exe,
            problem="timeout",
            error=f"no answer within {SMI_TIMEOUT} seconds",
        )
    except BaseException:
        # Ctrl-C does not reach a process in another session, so stop it here.
        _stop(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        raise
    version, gpus = parse_nvidia_smi(stdout)
    if proc.returncode != 0 or version is None:
        message = (stdout + stderr).strip().splitlines()
        return DriverInfo(
            checked=True,
            found=True,
            path=exe,
            problem="failed",
            error=message[0] if message else f"nvidia-smi exited with status {proc.returncode}",
        )
    return DriverInfo(checked=True, found=True, path=exe, version=version, gpus=gpus)


def _stop(proc: subprocess.Popen) -> None:
    """Kill nvidia-smi together with every process it started.

    nvidia-smi can be a wrapper script, and killing the script alone leaves
    the program it runs behind. The process was started in a session of its
    own, so its process group has the same number as the process.
    """
    if proc.returncode is None and hasattr(os, "killpg"):
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()
