"""The Python environment being examined.

Everything ortdoctor looks at is reached through an :class:`Environment`, so
the same code can examine the running interpreter, another interpreter given
with ``--python``, or a fake tree built by a test.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

# What pip looks at beyond the Python version when it picks a wheel. The same
# text runs here and, for ``--python``, inside the other interpreter.
_WHEEL_FACTS = r"""
import glob, os, sys, sysconfig
def libc_name():
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):
        text = None
    if text:
        return text.strip()
    if sys.platform.startswith("linux") and glob.glob("/lib/ld-musl-*"):
        return "musl"
    return ""
wheel_facts = {
    "libc": libc_name(),
    "implementation": sys.implementation.name,
    "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
}
"""

_QUERY = (
    _WHEEL_FACTS
    + r"""
import json, platform
here = os.path.dirname(os.path.abspath(__file__))
info = {
    "version": platform.python_version(),
    "sys_path": [p for p in sys.path if p and os.path.abspath(p) != here],
    "prefix": sys.prefix,
    "base_prefix": getattr(sys, "base_prefix", sys.prefix),
    "system": platform.system(),
    "machine": platform.machine(),
}
info.update(wheel_facts)
print(json.dumps(info))
"""
)


def _own_wheel_facts() -> dict:
    scope: dict = {}
    exec(_WHEEL_FACTS, scope)  # the constant above, so both interpreters answer alike
    return scope["wheel_facts"]


class EnvironmentError_(RuntimeError):
    """The interpreter given with ``--python`` could not be queried."""


@dataclass
class Environment:
    python: str
    version: str
    sys_path: list[str]
    prefix: str
    system: str  # Linux, Darwin or Windows
    machine: str  # x86_64, aarch64, arm64 or AMD64
    environ: Mapping[str, str] = field(default_factory=dict)
    # Prefix for absolute system paths. Tests point it at a temporary folder.
    root: Path = field(default_factory=lambda: Path("/"))
    is_current: bool = True
    # What decides which wheels pip can install here, beside the three above.
    libc: str = ""  # "glibc 2.41", "musl", or "" when it is not known
    implementation: str = "cpython"
    free_threaded: bool = False

    @classmethod
    def current(cls) -> Environment:
        return cls(
            python=sys.executable,
            version=platform.python_version(),
            sys_path=[p for p in sys.path if p],
            prefix=sys.prefix,
            system=platform.system(),
            machine=platform.machine(),
            environ=dict(os.environ),
            **_own_wheel_facts(),
        )

    @classmethod
    def for_python(cls, python: str) -> Environment:
        """Describe another interpreter by asking it."""
        with tempfile.TemporaryDirectory(prefix="ortdoctor-") as tmp:
            script = Path(tmp) / "query.py"
            script.write_text(_QUERY, encoding="utf-8")
            try:
                done = subprocess.run(
                    [python, str(script)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise EnvironmentError_(f"cannot run {python}: {exc}") from exc
        if done.returncode != 0:
            raise EnvironmentError_(
                f"{python} exited with status {done.returncode}: {done.stderr.strip()[-400:]}"
            )
        try:
            info = json.loads(done.stdout.strip().splitlines()[-1])
            return cls(
                python=python,
                version=str(info["version"]),
                sys_path=[str(item) for item in info["sys_path"]],
                prefix=str(info["prefix"]),
                system=str(info["system"]),
                machine=str(info["machine"]),
                environ=dict(os.environ),
                is_current=False,
                libc=str(info.get("libc") or ""),
                implementation=str(info.get("implementation") or "cpython"),
                free_threaded=bool(info.get("free_threaded")),
            )
        except (ValueError, IndexError, KeyError, TypeError) as exc:
            raise EnvironmentError_(f"{python} did not answer as a Python interpreter") from exc

    # -- helpers ---------------------------------------------------------

    def rooted(self, absolute: str) -> Path:
        """An absolute system path, moved under :attr:`root`."""
        return self.root / absolute.lstrip("/")

    @property
    def is_linux(self) -> bool:
        return self.system == "Linux"

    @property
    def in_container(self) -> bool:
        if not self.is_linux:
            return False
        if self.rooted("/.dockerenv").exists() or self.rooted("/run/.containerenv").exists():
            return True
        return bool(self.environ.get("KUBERNETES_SERVICE_HOST"))

    @property
    def arch(self) -> str:
        """Normalised CPU name: ``x86_64`` or ``aarch64``."""
        m = self.machine.lower()
        if m in ("amd64", "x86_64", "x64"):
            return "x86_64"
        if m in ("arm64", "aarch64"):
            return "aarch64"
        return m
