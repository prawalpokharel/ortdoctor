"""Find copies of a shared library and decide whether the loader can see them.

The Linux dynamic loader looks in the run path of the library that asks, in
``LD_LIBRARY_PATH``, in the cache that ``ldconfig`` builds, and in a few
built-in folders. It does not look in ``site-packages/nvidia/*/lib``, which is
where pip puts the CUDA libraries. So a library can be installed and still be
"not found". This module separates the two situations.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import facts
from .environment import Environment

_LDCONFIG_LINE = re.compile(r"^\s+(\S+)\s+\(([^)]*)\)\s+=>\s+(\S.*?)\s*$")

# Folders the loader searches even with an empty cache. Debian and Ubuntu build
# the loader to search the machine's own multiarch folders as well.
_TRUSTED_DIRS = ("/lib", "/usr/lib", "/lib64", "/usr/lib64")
_MULTIARCH_DIRS = {
    "x86_64": ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu"),
    "aarch64": ("/lib/aarch64-linux-gnu", "/usr/lib/aarch64-linux-gnu"),
}

# Other places a CUDA library is often installed. The loader finds these only
# when ``ldconfig`` has put them in its cache.
_SYSTEM_GLOBS = (
    "/usr/local/cuda/lib64",
    "/usr/local/cuda-*/lib64",
    "/usr/local/cuda/targets/*/lib",
    "/usr/local/cuda-*/targets/*/lib",
    "/opt/cuda/lib64",
    "/usr/local/lib",
    "/usr/lib/wsl/lib",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu",
    "/lib/x86_64-linux-gnu",
    "/lib/aarch64-linux-gnu",
)

WHERE_RUNPATH = "run path of the provider library"
WHERE_ENV = "LD_LIBRARY_PATH"
WHERE_CACHE = "loader cache"
WHERE_TRUSTED = "system library folder"
WHERE_PIP = "pip package folder"
WHERE_TORCH = "PyTorch lib folder"
WHERE_PREFIX = "environment lib folder"
WHERE_SYSTEM = "system folder that is not in the loader cache"


@dataclass(frozen=True)
class Copy:
    path: Path
    where: str
    visible: bool
    package: str | None = None

    @property
    def directory(self) -> Path:
        return self.path.parent


@dataclass
class LibStatus:
    soname: str
    kind: str  # cuda, cudnn, driver, tensorrt or system
    linked: bool  # True: in the provider's dependency list. False: opened later.
    copies: list[Copy] = field(default_factory=list)
    other_versions: list[Copy] = field(default_factory=list)
    loader_ok: bool | None = None  # result of a real dlopen, when one was run
    loader_error: str | None = None

    @property
    def visible(self) -> bool:
        return any(c.visible for c in self.copies)

    @property
    def resolvable(self) -> bool:
        """Whether the loader finds it: the dlopen result when there is one."""
        return self.loader_ok if self.loader_ok is not None else self.visible

    @property
    def hidden_copies(self) -> list[Copy]:
        return [c for c in self.copies if not c.visible]


@dataclass
class SearchSpace:
    visible_dirs: list[tuple[Path, str]] = field(default_factory=list)
    hidden_dirs: list[tuple[Path, str]] = field(default_factory=list)
    cache: dict[str, list[Path]] = field(default_factory=dict)
    cache_available: bool = False


def parse_ldconfig(text: str | None) -> dict[str, list[Path]]:
    """Parse ``ldconfig -p`` output into ``{library name: [paths]}``."""
    cache: dict[str, list[Path]] = {}
    for line in (text or "").splitlines():
        m = _LDCONFIG_LINE.match(line)
        if m:
            cache.setdefault(m.group(1), []).append(Path(m.group(3)))
    return cache


def run_ldconfig(env: Environment) -> str | None:
    """Output of ``ldconfig -p``, or ``None`` when it cannot be run."""
    if not env.is_linux or env.root != Path("/"):
        return None
    candidates = [shutil.which("ldconfig"), "/sbin/ldconfig", "/usr/sbin/ldconfig"]
    for exe in candidates:
        if not exe or not os.path.exists(exe):
            continue
        try:
            done = subprocess.run(
                [exe, "-p"], capture_output=True, text=True, timeout=30, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0 and done.stdout:
            return done.stdout
    return None


def ld_library_path_dirs(env: Environment) -> list[Path]:
    raw = env.environ.get("LD_LIBRARY_PATH", "")
    return [Path(p) for p in re.split(r"[:;]", raw) if p]


def build_search_space(
    env: Environment,
    runpath_dirs: Iterable[Path] = (),
    ldconfig_text: str | None = None,
) -> SearchSpace:
    space = SearchSpace()
    space.cache = parse_ldconfig(ldconfig_text)
    space.cache_available = ldconfig_text is not None

    for d in runpath_dirs:
        space.visible_dirs.append((Path(d), WHERE_RUNPATH))
    for d in ld_library_path_dirs(env):
        space.visible_dirs.append((d, WHERE_ENV))
    for d in _TRUSTED_DIRS:
        space.visible_dirs.append((env.rooted(d), WHERE_TRUSTED))
    if env.rooted("/etc/debian_version").exists():
        for d in _MULTIARCH_DIRS.get(env.arch, ()):
            space.visible_dirs.append((env.rooted(d), WHERE_TRUSTED))

    for entry in env.sys_path:
        base = Path(entry)
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for sub in sorted(nvidia.iterdir()):
                if (sub / "lib").is_dir():
                    space.hidden_dirs.append((sub / "lib", WHERE_PIP))
        if (base / "torch" / "lib").is_dir():
            space.hidden_dirs.append((base / "torch" / "lib", WHERE_TORCH))
        if (base / "tensorrt_libs").is_dir():
            space.hidden_dirs.append((base / "tensorrt_libs", WHERE_PIP))
    if env.prefix:
        space.hidden_dirs.append((Path(env.prefix) / "lib", WHERE_PREFIX))
    for pattern in _SYSTEM_GLOBS:
        rooted = env.rooted(pattern)
        if "*" in pattern:
            anchor = env.root
            matches = sorted(anchor.glob(pattern.lstrip("/")))
        else:
            matches = [rooted]
        for d in matches:
            space.hidden_dirs.append((d, WHERE_SYSTEM))
    return space


def _real(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


class _Listing:
    """Directory listings, read once each."""

    def __init__(self) -> None:
        self._names: dict[str, list[str]] = {}

    def names(self, directory: Path) -> list[str]:
        key = str(directory)
        if key not in self._names:
            try:
                with os.scandir(directory) as it:
                    self._names[key] = [e.name for e in it if e.name.startswith("lib")]
            except OSError:
                self._names[key] = []
        return self._names[key]


def find_library(
    soname: str,
    space: SearchSpace,
    *,
    linked: bool = True,
    owners: dict[str, str] | None = None,
    listing: _Listing | None = None,
) -> LibStatus:
    """Locate every copy of ``soname`` and of other versions of the same library."""
    listing = listing or _Listing()
    owners = owners or {}
    status = LibStatus(soname=soname, kind=facts.library_kind(soname), linked=linked)
    parsed = facts.parse_soname(soname)
    seen: dict[str, Copy] = {}

    def add(path: Path, where: str, visible: bool) -> None:
        key = _real(path)
        old = seen.get(key)
        if old is not None and (old.visible or not visible):
            return
        seen[key] = Copy(path=path, where=where, visible=visible, package=owners.get(str(path)))

    cached = space.cache.get(soname, [])
    cached_real = {_real(p) for p in cached}
    for path in cached:
        if path.exists():
            add(path, WHERE_CACHE, True)
    for directory, where in space.visible_dirs:
        if soname in listing.names(directory) and (directory / soname).exists():
            add(directory / soname, where, True)
    for directory, where in space.hidden_dirs:
        if soname in listing.names(directory) and (directory / soname).exists():
            path = directory / soname
            add(path, where, _real(path) in cached_real)
    status.copies = sorted(seen.values(), key=lambda c: (not c.visible, str(c.path)))

    if parsed is not None and parsed.version is not None:
        pattern = re.compile(rf"^lib{re.escape(parsed.stem)}\.so\.(\d+)(?:\.\d+)*$")
        others: dict[tuple[str, int], Copy] = {}

        def consider(path: Path, where: str, visible: bool) -> None:
            m = pattern.match(path.name)
            if not m or int(m.group(1)) == parsed.major:
                return
            key = (_real(path.parent), int(m.group(1)))
            old = others.get(key)
            if old is None or len(path.name) < len(old.path.name):
                others[key] = Copy(path, where, visible, owners.get(str(path)))

        for name, paths in space.cache.items():
            if pattern.match(name):
                for path in paths:
                    consider(path.parent / name, WHERE_CACHE, True)
        for directory, where in space.visible_dirs:
            for name in listing.names(directory):
                consider(directory / name, where, True)
        for directory, where in space.hidden_dirs:
            for name in listing.names(directory):
                consider(directory / name, where, False)
        status.other_versions = sorted(others.values(), key=lambda c: str(c.path))
    return status


def find_libraries(
    sonames: Iterable[tuple[str, bool]],
    space: SearchSpace,
    owners: dict[str, str] | None = None,
) -> list[LibStatus]:
    listing = _Listing()
    return [
        find_library(name, space, linked=linked, owners=owners, listing=listing)
        for name, linked in sonames
    ]
