"""Which ONNX Runtime distributions are installed, and whose files are on disk.

``onnxruntime``, ``onnxruntime-gpu`` and the other variants all install into
the same ``onnxruntime/`` folder. pip keeps one metadata folder per
distribution and lets the last install overwrite the shared files, so the
metadata can say "GPU build installed" while the binaries on disk are the CPU
build. This module reads both and tells them apart.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import facts

_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_ASSIGN = re.compile(
    r"""^\s*(package_name|__version__|cuda_version|cudnn_version)\s*=\s*['"]([^'"]*)['"]""",
    re.MULTILINE,
)


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class RecordEntry:
    sha256: str | None
    size: int | None


@dataclass
class OrtDist:
    name: str
    version: str
    location: Path  # the folder that contains this distribution's onnxruntime/
    has_cuda_provider: bool = False
    record: dict[str, RecordEntry] = field(default_factory=dict)
    extras: dict[str, list[str]] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.name} {self.version}"

    @property
    def is_gpu(self) -> bool:
        return self.has_cuda_provider or self.name in ("onnxruntime-gpu", "ort-nightly-gpu")


@dataclass(frozen=True)
class BuildInfo:
    """Contents of ``onnxruntime/capi/build_and_package_info.py``."""

    package_name: str | None
    version: str | None
    cuda_version: str | None


@dataclass
class OnDisk:
    """What is really inside the ``onnxruntime/`` folder Python will import."""

    package_dir: Path | None = None
    has_init: bool = False
    build_info: BuildInfo | None = None
    pybind: Path | None = None
    provider_libs: dict[str, Path] = field(default_factory=dict)
    owner: str | None = None
    owner_evidence: str | None = None


@dataclass(frozen=True)
class Requirer:
    name: str
    version: str
    requirement: str
    optional: bool


def _distributions(sys_path: Iterable[str]):
    # importlib.metadata keeps each folder's listing until the folder's
    # modification time changes. Where timestamps are coarse, a package installed
    # just before this call would be missed, so the listings are read again.
    # Called on an instance: Python 3.10 defines it without @classmethod.
    importlib.metadata.MetadataPathFinder().invalidate_caches()
    seen = set()
    for dist in importlib.metadata.distributions(path=list(sys_path)):
        try:
            raw = dist.metadata["Name"]
        except Exception:  # a damaged metadata folder
            continue
        if not raw:
            continue
        key = (normalize(raw), dist.version, str(dist.locate_file("")))
        if key in seen:
            continue
        seen.add(key)
        yield normalize(raw), dist


def _top_level(dist) -> list[str]:
    try:
        text = dist.read_text("top_level.txt")
    except Exception:
        text = None
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _record_rows(dist) -> list[tuple[str, str | None, int | None]] | None:
    """Rows of a distribution's RECORD: ``(path, sha256, size)``.

    Read directly, because ``Distribution.files`` leaves out files that are
    missing from disk on Python 3.12 and newer, and the missing ones are the
    interesting ones here.
    """
    try:
        text = dist.read_text("RECORD")
    except Exception:
        text = None
    if not text:
        return None
    rows: list[tuple[str, str | None, int | None]] = []
    for row in csv.reader(text.splitlines()):
        if not row or not row[0]:
            continue
        digest = None
        if len(row) > 1 and row[1].startswith("sha256="):
            digest = row[1][len("sha256=") :]
        size = int(row[2]) if len(row) > 2 and row[2].isdigit() else None
        rows.append((row[0].replace("\\", "/"), digest, size))
    return rows


def find_ort_dists(sys_path: Iterable[str]) -> list[OrtDist]:
    """Every installed distribution that owns an ``onnxruntime/`` package."""
    found: list[OrtDist] = []
    for name, dist in _distributions(sys_path):
        named_like_ort = name == "onnxruntime" or name.startswith(("onnxruntime-", "ort-nightly"))
        top = _top_level(dist)
        if not named_like_ort and "onnxruntime" not in top:
            continue
        location = Path(str(dist.locate_file("")))
        rows = _record_rows(dist)
        if rows is None:
            if "onnxruntime" not in top:
                continue
            found.append(OrtDist(name=name, version=dist.version, location=location))
            continue
        owned = [row for row in rows if row[0].split("/")[0] == "onnxruntime"]
        if not any(rel == "onnxruntime/__init__.py" for rel, _, _ in owned):
            continue
        record: dict[str, RecordEntry] = {}
        has_cuda = False
        for rel, digest, size in owned:
            base = rel.rsplit("/", 1)[-1]
            if "onnxruntime_providers_cuda" in base:
                has_cuda = True
            if not rel.startswith("onnxruntime/capi/"):
                continue
            if "pybind11_state" in base or "providers_" in base or base == facts.BUILD_INFO_FILE:
                record[rel] = RecordEntry(sha256=digest, size=size)
        missing = []
        key_files = ["onnxruntime/__init__.py", "onnxruntime/capi/_pybind_state.py"]
        key_files += [rel for rel in record if "pybind11_state" in rel]
        for rel in key_files:
            if not (location / rel).is_file():
                missing.append(rel)
        extras: dict[str, list[str]] = {}
        for req in dist.requires or []:
            spec, _, marker = req.partition(";")
            m = _EXTRA_MARKER.search(marker)
            if m:
                extras.setdefault(m.group(1), []).append(spec.strip())
        found.append(
            OrtDist(
                name=name,
                version=dist.version,
                location=location,
                has_cuda_provider=has_cuda,
                record=record,
                extras=extras,
                missing_files=missing,
            )
        )
    return found


def read_build_info(package_dir: Path) -> BuildInfo | None:
    """Parse the build info file as text. It is never imported or executed."""
    path = package_dir / "capi" / facts.BUILD_INFO_FILE
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    values = dict(_ASSIGN.findall(text))
    return BuildInfo(
        package_name=values.get("package_name") or None,
        version=values.get("__version__") or None,
        cuda_version=values.get("cuda_version") or None,
    )


def _sha256_record_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")


def inspect_package(sys_path: Iterable[str], dists: list[OrtDist]) -> OnDisk:
    """Look inside the first ``onnxruntime/`` folder on the import path."""
    out = OnDisk()
    for entry in sys_path:
        candidate = Path(entry) / "onnxruntime"
        if (candidate / "__init__.py").is_file():
            out.package_dir, out.has_init = candidate, True
            break
        if out.package_dir is None and candidate.is_dir():
            # A folder without __init__.py: what an uninstall leaves behind.
            out.package_dir = candidate
    if out.package_dir is None:
        return out

    capi = out.package_dir / "capi"
    out.build_info = read_build_info(out.package_dir)
    binaries = sorted(capi.glob("onnxruntime_pybind11_state*.so")) + sorted(
        capi.glob("onnxruntime_pybind11_state*.pyd")
    )
    out.pybind = binaries[0] if binaries else None
    for key, names in facts.PROVIDER_LIBRARY_NAMES.items():
        for name in names:
            if (capi / name).is_file():
                out.provider_libs[key] = capi / name
                break

    site = out.package_dir.parent
    here = [d for d in dists if _same_path(d.location, site)]
    if out.pybind is not None and here:
        rel = out.pybind.relative_to(site).as_posix()
        out.owner, out.owner_evidence = _find_owner(out.pybind, rel, here)
    return out


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def _find_owner(binary: Path, rel: str, dists: list[OrtDist]) -> tuple[str | None, str]:
    try:
        size = binary.stat().st_size
    except OSError as exc:
        return None, f"cannot read {binary.name}: {exc}"
    same_size = [d for d in dists if rel in d.record and d.record[rel].size == size]
    if not same_size:
        return None, f"{binary.name} matches no installed distribution's file list"
    digest = _sha256_record_digest(binary)
    for d in same_size:
        if d.record[rel].sha256 == digest:
            return d.name, f"SHA-256 of {binary.name} matches the file list of {d.label}"
    for d in same_size:
        if d.record[rel].sha256 is None:
            return d.name, f"size of {binary.name} matches the file list of {d.label}"
    return None, f"{binary.name} matches no installed distribution's file list"


def find_requirers(sys_path: Iterable[str], target: str = "onnxruntime") -> list[Requirer]:
    """Installed distributions that depend on ``target`` by name."""
    out: list[Requirer] = []
    for name, dist in _distributions(sys_path):
        if name == target:
            continue
        for req in dist.requires or []:
            m = _REQ_NAME.match(req)
            if not m or normalize(m.group(1)) != target:
                continue
            marker = req.partition(";")[2]
            out.append(
                Requirer(
                    name=name,
                    version=dist.version,
                    requirement=req.strip(),
                    optional=bool(_EXTRA_MARKER.search(marker)),
                )
            )
            break
    return sorted(out, key=lambda r: (r.optional, r.name))


def nvidia_file_owners(sys_path: Iterable[str]) -> dict[str, str]:
    """Map ``<site>/nvidia/.../lib*.so*`` paths to the pip package that owns them."""
    owners: dict[str, str] = {}
    for name, dist in _distributions(sys_path):
        if not name.startswith("nvidia-"):
            continue
        try:
            files = dist.files or []
        except Exception:
            continue
        for f in files:
            if f.parts[:1] == ("nvidia",) and ".so" in f.name:
                owners[str(Path(str(dist.locate_file(f))))] = f"{name} {dist.version}"
    return owners


def torch_cuda_major(sys_path: Iterable[str]) -> tuple[str, int] | None:
    """(torch version, CUDA major) when a CUDA build of PyTorch is installed."""
    for name, dist in _distributions(sys_path):
        if name != "torch":
            continue
        version = dist.version
        m = re.search(r"\+cu(\d{2})", version)
        if m:
            return version, int(m.group(1))
        for req in dist.requires or []:
            spec = req.partition(";")[0]
            m = re.match(r"\s*nvidia-cublas(-cu(\d+))?\b(.*)", spec.lower())
            if not m:
                continue
            if m.group(2):
                return version, int(m.group(2))
            v = re.search(r"(\d+)\.", m.group(3))
            if v:
                return version, int(v.group(1))
        return None
    return None
