"""The facts ortdoctor collects and the findings it derives from them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .dists import OnDisk, OrtDist, Requirer
from .driver import DriverInfo
from .environment import Environment
from .libsearch import LibStatus, SearchSpace
from .logparse import ParsedLog
from .probe import ProbeResult

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"


@dataclass
class Build:
    """Which CUDA and cuDNN the installed build expects, and how that is known."""

    cuda_major: int | None = None
    cuda_source: str | None = None
    cudnn_major: int | None = None
    cudnn_source: str | None = None
    cuda_version: str | None = None  # the full string from the build info file

    def describe(self) -> str:
        if self.cuda_major is None:
            return "unknown"
        if self.cudnn_major is None:
            return f"CUDA {self.cuda_major} ({self.cuda_source})"
        both = f"CUDA {self.cuda_major} and cuDNN {self.cudnn_major}"
        prefix = "the provider library links "
        a, b = self.cuda_source or "", self.cudnn_source or ""
        if a == b:
            return f"{both} ({a})"
        if a.startswith(prefix) and b.startswith(prefix):
            return f"{both} ({a} and {b[len(prefix) :]})"
        return f"CUDA {self.cuda_major} ({a}), cuDNN {self.cudnn_major} ({b})"


@dataclass
class Fix:
    """One way to do a step: a title, the lines to run, and what is known."""

    title: str
    commands: list[str] = field(default_factory=list)
    note: str | None = None
    checked: str | None = None  # what trying it on this machine showed


@dataclass
class Step:
    """A step of a fix. With several options, any one of them does the step."""

    title: str
    options: list[Fix] = field(default_factory=list)


@dataclass
class Finding:
    code: str
    severity: str  # "error", "warning" or "info"
    title: str
    detail: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)


@dataclass
class Report:
    env: Environment
    provider: str = CUDA
    dists: list[OrtDist] = field(default_factory=list)
    on_disk: OnDisk = field(default_factory=OnDisk)
    requirers: list[Requirer] = field(default_factory=list)
    version: str | None = None
    build: Build = field(default_factory=Build)
    probe: ProbeResult | None = None
    parsed: ParsedLog = field(default_factory=ParsedLog)
    linked: list[str] = field(default_factory=list)
    elf_error: str | None = None
    libs: list[LibStatus] = field(default_factory=list)
    space: SearchSpace = field(default_factory=SearchSpace)
    driver: DriverInfo = field(default_factory=DriverInfo)
    preload_probe: ProbeResult | None = None
    path_probe: ProbeResult | None = None
    path_probe_dirs: list[Path] = field(default_factory=list)
    torch: tuple[str, int] | None = None
    model: str | None = None
    log_only: bool = False  # built from pasted log text, not from this machine
    findings: list[Finding] = field(default_factory=list)

    # -- derived ---------------------------------------------------------

    @property
    def got_provider(self) -> bool:
        return self.probe is not None and self.probe.got(self.provider)

    @property
    def active_dists(self) -> list[OrtDist]:
        """Distributions installed into the folder Python imports from."""
        if self.on_disk.package_dir is None:
            return list(self.dists)
        site = self.on_disk.package_dir.parent
        here = [d for d in self.dists if _same(d.location, site)]
        return here or list(self.dists)

    @property
    def gpu_dist(self) -> OrtDist | None:
        """The GPU distribution to name in a fix."""
        active = self.active_dists
        owner = next((d for d in active if d.name == self.on_disk.owner and d.is_gpu), None)
        return owner or next((d for d in active if d.is_gpu), None)

    @property
    def binary_has_cuda(self) -> bool:
        """Whether the build that Python loads has the CUDA provider compiled in."""
        if self.probe is not None and self.probe.available_providers is not None:
            return CUDA in self.probe.available_providers
        owner = next((d for d in self.active_dists if d.name == self.on_disk.owner), None)
        if owner is not None:
            return owner.is_gpu
        info = self.on_disk.build_info
        if info is not None and info.package_name:
            return "gpu" in info.package_name
        return "cuda" in self.on_disk.provider_libs

    @property
    def has_preload(self) -> bool:
        from . import facts

        if self.probe is not None and self.probe.has_preload is not None:
            return self.probe.has_preload
        return facts.has_preload(self.version)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        """True when the provider is in use, or nothing says it is not."""
        if self.probe is not None:
            return self.got_provider
        return not self.errors


def _same(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b
