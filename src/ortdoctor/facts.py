"""Version facts that ortdoctor relies on, each with the place it was read from.

Everything here was checked on 2026-12-04 against one of four sources, and
the table of wheels (GPU_WHEELS) on 2026-12-09:

* DOCS_CUDA_EP, the CUDA Execution Provider page on onnxruntime.ai;
* the metadata and file lists of the ``onnxruntime-gpu`` wheels on PyPI
  (1.18.0, 1.20.2, 1.21.0, 1.24.4, 1.27.0 to 1.32.0), and for GPU_WHEELS the
  file names of every release from 1.11.0 to 1.32.0;
* the metadata and file lists of NVIDIA's ``nvidia-*`` wheels on PyPI;
* NVIDIA_RELEASE_NOTES, the CUDA Toolkit release notes.

When a wheel is installed, ortdoctor prefers what the wheel itself says (its
build info file and the libraries its CUDA provider links against). The tables
below are the fallback and the source of package names for fixes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DOCS_CUDA_EP = "https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html"
DOCS_INSTALL = "https://onnxruntime.ai/docs/install/"
NVIDIA_RELEASE_NOTES = "https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html"

# ``onnxruntime.preload_dlls()`` and ``onnxruntime.print_debug_info()``.
# DOCS_CUDA_EP, section "Preload DLLs": "Since version 1.21.0". The 1.20.2
# wheel has neither function, and the 1.21.0 wheel has both.
PRELOAD_SINCE = (1, 21)

# The wheel records its own CUDA version in
# ``onnxruntime/capi/build_and_package_info.py`` from 1.21.0 on (absent in the
# 1.18.0 and 1.20.2 wheels).
BUILD_INFO_FILE = "build_and_package_info.py"

# ``pip install "onnxruntime-gpu[cuda,cudnn]"``: the extras exist from 1.21.0.
EXTRAS_SINCE = (1, 21)

# Default build of ``onnxruntime-gpu`` on PyPI, by minor version:
# (first minor, last minor, CUDA major, cuDNN major).
#   1.27+     CUDA 13, cuDNN 9   DOCS_CUDA_EP note "Starting with version 1.27";
#                                 the 1.27.0 wheel's extras name cu13 packages.
#   1.19-1.26 CUDA 12, cuDNN 9   DOCS_INSTALL "The default CUDA version for
#                                 onnxruntime-gpu in pypi is 12.x since 1.19.0";
#                                 the 1.26.0 wheel's extras name cu12 packages.
#   1.18      CUDA 11.8, cuDNN 8 DOCS_CUDA_EP table "1.18.x | 11.8 | 8.x |
#                                 Available in PyPI".
#   1.7-1.17  CUDA 11, cuDNN 8   DOCS_CUDA_EP table, CUDA 11.x section.
_PYPI_DEFAULT_BUILDS = (
    ((1, 27), None, 13, 9),
    ((1, 19), (1, 26), 12, 9),
    ((1, 18), (1, 18), 11, 8),
    ((1, 7), (1, 17), 11, 8),
)

# Last minor version whose default PyPI wheel was built for each CUDA major.
LAST_PYPI_MINOR_FOR_CUDA = {11: (1, 18), 12: (1, 26)}
FIRST_PYPI_MINOR_FOR_CUDA = {11: (1, 7), 12: (1, 19), 13: (1, 27)}

# ONNX Runtime also publishes builds for an older CUDA major on its own package
# feeds. The CUDA 11 feed is on DOCS_INSTALL. The CUDA 12 feed listed 1.27.0,
# 1.27.1, 1.28.0 and 1.29.0 on 2026-12-04; ortdoctor has not installed from it.
CUDA_FEEDS = {
    11: "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-11/pypi/simple/",
    12: "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/",
}

# Minimum NVIDIA driver branch for each CUDA major. NVIDIA_RELEASE_NOTES,
# "Table 3 CUDA Toolkit and Minimum Required Driver Version for CUDA Minor
# Version Compatibility": 13.x >= 580, 12.x >= 525, 11.x >= 450.
MIN_DRIVER_BRANCH = {11: 450, 12: 525, 13: 580}

# NVIDIA_RELEASE_NOTES, CUDA 13.0: "Removed support for Maxwell, Pascal, and
# Volta GPUs, corresponding to compute capabilities earlier than Turing."
CUDA13_DROPPED_GPUS = "Maxwell, Pascal and Volta (anything older than Turing)"

# Linux aarch64 wheels of onnxruntime-gpu are on PyPI from 1.29.0
# (manylinux_2_34_aarch64). 1.28.0 and earlier have x86-64 and Windows only.
AARCH64_GPU_SINCE = (1, 29)


@dataclass(frozen=True)
class GpuWheels:
    """Which ``onnxruntime-gpu`` wheels a run of releases has on PyPI."""

    first: tuple[int, int]
    last: tuple[int, int] | None  # None: up to the newest release checked, and open
    pythons: tuple[int, ...]  # CPython 3.x minors, Linux and Windows
    free_threaded: tuple[int, ...]  # CPython 3.x minors with a free-threaded wheel, Linux only
    glibc_x86_64: tuple[int, int]  # the oldest glibc the Linux x86-64 wheels accept
    glibc_aarch64: tuple[int, int] | None  # None: no Linux aarch64 wheel


# From the wheel file names of every onnxruntime-gpu release on PyPI, 1.11.0 to
# 1.32.0 (https://pypi.org/pypi/onnxruntime-gpu/json, read on 2026-12-09).
# Newest first. Every release has Linux x86-64 and Windows x86-64 wheels for
# the same Pythons; there is no wheel for musl, for another CPU, for macOS or
# for an interpreter other than CPython.
GPU_WHEELS = (
    GpuWheels((1, 29), None, (11, 12, 13, 14), (13, 14), (2, 28), (2, 34)),
    GpuWheels((1, 24), (1, 28), (11, 12, 13, 14), (13, 14), (2, 27), None),
    GpuWheels((1, 20), (1, 23), (10, 11, 12, 13), (13,), (2, 27), None),
    GpuWheels((1, 18), (1, 19), (8, 9, 10, 11, 12), (), (2, 27), None),
    GpuWheels((1, 17), (1, 17), (8, 9, 10, 11, 12), (), (2, 28), None),
    GpuWheels((1, 15), (1, 16), (8, 9, 10, 11), (), (2, 17), None),
    GpuWheels((1, 12), (1, 14), (7, 8, 9, 10), (), (2, 17), None),
    GpuWheels((1, 11), (1, 11), (7, 8, 9), (), (2, 17), None),
)
GPU_WHEELS_NEWEST_CHECKED = (1, 32)


@dataclass(frozen=True)
class Platform:
    """What pip looks at when it picks a wheel."""

    system: str  # Linux, Windows or Darwin
    arch: str  # x86_64, aarch64 or another CPU name
    python: tuple[int, int]
    implementation: str = "cpython"
    free_threaded: bool = False
    libc: str = ""  # "glibc 2.41", "musl", or "" when it is not known

    @property
    def glibc(self) -> tuple[int, int] | None:
        m = re.match(r"glibc (\d+)\.(\d+)", self.libc)
        return (int(m.group(1)), int(m.group(2))) if m else None

    @property
    def musl(self) -> bool:
        return self.libc.startswith("musl")

    @property
    def label(self) -> str:
        cpu = {"x86_64": "x86-64"}.get(self.arch, self.arch)
        threads = "free-threaded " if self.free_threaded else ""
        return f"{threads}Python {self.python[0]}.{self.python[1]} on {self.system_name} {cpu}"

    @property
    def system_name(self) -> str:
        return {"Darwin": "macOS"}.get(self.system, self.system)


def _wheel_pythons(row: GpuWheels, p: Platform) -> tuple[int, ...]:
    """The Python 3 minors ``row`` has a wheel for on this system and CPU."""
    if p.implementation != "cpython":
        return ()
    linux_cpu = p.arch == "x86_64" or (p.arch == "aarch64" and row.glibc_aarch64 is not None)
    if p.system == "Linux" and not p.musl and linux_cpu:
        return row.free_threaded if p.free_threaded else row.pythons
    if p.system == "Windows" and p.arch == "x86_64" and not p.free_threaded:
        return row.pythons
    return ()


def _wheel_glibc(row: GpuWheels, p: Platform) -> tuple[int, int] | None:
    if p.system != "Linux":
        return None
    return row.glibc_aarch64 if p.arch == "aarch64" else row.glibc_x86_64


def gpu_wheels_for(p: Platform) -> list[GpuWheels]:
    """The rows of GPU_WHEELS that pip can install on this platform, newest first."""
    out = []
    for row in GPU_WHEELS:
        if p.python[0] != 3 or p.python[1] not in _wheel_pythons(row, p):
            continue
        need = _wheel_glibc(row, p)
        if need is not None and p.glibc is not None and p.glibc < need:
            continue
        out.append(row)
    return out


def gpu_wheel_on_pypi(p: Platform, version: str | None) -> bool | None:
    """Whether PyPI has ``onnxruntime-gpu`` ``version`` for this platform.

    ``None`` when GPU_WHEELS cannot say: the release is older or newer than
    the ones it lists, or the version cannot be read.
    """
    number = version_tuple(version)[:2]
    if len(number) < 2:
        return None
    if any(
        row.first <= number and (row.last is None or number <= row.last)
        for row in gpu_wheels_for(p)
    ):
        return True
    if number < GPU_WHEELS[-1].first or number > GPU_WHEELS_NEWEST_CHECKED:
        return None
    return False


def _minor(version: tuple[int, int]) -> str:
    return f"{version[0]}.{version[1]}"


def _python_list(minors: list[int]) -> str:
    if len(minors) > 2 and minors == list(range(minors[0], minors[-1] + 1)):
        return f"3.{minors[0]} to 3.{minors[-1]}"
    return " and ".join(f"3.{m}" for m in minors)


def no_gpu_wheel_reason(p: Platform) -> str:
    """Why ``gpu_wheels_for`` is empty, with what would have to change."""
    checked = _minor(GPU_WHEELS_NEWEST_CHECKED)
    cpu = {"x86_64": "x86-64"}.get(p.arch, p.arch)
    if p.system not in ("Linux", "Windows"):
        return (
            f"PyPI has onnxruntime-gpu wheels for Linux and Windows only, not for {p.system_name}."
        )
    if p.system == "Windows" and p.arch != "x86_64":
        return f"The Windows wheels of onnxruntime-gpu on PyPI are for x86-64 only, not for {cpu}."
    if p.system == "Linux" and p.arch not in ("x86_64", "aarch64"):
        return (
            "The Linux wheels of onnxruntime-gpu on PyPI are for x86-64 and aarch64 only, not "
            f"for {cpu}."
        )
    if p.implementation != "cpython":
        return (
            "The onnxruntime-gpu wheels on PyPI are built for CPython only, and this "
            f"interpreter is {p.implementation}."
        )
    if p.musl:
        return (
            "The Linux wheels of onnxruntime-gpu on PyPI are built for glibc. This system uses "
            "musl, as Alpine Linux does, so pip finds no wheel here. A glibc system, such as a "
            "Debian or Ubuntu image, is needed."
        )
    rows = [row for row in GPU_WHEELS if _wheel_pythons(row, p)]
    minors = sorted({m for row in rows for m in _wheel_pythons(row, p)})
    kind = "free-threaded Python" if p.free_threaded else "Python"
    here = f"{p.system} {cpu}"
    if p.python[0] != 3 or p.python[1] not in minors:
        if not minors:
            return (
                f"PyPI has no onnxruntime-gpu wheel for {kind} on {here} (checked up to release "
                f"{checked})."
            )
        first = _minor(rows[-1].first)
        span = (
            f"releases {first} to {checked}"
            if rows[0].last is None
            else (f"releases {first} to {_minor(rows[0].last)}")
        )
        text = (
            f"PyPI has no onnxruntime-gpu wheel for {p.label}. On {here} its wheels are for "
            f"{kind} {_python_list(minors)} ({span})."
        )
        if p.python > (3, minors[-1]):
            return (
                text + f" Release {checked} is the newest checked. A later one may add this Python."
            )
        if p.python < (3, minors[0]) or rows[0].last is None:
            return text + " A newer Python is needed."
        return text
    need = min(
        g
        for row in rows
        if p.python[1] in _wheel_pythons(row, p)
        for g in [_wheel_glibc(row, p)]
        if g
    )
    return (
        f"The onnxruntime-gpu wheels for {p.label} need glibc {_minor(need)} or newer, and this "
        f"system has {p.libc}."
    )


def describe_gpu_wheels(p: Platform, rows: list[GpuWheels], missing_cuda: int | None = None) -> str:
    """One or two sentences on what ``rows`` (from ``gpu_wheels_for``) offer."""
    last = rows[0].last
    span = f"from {_minor(rows[-1].first)} on" if last is None else f"up to {_minor(last)}"
    need = _wheel_glibc(rows[0], p)
    glibc = f" (glibc {_minor(need)} or newer)" if need is not None and p.arch == "aarch64" else ""
    majors = sorted(
        {
            build[0]
            for row in rows
            for minor in (row.first, row.last or GPU_WHEELS_NEWEST_CHECKED)
            for build in [pypi_default_build(_minor(minor))]
            if build
        }
    )
    text = f"For {p.label}, PyPI has onnxruntime-gpu wheels {span}{glibc}."
    if majors:
        newest = majors[-1]
        lead = "All of them are" if len(majors) == 1 else "The newest are"
        text += f" {lead} built for CUDA {newest}"
        if newest in MIN_DRIVER_BRANCH:
            text += f", which needs driver {MIN_DRIVER_BRANCH[newest]} or newer"
        text += "."
    if missing_cuda is not None:
        text += f" There is no wheel built for CUDA {missing_cuda}."
    return text


def wheels_cover_cuda(rows: list[GpuWheels], cuda_major: int) -> bool:
    """True when some release in ``rows`` is a default PyPI build for ``cuda_major``."""
    first = FIRST_PYPI_MINOR_FOR_CUDA.get(cuda_major)
    if first is None:
        return False
    last = LAST_PYPI_MINOR_FOR_CUDA.get(cuda_major)
    for row in rows:
        if last is not None and row.first > last:
            continue
        if row.last is not None and row.last < first:
            continue
        return True
    return False


def newest_wheel_cuda(rows: list[GpuWheels]) -> int | None:
    """The CUDA major of the newest release in ``rows``."""
    newest = rows[0].last or GPU_WHEELS_NEWEST_CHECKED
    build = pypi_default_build(_minor(newest))
    return build[0] if build else None


# The CUDA provider lives in one of these files inside ``onnxruntime/capi``.
PROVIDER_LIBRARY_NAMES = {
    "cuda": ("libonnxruntime_providers_cuda.so", "onnxruntime_providers_cuda.dll"),
    "tensorrt": ("libonnxruntime_providers_tensorrt.so", "onnxruntime_providers_tensorrt.dll"),
    "shared": ("libonnxruntime_providers_shared.so", "onnxruntime_providers_shared.dll"),
}

# Short names accepted by ``--require`` and ``assert_providers``.
PROVIDER_ALIASES = {
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "cpu": "CPUExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "directml": "DmlExecutionProvider",
    "dml": "DmlExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "xnnpack": "XnnpackExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "nv_tensorrt_rtx": "NvTensorRTRTXExecutionProvider",
}


def provider_name(name: str) -> str:
    """Turn ``cuda`` or ``CUDAExecutionProvider`` into the full provider name."""
    key = name.strip()
    if key.lower() in PROVIDER_ALIASES:
        return PROVIDER_ALIASES[key.lower()]
    if key.endswith("ExecutionProvider"):
        return key
    known = ", ".join(sorted(PROVIDER_ALIASES))
    raise ValueError(
        f"unknown provider {name!r}: use a full name ending in ExecutionProvider or one of: {known}"
    )


def version_tuple(version: str | None) -> tuple[int, ...]:
    """``'1.24.4'`` -> ``(1, 24, 4)``. Stops at the first non-numeric part."""
    out: list[int] = []
    for part in (version or "").split("."):
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group()))
        if m.end() != len(part):
            break
    return tuple(out)


def pypi_default_build(version: str | None) -> tuple[int, int] | None:
    """(CUDA major, cuDNN major) of the default PyPI GPU wheel for a version."""
    minor = version_tuple(version)[:2]
    if len(minor) < 2:
        return None
    for first, last, cuda, cudnn in _PYPI_DEFAULT_BUILDS:
        if minor >= first and (last is None or minor <= last):
            return cuda, cudnn
    return None


def has_preload(version: str | None) -> bool:
    return version_tuple(version)[:2] >= PRELOAD_SINCE


def pin_for_cuda(cuda_major: int) -> str | None:
    """A pip requirement that selects PyPI wheels built for a CUDA major."""
    first = FIRST_PYPI_MINOR_FOR_CUDA.get(cuda_major)
    last = LAST_PYPI_MINOR_FOR_CUDA.get(cuda_major)
    if first is None:
        return None
    if last is None:
        return f"onnxruntime-gpu>={first[0]}.{first[1]}"
    return f"onnxruntime-gpu>={first[0]}.{first[1]},<{last[0]}.{last[1] + 1}"


# --------------------------------------------------------------------------
# Shared libraries
# --------------------------------------------------------------------------

_SONAME = re.compile(r"^lib(?P<stem>.+?)\.so(?:\.(?P<ver>\d+(?:\.\d+)*))?$")

# Library stem -> NVIDIA pip component. The component is the middle of the
# package name: nvidia-<component>-cu12, or nvidia-<component> for CUDA 13.
_COMPONENT_BY_STEM = {
    "cublas": "cublas",
    "cublasLt": "cublas",
    "nvblas": "cublas",
    "cudart": "cuda-runtime",
    "nvrtc": "cuda-nvrtc",
    "nvrtc-builtins": "cuda-nvrtc",
    "cufft": "cufft",
    "cufftw": "cufft",
    "curand": "curand",
    "nvJitLink": "nvjitlink",
    "cudnn": "cudnn",
}

# cuFFT counts its own major: CUDA 11 ships libcufft.so.10, CUDA 12 .11 and
# CUDA 13 .12 (from the nvidia-cufft* wheels and onnxruntime's preload list).
_CUFFT_MAJOR = {11: 10, 12: 11, 13: 12}

# Libraries that come with the NVIDIA driver. No pip package provides them.
_DRIVER_STEMS = ("cuda", "nvidia-ml", "nvidia-ptxjitcompiler", "nvcuvid", "nvidia-encode")

# A few system libraries that show up in these errors, with the Debian/Ubuntu
# package that provides each one.
SYSTEM_PACKAGE_HINTS = {
    "libz.so.1": "zlib1g",
    "libgomp.so.1": "libgomp1",
    "libstdc++.so.6": "libstdc++6",
    "libgcc_s.so.1": "libgcc-s1",
}


@dataclass(frozen=True)
class Soname:
    """A parsed shared-library name such as ``libcublasLt.so.12``."""

    name: str
    stem: str
    version: str | None

    @property
    def major(self) -> int | None:
        return int(self.version.split(".")[0]) if self.version else None


def parse_soname(name: str) -> Soname | None:
    m = _SONAME.match(name.strip())
    if not m:
        return None
    return Soname(name=name.strip(), stem=m.group("stem"), version=m.group("ver"))


def library_kind(name: str) -> str:
    """``cuda``, ``cudnn``, ``driver``, ``tensorrt`` or ``system``."""
    so = parse_soname(name)
    if so is None:
        return "system"
    if so.stem == "cudnn" or so.stem.startswith("cudnn_"):
        return "cudnn"
    if so.stem in _DRIVER_STEMS:
        return "driver"
    if so.stem in _COMPONENT_BY_STEM:
        return "cuda"
    if so.stem.startswith(("nvinfer", "nvonnxparser")):
        return "tensorrt"
    return "system"


def cuda_major_of(name: str) -> int | None:
    """The CUDA major a CUDA library name implies, when it implies one.

    ``libcublasLt.so.12`` -> 12 and ``libcufft.so.11`` -> 12. Names that do not
    pin a CUDA major (``libcurand.so.10``, cuDNN) give ``None``.
    """
    so = parse_soname(name)
    if so is None or so.major is None or library_kind(name) != "cuda":
        return None
    if so.stem in ("cufft", "cufftw"):
        for cuda, cufft in _CUFFT_MAJOR.items():
            if cufft == so.major:
                return cuda
        return None
    if so.stem == "curand":
        return None
    return so.major


def cudnn_major_of(name: str) -> int | None:
    so = parse_soname(name)
    if so is None or library_kind(name) != "cudnn":
        return None
    return so.major


@dataclass(frozen=True)
class PipLibrary:
    """Where pip gets a library and where the wheel puts it."""

    package: str  # e.g. nvidia-cublas-cu12
    requirement: str  # e.g. nvidia-cudnn-cu12==9.*
    subdir: str  # under site-packages, e.g. nvidia/cublas/lib


def pip_library(name: str, cuda_major: int | None) -> PipLibrary | None:
    """The NVIDIA pip package that ships ``name`` for a CUDA major.

    CUDA 11 and 12 packages are ``nvidia-<component>-cu11`` / ``-cu12`` and
    install into ``nvidia/<component>/lib``. From CUDA 13 the suffix is gone
    (``nvidia-cublas``) and the files are in ``nvidia/cu13/lib``; the
    ``nvidia-*-cu13`` names on PyPI are 0.0.1 placeholders. cuDNN keeps its
    suffix and its own ``nvidia/cudnn/lib`` folder in every scheme.
    """
    so = parse_soname(name)
    if so is None:
        return None
    kind = library_kind(name)
    if kind == "cudnn":
        if cuda_major not in (11, 12, 13) or so.major is None:
            return None
        package = f"nvidia-cudnn-cu{cuda_major}"
        return PipLibrary(package, f"{package}=={so.major}.*", "nvidia/cudnn/lib")
    if kind != "cuda":
        return None
    component = _COMPONENT_BY_STEM[so.stem]
    major = cuda_major or cuda_major_of(name)
    if major in (11, 12):
        package = f"nvidia-{component}-cu{major}"
        return PipLibrary(package, package, f"nvidia/{component.replace('-', '_')}/lib")
    if major == 13:
        package = f"nvidia-{component}"
        if component == "cufft":
            spec = "~=12.0"
        elif component == "curand":
            spec = "~=10.0"
        else:
            spec = "~=13.0"
        return PipLibrary(package, f"{package}{spec}", "nvidia/cu13/lib")
    return None


def expected_libraries(cuda_major: int | None, cudnn_major: int | None) -> list[str]:
    """Libraries onnxruntime's own ``preload_dlls()`` loads for a build.

    Read from ``_get_nvidia_dll_paths`` in the 1.30.0 wheel (Linux branch).
    Used when the provider library's own dependency list cannot be read, and
    to cover libraries the provider opens later instead of linking.
    """
    if cuda_major not in (12, 13):
        return []
    libs = [
        f"libcublasLt.so.{cuda_major}",
        f"libcublas.so.{cuda_major}",
        f"libnvrtc.so.{cuda_major}",
        "libcurand.so.10",
        f"libcufft.so.{_CUFFT_MAJOR[cuda_major]}",
        f"libcudart.so.{cuda_major}",
    ]
    libs.append(f"libcudnn.so.{cudnn_major or 9}")
    return libs


def is_placeholder_requirement(requirement: str) -> bool:
    """True for the ``nvidia-*-cu13`` names, which are 0.0.1 stubs on PyPI.

    The 1.27.0 wheel names them in its ``cuda`` extra, so that extra cannot be
    installed. cuDNN is the exception: ``nvidia-cudnn-cu13`` is a real package.
    """
    m = re.match(r"\s*(nvidia-[a-z0-9-]+)-cu13\b", requirement.lower())
    return bool(m) and m.group(1) != "nvidia-cudnn"
