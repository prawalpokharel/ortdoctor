"""Builders for fake machines: site-packages trees, ELF files and loader caches.

Nothing here needs ONNX Runtime, a GPU or Linux. A :class:`Machine` is a
temporary folder laid out like a Linux box, and the session probe is replaced
by a function that returns what the test says ONNX Runtime printed.
"""

from __future__ import annotations

import base64
import hashlib
import shutil
import struct
from pathlib import Path

import pytest

from ortdoctor import collect as collect_module
from ortdoctor import diagnose as diagnose_module
from ortdoctor.diagnose import diagnose
from ortdoctor.driver import DriverInfo
from ortdoctor.environment import Environment
from ortdoctor.probe import ProbeResult
from ortdoctor.report import CPU, CUDA, Report

LOGS = Path(__file__).parent / "fixtures" / "logs"

PYBIND = "onnxruntime/capi/onnxruntime_pybind11_state.cpython-312-x86_64-linux-gnu.so"

# The dependency lists of the real provider libraries, in file order, read from
# the PyPI wheels of onnxruntime-gpu 1.24.4 and 1.30.0 (cp312, manylinux x86-64).
_SYSTEM = (
    "libdl.so.2",
    "librt.so.1",
    "libpthread.so.0",
    "libstdc++.so.6",
    "libm.so.6",
    "libgcc_s.so.1",
    "libc.so.6",
    "ld-linux-x86-64.so.2",
)
NEEDED_CUDA12 = (
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcurand.so.10",
    "libcufft.so.11",
    "libcudart.so.12",
    "libcudnn.so.9",
    *_SYSTEM,
)
NEEDED_CUDA13 = (
    "libcublasLt.so.13",
    "libcublas.so.13",
    "libcurand.so.10",
    "libcudart.so.13",
    "libcuda.so.1",
    *_SYSTEM,
)

# The extras of the real wheels, from their METADATA files.
EXTRAS_CUDA12 = (
    'nvidia-cuda-nvrtc-cu12~=12.0; extra == "cuda"',
    'nvidia-cuda-runtime-cu12~=12.0; extra == "cuda"',
    'nvidia-cufft-cu12~=11.0; extra == "cuda"',
    'nvidia-curand-cu12~=10.0; extra == "cuda"',
    'nvidia-cudnn-cu12~=9.0; extra == "cudnn"',
)
EXTRAS_CUDA13 = (
    'nvidia-cuda-nvrtc~=13.0; extra == "cuda"',
    'nvidia-cuda-runtime~=13.0; extra == "cuda"',
    'nvidia-cufft~=12.0; extra == "cuda"',
    'nvidia-curand~=10.0; extra == "cuda"',
    'nvidia-cudnn-cu13~=9.0; extra == "cudnn"',
)
# 1.27.0 named packages that are 0.0.1 placeholders on PyPI.
EXTRAS_CUDA13_PLACEHOLDER = (
    'nvidia-cuda-nvrtc-cu13~=13.0; extra == "cuda"',
    'nvidia-cuda-runtime-cu13~=13.0; extra == "cuda"',
    'nvidia-cufft-cu13~=12.0; extra == "cuda"',
    'nvidia-curand-cu13~=10.0; extra == "cuda"',
    'nvidia-cudnn-cu13~=9.0; extra == "cudnn"',
)

CPU_PROVIDERS = ["AzureExecutionProvider", CPU]
GPU_PROVIDERS = ["TensorrtExecutionProvider", CUDA, CPU]


def read_log(name: str) -> str:
    return (LOGS / f"{name}.txt").read_text(encoding="utf-8")


def make_elf(
    path: Path,
    needed: tuple[str, ...] = (),
    *,
    runpath: str | None = None,
    soname: str | None = None,
    machine: int = 62,
    bits: int = 64,
    endian: str = "<",
) -> Path:
    """Write the smallest ELF file that has a dynamic section."""
    strtab = b"\0"
    offsets: dict[str, int] = {}
    for text in [*needed, *(t for t in (runpath, soname) if t)]:
        if text not in offsets:
            offsets[text] = len(strtab)
            strtab += text.encode() + b"\0"

    entries: list[tuple[int, int]] = [(1, offsets[name]) for name in needed]
    if soname:
        entries.append((14, offsets[soname]))
    if runpath:
        entries.append((29, offsets[runpath]))

    is64 = bits == 64
    ehsize, phentsize = (64, 56) if is64 else (52, 32)
    strtab_offset = ehsize + 2 * phentsize
    dyn_offset = strtab_offset + len(strtab)
    entries += [(5, strtab_offset), (10, len(strtab)), (0, 0)]
    dyn = b"".join(struct.pack(endian + ("qQ" if is64 else "iI"), t, v) for t, v in entries)
    total = dyn_offset + len(dyn)

    ident = b"\x7fELF" + bytes([2 if is64 else 1, 1 if endian == "<" else 2, 1]) + b"\0" * 9
    if is64:
        header = struct.pack(
            endian + "HHIQQQIHHHHHH", 3, machine, 1, 0, ehsize, 0, 0, ehsize, phentsize, 2, 0, 0, 0
        )
        load = struct.pack(endian + "IIQQQQQQ", 1, 5, 0, 0, 0, total, total, 0x1000)
        dynamic = struct.pack(
            endian + "IIQQQQQQ", 2, 6, dyn_offset, dyn_offset, dyn_offset, len(dyn), len(dyn), 8
        )
    else:
        header = struct.pack(
            endian + "HHIIIIIHHHHHH", 3, machine, 1, 0, ehsize, 0, 0, ehsize, phentsize, 2, 0, 0, 0
        )
        load = struct.pack(endian + "IIIIIIII", 1, 0, 0, 0, total, total, 5, 0x1000)
        dynamic = struct.pack(
            endian + "IIIIIIII", 2, dyn_offset, dyn_offset, dyn_offset, len(dyn), len(dyn), 6, 4
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ident + header + load + dynamic + strtab + dyn)
    return path


def _digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


class Machine:
    """A fake Linux machine under a temporary folder."""

    def __init__(self, tmp: Path, *, site: str = "venv/lib/python3.12/site-packages") -> None:
        self.tmp = tmp
        self.root = tmp / "root"
        self.root.mkdir()
        self.site = self.root / site
        self.site.mkdir(parents=True)
        self.environ: dict[str, str] = {}
        self.ldconfig: str | None = "0 libs found in cache `/etc/ld.so.cache'\n"
        self.driver = DriverInfo(checked=True, found=True, version="550.54.15", gpus=["Tesla T4"])
        self.probes: dict[str, ProbeResult] = {}
        self.calls: list[str] = []
        self.system = "Linux"
        self.machine = "x86_64"
        # Who owns each path and its mode, as the loader-cache fix sees them:
        # owner_uid for every path, unless owners names the path.
        self.owner_uid = 0
        self.owners: dict[Path, tuple[int, int]] = {}
        # What pip looks at when it picks a wheel.
        self.python_version = "3.12.11"
        self.libc = ""
        self.implementation = "cpython"
        self.free_threaded = False

    # -- installing things -----------------------------------------------

    def write_dist(
        self,
        name: str,
        version: str,
        files: dict[str, bytes],
        *,
        requires: tuple[str, ...] = (),
        extras: tuple[str, ...] = (),
        top_level: str | None = None,
        site: Path | None = None,
    ) -> Path:
        """Install a distribution the way pip does: files, then METADATA and RECORD."""
        site = site or self.site
        for rel, data in files.items():
            target = site / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        provided = sorted({line.split('extra == "')[1].rstrip('"') for line in extras})
        meta = [f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}"]
        meta += [f"Requires-Dist: {line}" for line in (*requires, *extras)]
        meta += [f"Provides-Extra: {extra}" for extra in provided]
        (info / "METADATA").write_text("\n".join(meta) + "\n\n", encoding="utf-8")
        if top_level:
            (info / "top_level.txt").write_text(top_level + "\n", encoding="utf-8")
        rows = [f"{rel},sha256={_digest(data)},{len(data)}" for rel, data in files.items()]
        rows += [f"{info.name}/METADATA,,", f"{info.name}/RECORD,,"]
        (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")
        return info

    def install_ort(
        self,
        name: str = "onnxruntime-gpu",
        version: str = "1.24.4",
        *,
        cuda: str | None = "12.8",
        needed: tuple[str, ...] | None = None,
        extras: tuple[str, ...] | None = None,
        build_info: bool = True,
        site: Path | None = None,
    ) -> None:
        """Install an ONNX Runtime wheel. A later install overwrites shared files."""
        gpu = "gpu" in name
        files: dict[str, bytes] = {
            "onnxruntime/__init__.py": f'__version__ = "{version}"\n'.encode(),
            "onnxruntime/capi/_pybind_state.py": b"# loads the extension module\n",
            PYBIND: f"extension module of {name} {version}".encode(),
        }
        if build_info:
            text = f"package_name = '{name}'\n__version__ = '{version}'\n"
            if gpu and cuda:
                text += f"cuda_version = '{cuda}'\n"
            files["onnxruntime/capi/build_and_package_info.py"] = text.encode()
        if gpu:
            if needed is None:
                needed = NEEDED_CUDA13 if (cuda or "").startswith("13") else NEEDED_CUDA12
            if extras is None:
                extras = EXTRAS_CUDA13 if (cuda or "").startswith("13") else EXTRAS_CUDA12
            scratch = self.tmp / f"elf-{name}-{version}.so"
            make_elf(scratch, needed, runpath="$ORIGIN", soname="libonnxruntime_providers_cuda.so")
            files["onnxruntime/capi/libonnxruntime_providers_cuda.so"] = scratch.read_bytes()
            files["onnxruntime/capi/libonnxruntime_providers_shared.so"] = b"shared"
        self.write_dist(
            name,
            version,
            files,
            requires=("coloredlogs", "numpy>=1.21.6", "packaging"),
            extras=extras or (),
            top_level="onnxruntime",
            site=site,
        )

    def uninstall(self, name: str, version: str) -> None:
        """What ``pip uninstall`` does: delete every file the RECORD lists."""
        info = self.site / f"{name.replace('-', '_')}-{version}.dist-info"
        for row in (info / "RECORD").read_text().splitlines():
            rel = row.split(",")[0]
            (self.site / rel).unlink(missing_ok=True)
        shutil.rmtree(info)

    def install_nvidia(self, package: str, version: str, libs: dict[str, tuple[str, ...]]) -> None:
        """``libs`` maps a folder under ``nvidia/`` to the library names in it."""
        files = {
            f"nvidia/{folder}/lib/{lib}": f"{package} {lib}".encode()
            for folder, names in libs.items()
            for lib in names
        }
        self.write_dist(package, version, files)

    # The folder layout is the real one: nvidia-cuda-runtime-cu12 12.8.90 and
    # nvidia-cuda-runtime 13.0.96 were unpacked to check it. Other version numbers
    # are examples.

    def install_cuda12_wheels(self) -> None:
        self.install_nvidia(
            "nvidia-cublas-cu12", "12.8.4.1", {"cublas": ("libcublasLt.so.12", "libcublas.so.12")}
        )
        self.install_nvidia(
            "nvidia-cuda-runtime-cu12", "12.8.90", {"cuda_runtime": ("libcudart.so.12",)}
        )
        self.install_nvidia(
            "nvidia-cuda-nvrtc-cu12", "12.8.93", {"cuda_nvrtc": ("libnvrtc.so.12",)}
        )
        self.install_nvidia("nvidia-cufft-cu12", "11.3.3.83", {"cufft": ("libcufft.so.11",)})
        self.install_nvidia("nvidia-curand-cu12", "10.3.9.90", {"curand": ("libcurand.so.10",)})
        self.install_nvidia("nvidia-cudnn-cu12", "9.10.2.21", {"cudnn": ("libcudnn.so.9",)})

    def install_cuda13_wheels(self) -> None:
        """CUDA 13 wheels share one folder, ``nvidia/cu13/lib``. cuDNN keeps its own."""
        self.install_nvidia(
            "nvidia-cublas", "13.1.0.3", {"cu13": ("libcublasLt.so.13", "libcublas.so.13")}
        )
        self.install_nvidia("nvidia-cuda-runtime", "13.0.96", {"cu13": ("libcudart.so.13",)})
        self.install_nvidia("nvidia-cuda-nvrtc", "13.0.88", {"cu13": ("libnvrtc.so.13",)})
        self.install_nvidia("nvidia-cufft", "12.0.0.61", {"cu13": ("libcufft.so.12",)})
        self.install_nvidia("nvidia-curand", "10.4.0.35", {"cu13": ("libcurand.so.10",)})
        self.install_nvidia("nvidia-cudnn-cu13", "9.13.0.50", {"cudnn": ("libcudnn.so.9",)})

    def system_lib(self, absolute: str, *, cached: bool = False) -> Path:
        """Put a library at an absolute path on the fake machine."""
        path = self.root / absolute.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"lib")
        if cached:
            line = f"\t{path.name} (libc6,x86-64) => {path}\n"
            self.ldconfig = (self.ldconfig or "") + line
        return path

    def in_container(self) -> None:
        (self.root / ".dockerenv").write_bytes(b"")

    # -- the machine as ortdoctor sees it ---------------------------------

    def env(self) -> Environment:
        return Environment(
            python="python",
            version=self.python_version,
            sys_path=[str(self.site)],
            prefix=str(self.root / "venv"),
            system=self.system,
            machine=self.machine,
            environ=dict(self.environ),
            root=self.root,
            libc=self.libc,
            implementation=self.implementation,
            free_threaded=self.free_threaded,
        )

    def session(
        self,
        got: list[str] | None,
        *,
        available: list[str] | None = None,
        log: str = "",
        error: str | None = None,
        import_error: str | None = None,
        when: str = "plain",
        version: str | None = None,
        has_preload: bool | None = None,
    ) -> None:
        """Say what the session test returns. ``when``: plain, preload or path."""
        self.probes[when] = ProbeResult(
            requested=[CUDA, CPU],
            available_providers=available,
            session_providers=got,
            session_error=error,
            import_error=import_error,
            log=log,
            returncode=0,
            version=version,
            has_preload=has_preload,
        )

    def _run_probe(
        self, env, *, providers=None, model=None, preload=False, dlopen=None, extra_env=None, **_
    ):
        if dlopen is not None:
            self.calls.append("dlopen")
            return ProbeResult(dlopen={})
        when = "preload" if preload else "path" if extra_env else "plain"
        self.calls.append(when)
        self.last_extra_env = extra_env
        self.last_model = model
        result = self.probes.get(when) or self.probes["plain"]
        result.requested = list(providers or [])
        return result

    def examine(self, **kwargs) -> Report:
        report = collect_module.collect(self.env(), **kwargs)
        diagnose(report)
        return report


@pytest.fixture
def machine(tmp_path, monkeypatch) -> Machine:
    m = Machine(tmp_path)
    monkeypatch.setattr(collect_module, "run_probe", m._run_probe)
    monkeypatch.setattr(collect_module, "run_ldconfig", lambda env: m.ldconfig)
    monkeypatch.setattr(collect_module, "query_driver", lambda env: m.driver)
    monkeypatch.setattr(
        diagnose_module,
        "_path_stat",
        lambda path: m.owners.get(Path(path), (m.owner_uid, 0o40755)),
    )
    return m


def codes(report: Report) -> list[str]:
    return [f.code for f in report.findings]


def finding(report: Report, code: str):
    for f in report.findings:
        if f.code == code:
            return f
    raise AssertionError(f"no finding {code!r} in {codes(report)}")


def commands(f) -> list[str]:
    return [c for step in f.steps for fix in step.options for c in fix.commands]


def all_text(f) -> str:
    parts = [f.title, *f.detail]
    for step in f.steps:
        parts.append(step.title)
        for fix in step.options:
            parts += [fix.title, *fix.commands, fix.note or "", fix.checked or ""]
    return "\n".join(parts)
