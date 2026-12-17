"""File-level checks against real wheels from PyPI. Off unless asked for.

The other tests build fake wheels. This one unpacks real ones, in install
order, and checks that ortdoctor reads them the same way. It needs no Linux
and no GPU, because nothing is imported or run.

    pip download --no-deps --only-binary=:all: --python-version 312 --implementation cp \\
        --platform manylinux_2_28_x86_64 -d WHEELS onnxruntime-gpu==1.24.4
    (the same for onnxruntime==1.24.4 and onnxruntime-gpu==1.30.0, and with
    --platform manylinux2014_x86_64 for nvidia-cuda-runtime-cu12==12.8.90 and
    nvidia-cuda-runtime==13.0.96)

    ORTDOCTOR_WHEEL_DIR=WHEELS pytest tests/test_real_wheels.py
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from conftest import EXTRAS_CUDA12, EXTRAS_CUDA13, NEEDED_CUDA12, NEEDED_CUDA13
from ortdoctor.collect import collect
from ortdoctor.diagnose import diagnose
from ortdoctor.environment import Environment

WHEELS = os.environ.get("ORTDOCTOR_WHEEL_DIR")
pytestmark = pytest.mark.skipif(not WHEELS, reason="set ORTDOCTOR_WHEEL_DIR to run")

_KEEP = ("__init__.py", "_pybind_state.py", "build_and_package_info.py")


def _install(tree: Path, pattern: str) -> None:
    """Unpack the files ortdoctor reads, overwriting like pip does."""
    (wheel,) = sorted(Path(WHEELS).glob(pattern))
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            base = name.rsplit("/", 1)[-1]
            wanted = (
                ".dist-info/" in name
                or name.startswith("nvidia/")
                or name == "onnxruntime/__init__.py"
                or (name.startswith("onnxruntime/capi/") and (base in _KEEP or ".so" in base))
            )
            if wanted:
                archive.extract(name, tree)


def _examine(tree: Path, tmp: Path):
    env = Environment(
        python="python",
        version="3.12",
        sys_path=[str(tree)],
        prefix="",
        system="Linux",
        machine="x86_64",
        root=tmp / "empty-root",
    )
    report = collect(env, session=False)
    diagnose(report)
    return report


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    base = tmp_path_factory.mktemp("real-wheels")
    cpu_last, gpu_last, cuda13 = base / "cpu-last", base / "gpu-last", base / "cuda13"
    _install(cpu_last, "onnxruntime_gpu-1.24.4-*.whl")
    _install(cpu_last, "onnxruntime-1.24.4-*.whl")
    _install(gpu_last, "onnxruntime-1.24.4-*.whl")
    _install(gpu_last, "onnxruntime_gpu-1.24.4-*.whl")
    _install(gpu_last, "nvidia_cuda_runtime_cu12-12.8.90-*.whl")
    _install(cuda13, "onnxruntime_gpu-1.30.0-*.whl")
    _install(cuda13, "nvidia_cuda_runtime-13.0.96-*.whl")
    return {"cpu-last": cpu_last, "gpu-last": gpu_last, "cuda13": cuda13, "tmp": base}


def test_cpu_wheel_installed_over_the_gpu_wheel(trees):
    r = _examine(trees["cpu-last"], trees["tmp"])
    assert sorted(d.label for d in r.dists) == ["onnxruntime 1.24.4", "onnxruntime-gpu 1.24.4"]
    assert r.on_disk.owner == "onnxruntime"
    assert "SHA-256" in r.on_disk.owner_evidence
    assert not r.binary_has_cuda
    assert [f.code for f in r.findings] == ["two-wheels-cpu-on-disk"]


def test_gpu_wheel_installed_last(trees):
    r = _examine(trees["gpu-last"], trees["tmp"])
    assert r.on_disk.owner == "onnxruntime-gpu"
    assert tuple(r.linked) == NEEDED_CUDA12
    assert (r.build.cuda_major, r.build.cudnn_major, r.build.cuda_version) == (12, 9, "12.8")
    extras = r.gpu_dist.extras
    assert [f'{req}; extra == "cuda"' for req in extras["cuda"]] == list(EXTRAS_CUDA12[:4])
    assert extras["cudnn"] == ["nvidia-cudnn-cu12~=9.0"]
    cudart = next(lib for lib in r.libs if lib.soname == "libcudart.so.12")
    assert cudart.copies[0].path == trees["gpu-last"] / "nvidia/cuda_runtime/lib/libcudart.so.12"
    assert cudart.copies[0].package == "nvidia-cuda-runtime-cu12 12.8.90"
    assert not cudart.visible
    assert [f.code for f in r.findings][:2] == [
        "two-wheels-gpu-on-disk",
        "cuda-libraries-not-loadable",
    ]


def test_cuda13_wheel(trees):
    r = _examine(trees["cuda13"], trees["tmp"])
    assert [d.label for d in r.dists] == ["onnxruntime-gpu 1.30.0"]
    assert tuple(r.linked) == NEEDED_CUDA13
    assert (r.build.cuda_major, r.build.cudnn_major, r.build.cuda_version) == (13, 9, "13.0")
    extras = r.gpu_dist.extras
    assert [f'{req}; extra == "cuda"' for req in extras["cuda"]] == list(EXTRAS_CUDA13[:4])
    assert extras["cudnn"] == ["nvidia-cudnn-cu13~=9.0"]
    cudart = next(lib for lib in r.libs if lib.soname == "libcudart.so.13")
    assert cudart.copies[0].path == trees["cuda13"] / "nvidia/cu13/lib/libcudart.so.13"
    assert cudart.copies[0].package == "nvidia-cuda-runtime 13.0.96"
    names = [lib.soname for lib in r.libs if not lib.linked]
    assert names == ["libnvrtc.so.13", "libcufft.so.12", "libcudnn.so.9"]
