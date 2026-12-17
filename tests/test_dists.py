from __future__ import annotations

import os

from conftest import EXTRAS_CUDA12, PYBIND
from ortdoctor.dists import (
    find_ort_dists,
    find_requirers,
    inspect_package,
    nvidia_file_owners,
    read_build_info,
    torch_cuda_major,
)


def _look(machine):
    path = [str(machine.site)]
    dists = find_ort_dists(path)
    return dists, inspect_package(path, dists)


def test_gpu_wheel_alone(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    dists, disk = _look(machine)
    assert [(d.name, d.version, d.is_gpu) for d in dists] == [("onnxruntime-gpu", "1.24.4", True)]
    assert dists[0].missing_files == []
    assert dists[0].extras == {
        "cuda": [line.split(";")[0] for line in EXTRAS_CUDA12[:4]],
        "cudnn": ["nvidia-cudnn-cu12~=9.0"],
    }
    assert disk.package_dir == machine.site / "onnxruntime"
    assert disk.has_init
    assert disk.owner == "onnxruntime-gpu"
    assert disk.build_info.cuda_version == "12.8"
    assert disk.provider_libs["cuda"].name == "libonnxruntime_providers_cuda.so"


def test_cpu_wheel_alone(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    dists, disk = _look(machine)
    assert [(d.name, d.is_gpu) for d in dists] == [("onnxruntime", False)]
    assert disk.owner == "onnxruntime"
    assert disk.build_info.package_name == "onnxruntime"
    assert disk.build_info.cuda_version is None
    assert "cuda" not in disk.provider_libs


def test_last_install_owns_the_shared_files(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    dists, disk = _look(machine)
    assert sorted(d.name for d in dists) == ["onnxruntime", "onnxruntime-gpu"]
    assert disk.owner == "onnxruntime"
    assert "SHA-256" in disk.owner_evidence
    assert "onnxruntime 1.24.4" in disk.owner_evidence
    # The GPU wheel's provider library is still there, unused.
    assert "cuda" in disk.provider_libs


def test_ownership_the_other_way_round(machine):
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.install_ort("onnxruntime-gpu", "1.24.4")
    _, disk = _look(machine)
    assert disk.owner == "onnxruntime-gpu"


def test_extension_that_matches_neither_wheel(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    (machine.site / PYBIND).write_bytes(b"something else entirely")
    _, disk = _look(machine)
    assert disk.owner is None
    assert "matches no installed distribution" in disk.owner_evidence


def test_uninstalling_one_wheel_breaks_the_other(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.uninstall("onnxruntime", "1.24.4")
    dists, disk = _look(machine)
    assert [d.name for d in dists] == ["onnxruntime-gpu"]
    assert "onnxruntime/__init__.py" in dists[0].missing_files
    assert PYBIND in dists[0].missing_files
    assert disk.package_dir == machine.site / "onnxruntime"
    assert not disk.has_init


def test_build_info_is_parsed_not_executed(tmp_path):
    capi = tmp_path / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    (capi / "build_and_package_info.py").write_text(
        "raise SystemExit('must never run')\n"
        "package_name = 'onnxruntime-gpu'\n__version__ = \"1.30.0\"\ncuda_version = '13.0'\n"
    )
    info = read_build_info(tmp_path / "onnxruntime")
    assert (info.package_name, info.version, info.cuda_version) == (
        "onnxruntime-gpu",
        "1.30.0",
        "13.0",
    )
    assert read_build_info(tmp_path / "elsewhere") is None


def test_packages_that_require_the_cpu_wheel(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4")
    machine.write_dist("rapidocr-onnxruntime", "1.4.4", {}, requires=("onnxruntime>=1.7.0",))
    machine.write_dist(
        "optimum", "1.23.0", {}, requires=('onnxruntime>=1.11.0; extra == "onnxruntime"',)
    )
    machine.write_dist("needs-gpu", "1.0", {}, requires=("onnxruntime-gpu>=1.19",))
    found = find_requirers([str(machine.site)])
    assert [(r.name, r.optional) for r in found] == [
        ("rapidocr-onnxruntime", False),
        ("optimum", True),
    ]


def test_nvidia_file_owners(machine):
    machine.install_cuda12_wheels()
    owners = nvidia_file_owners([str(machine.site)])
    lib = machine.site / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12"
    assert owners[str(lib)] == "nvidia-cublas-cu12 12.8.4.1"


def test_torch_cuda_major(machine):
    assert torch_cuda_major([str(machine.site)]) is None
    machine.write_dist("torch", "2.5.1+cu121", {})
    assert torch_cuda_major([str(machine.site)]) == ("2.5.1+cu121", 12)


def test_torch_cuda_major_from_its_requirements(machine):
    machine.write_dist(
        "torch",
        "2.6.0",
        {},
        requires=('nvidia-cublas-cu12==12.4.5.8; platform_system == "Linux"',),
    )
    assert torch_cuda_major([str(machine.site)]) == ("2.6.0", 12)


def test_cpu_torch_has_no_cuda_major(machine):
    machine.write_dist("torch", "2.6.0", {}, requires=("filelock",))
    assert torch_cuda_major([str(machine.site)]) is None


def test_a_new_distribution_is_seen_when_the_folder_time_does_not_change(machine):
    # importlib.metadata caches a folder's listing until the folder's modification
    # time changes. Linux timestamps are coarse, so a package installed just after
    # a first look could stay invisible. Here the time is put back by hand, which
    # is what a coarse clock does.
    before = os.stat(machine.site)
    assert torch_cuda_major([str(machine.site)]) is None
    machine.write_dist("torch", "2.5.1+cu121", {})
    os.utime(machine.site, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert os.stat(machine.site).st_mtime_ns == before.st_mtime_ns
    assert torch_cuda_major([str(machine.site)]) == ("2.5.1+cu121", 12)
