"""Whole diagnoses on fake machines: the facts in, the problem and the fix text out."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import (
    CPU_PROVIDERS,
    EXTRAS_CUDA13_PLACEHOLDER,
    GPU_PROVIDERS,
    all_text,
    codes,
    commands,
    finding,
    read_log,
)
from ortdoctor.driver import DriverInfo
from ortdoctor.environment import Environment
from ortdoctor.render import render_report
from ortdoctor.report import CPU, CUDA

MISSING_12 = "ragflow-15687-libcublaslt12"
MISSING_13 = "rembg-849-libcublaslt13"
NOT_AVAILABLE = "latentsync-225-not-available"

INSTALL_12 = (
    "python -m pip install nvidia-cublas-cu12 nvidia-curand-cu12 nvidia-cufft-cu12 "
    "nvidia-cuda-runtime-cu12 'nvidia-cudnn-cu12==9.*' nvidia-cuda-nvrtc-cu12"
)


def site_glob(machine) -> str:
    return f"{machine.site}/nvidia/*/lib"


# --------------------------------------------------------------------------
# Case 1: a library is missing
# --------------------------------------------------------------------------


def test_libraries_installed_by_pip_but_not_visible(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="preload")
    machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="path")
    r = machine.examine()

    assert not r.ok
    assert codes(r) == ["cuda-libraries-not-loadable"]
    f = finding(r, "cuda-libraries-not-loadable")
    assert f.severity == "error"
    assert f.title == "The CUDA 12 libraries are installed, but the loader cannot see them"
    text = all_text(f)
    assert "The log names libcublasLt.so.12 as the library that could not be opened." in text
    assert (
        f"Installed by pip under {machine.site}/nvidia: libcublasLt.so.12, libcublas.so.12, "
        "libcurand.so.10, libcufft.so.11, libcudart.so.12, libcudnn.so.9, libnvrtc.so.12."
    ) in text
    assert "The dynamic loader looks in LD_LIBRARY_PATH" in text

    # Nothing has to be installed, so there is one step with three ways to do it.
    assert len(f.steps) == 1
    preload, export, conf = f.steps[0].options
    assert preload.commands == ["import onnxruntime", "onnxruntime.preload_dlls()"]
    assert preload.checked == "Tried here: with this, the session gets CUDAExecutionProvider."
    assert export.commands == [
        f'export LD_LIBRARY_PATH="$(ls -d {site_glob(machine)} | paste -sd: -)'
        '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
    ]
    assert export.checked == "Tried here: with this, the session gets CUDAExecutionProvider."
    assert conf.commands == [
        f"ls -d {site_glob(machine)} > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig"
    ]

    # The path fix was really tried with the folders that hold the libraries.
    assert machine.calls == ["plain", "preload", "path"]
    tried = machine.last_extra_env["LD_LIBRARY_PATH"].split(":")
    assert str(machine.site / "nvidia/cublas/lib") in tried
    assert str(machine.site / "nvidia/cudnn/lib") in tried


def test_build_facts_come_from_the_installed_wheel(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine()
    assert r.version == "1.24.4"
    assert r.build.cuda_major == 12
    assert r.build.cuda_source == "the provider library links libcublasLt.so.12"
    assert r.build.cudnn_major == 9
    assert r.build.cuda_version == "12.8"
    assert "libcublasLt.so.12" in r.linked
    # Linked libraries first, then the ones ONNX Runtime opens on demand.
    assert [lib.soname for lib in r.libs if not lib.linked] == ["libnvrtc.so.12"]


def test_libraries_not_installed_uses_the_wheels_own_extras(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine()

    f = finding(r, "cuda-libraries-not-loadable")
    assert f.title == "The CUDA 12 libraries this build needs are not installed"
    assert "No copy on this machine: libcublasLt.so.12" in all_text(f)
    assert [s.title for s in f.steps] == [
        "Install the missing libraries",
        "Make the libraries visible to the loader",
    ]
    install = f.steps[0].options[0]
    assert install.commands == ['python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.24.4"']
    assert "nvidia-cudnn-cu12~=9.0" in install.note
    # Nothing was there to try, so no result is claimed.
    assert machine.calls == ["plain"]
    assert all(fix.checked is None for fix in f.steps[1].options)
    assert f.steps[1].options[0].commands == ["import onnxruntime", "onnxruntime.preload_dlls()"]


def test_older_wheel_without_extras_or_preload(machine):
    machine.install_ort("onnxruntime-gpu", "1.20.1", cuda="12.4", extras=(), build_info=False)
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine()

    assert r.version == "1.20.1"
    assert not r.has_preload
    f = finding(r, "cuda-libraries-not-loadable")
    assert commands(f)[0] == INSTALL_12
    titles = [fix.title for fix in f.steps[1].options]
    assert not any("preload_dlls" in t for t in titles)
    assert "preload_dlls" not in all_text(f)
    assert len(f.steps[1].options) == 2


def test_placeholder_extras_are_replaced_by_real_package_names(machine):
    # onnxruntime-gpu 1.27.0 names nvidia-*-cu13 packages, which are stubs on PyPI.
    machine.install_ort("onnxruntime-gpu", "1.27.0", cuda="13.0", extras=EXTRAS_CUDA13_PLACEHOLDER)
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    r = machine.examine()

    assert codes(r) == ["cuda-libraries-not-loadable"]
    f = finding(r, "cuda-libraries-not-loadable")
    assert f.title == "The CUDA 13 libraries this build needs are not installed"
    install = f.steps[0].options[0]
    assert install.commands == [
        "python -m pip install 'nvidia-cublas~=13.0' 'nvidia-curand~=10.0' "
        "'nvidia-cuda-runtime~=13.0' 'nvidia-cuda-nvrtc~=13.0' 'nvidia-cufft~=12.0' "
        "'nvidia-cudnn-cu13==9.*'"
    ]
    assert "placeholders on PyPI" in install.note
    assert "[cuda,cudnn]" not in all_text(f)


def test_cuda13_wheels_in_their_shared_folder(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="preload")
    machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="path")
    r = machine.examine()

    f = finding(r, "cuda-libraries-not-loadable")
    assert f.title == "The CUDA 13 libraries are installed, but the loader cannot see them"
    assert f"Installed by pip under {machine.site}/nvidia: libcublasLt.so.13" in all_text(f)
    assert sorted(machine.last_extra_env["LD_LIBRARY_PATH"].split(":")) == [
        str(machine.site / "nvidia/cu13/lib"),
        str(machine.site / "nvidia/cudnn/lib"),
    ]


def test_some_installed_and_some_not(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_nvidia(
        "nvidia-cublas-cu12", "12.8.4.1", {"cublas": ("libcublasLt.so.12", "libcublas.so.12")}
    )
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    machine.session([CPU], available=GPU_PROVIDERS, when="path", log=read_log(MISSING_12))
    r = machine.examine()
    f = finding(r, "cuda-libraries-not-loadable")
    assert f.title == (
        "5 of the CUDA 12 libraries are not installed, and 2 are where the loader cannot see them"
    )
    assert len(f.steps) == 2
    # After the install more folders exist, so the fix lists them with a pattern.
    assert site_glob(machine) in commands(f)[-1]


def test_a_fix_that_was_tried_and_did_not_help(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    machine.session([CPU], available=GPU_PROVIDERS, when="preload", log=read_log(MISSING_12))
    machine.session(
        [CPU], available=GPU_PROVIDERS, when="path", log=read_log("rembg-849-no-device")
    )
    r = machine.examine()
    preload, export, _ = finding(r, "cuda-libraries-not-loadable").steps[0].options
    assert preload.checked == "Tried here: it did not help. libcublasLt.so.12 is still not found."
    assert export.checked == (
        "Tried here: the library error is gone. ONNX Runtime now stops at the next problem: "
        "CUDA failure 100: no CUDA-capable device is detected"
    )


def test_no_verify_runs_one_session_only(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine(verify=False)
    assert machine.calls == ["plain"]
    assert "Tried here" not in all_text(finding(r, "cuda-libraries-not-loadable"))


def test_in_a_container_the_loader_cache_fix_comes_first(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.in_container()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine(verify=False)
    first = finding(r, "cuda-libraries-not-loadable").steps[0].options[0]
    assert first.commands[0].endswith("> /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig")
    assert "Dockerfile" in first.note


def test_system_cuda_outside_the_loader_cache(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    folder = "/usr/local/cuda-12.4/lib64"
    for name in ("libcublasLt.so.12", "libcublas.so.12", "libcudart.so.12", "libcufft.so.11"):
        machine.system_lib(f"{folder}/{name}")
    for name in ("libcurand.so.10", "libnvrtc.so.12"):
        machine.system_lib(f"{folder}/{name}")
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcudnn.so.9", cached=True)
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="path")
    r = machine.examine()
    f = finding(r, "cuda-libraries-not-loadable")
    real = machine.root / folder.lstrip("/")
    assert f'export LD_LIBRARY_PATH="{real}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"' in commands(f)
    assert f"printf '%s\\n' {real} > /etc/ld.so.conf.d/cuda-libs.conf && ldconfig" in commands(f)
    # preload_dlls() only knows the pip folders, so it is not offered here.
    assert "preload_dlls" not in all_text(f)


def test_file_inspection_alone_finds_the_problem(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    r = machine.examine(session=False)
    assert machine.calls == []
    assert r.probe is None
    assert codes(r) == ["cuda-libraries-not-loadable"]
    assert not r.ok


# --------------------------------------------------------------------------
# Case 2: two wheels in one folder
# --------------------------------------------------------------------------


def test_cpu_wheel_installed_over_the_gpu_wheel(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.write_dist("rapidocr-onnxruntime", "1.4.4", {}, requires=("onnxruntime>=1.7.0",))
    machine.session([CPU], available=CPU_PROVIDERS, log=read_log(NOT_AVAILABLE))
    r = machine.examine()

    assert not r.ok
    assert codes(r) == ["two-wheels-cpu-on-disk"]
    f = finding(r, "two-wheels-cpu-on-disk")
    assert f.severity == "error"
    assert f.title.startswith("The CPU wheel has overwritten the GPU wheel")
    text = all_text(f)
    assert f"are both installed into {machine.site}/onnxruntime" in text
    assert "SHA-256 of onnxruntime_pybind11_state" in text
    assert "matches the file list of onnxruntime 1.24.4" in text
    assert (
        "Providers in the build that loads: AzureExecutionProvider, CPUExecutionProvider." in text
    )
    assert "libonnxruntime_providers_cuda.so is still there from the GPU wheel" in text

    both, over = f.steps[0].options
    assert sorted(both.commands[0].split()[5:]) == ["onnxruntime", "onnxruntime-gpu"]
    assert both.commands[0].startswith("python -m pip uninstall -y ")
    assert both.commands[1] == "python -m pip install onnxruntime-gpu==1.24.4"
    assert "Uninstalling only the CPU wheel is not enough" in both.note
    assert over.commands == [
        "python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.24.4"
    ]
    assert "rapidocr-onnxruntime 1.4.4" in over.note


def test_two_wheels_with_the_gpu_files_on_disk_is_a_warning(machine):
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    folders = sorted((machine.site / "nvidia").glob("*/lib"))
    machine.environ["LD_LIBRARY_PATH"] = ":".join(str(f) for f in folders)
    machine.session([CUDA, CPU], available=GPU_PROVIDERS)
    r = machine.examine()

    assert r.ok
    assert codes(r) == ["two-wheels-gpu-on-disk"]
    f = finding(r, "two-wheels-gpu-on-disk")
    assert f.severity == "warning"
    assert "this works today" in all_text(f)
    assert (
        render_report(r)
        .rstrip()
        .endswith("Result: CUDAExecutionProvider is in use, with warnings.")
    )


def test_uninstalling_the_cpu_wheel_leaves_a_broken_install(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.uninstall("onnxruntime", "1.24.4")
    machine.session(
        None, error="AttributeError: module 'onnxruntime' has no attribute 'InferenceSession'"
    )
    r = machine.examine()

    assert not r.ok
    assert codes(r) == ["broken-install"]
    f = finding(r, "broken-install")
    text = all_text(f)
    assert "onnxruntime-gpu 1.24.4 is registered, but its files are gone" in text
    assert "has no attribute 'InferenceSession'" in text
    assert commands(f) == [
        "python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.24.4"
    ]


def test_an_install_later_on_the_import_path_is_shadowed(machine):
    other = machine.root / "usr/lib/python3/dist-packages"
    other.mkdir(parents=True)
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8", site=other)
    machine.session([CPU], available=CPU_PROVIDERS, log=read_log(NOT_AVAILABLE))
    env = machine.env()
    env.sys_path.append(str(other))

    from ortdoctor.collect import collect
    from ortdoctor.diagnose import diagnose

    r = collect(env)
    diagnose(r)
    assert codes(r) == ["shadowed-install", "cpu-only-build"]
    assert f"onnxruntime-gpu 1.24.4 in {other} comes later" in all_text(
        finding(r, "shadowed-install")
    )


# --------------------------------------------------------------------------
# Case 3: the build has no GPU provider
# --------------------------------------------------------------------------


def test_cpu_only_wheel(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS, log=read_log(NOT_AVAILABLE))
    r = machine.examine()

    assert not r.ok
    assert codes(r) == ["cpu-only-build"]
    f = finding(r, "cpu-only-build")
    assert f.title == "This ONNX Runtime build has no CUDA provider"
    text = all_text(f)
    assert "Installed: onnxruntime 1.30.0. It has no CUDA provider." in text
    assert "Providers in this build: AzureExecutionProvider, CPUExecutionProvider." in text
    # The driver here is 550, too old for the CUDA 13 builds, so the fix pins CUDA 12.
    assert commands(f) == [
        "python -m pip uninstall -y onnxruntime",
        "python -m pip install 'onnxruntime-gpu>=1.19,<1.27'",
    ]
    assert "The driver here is 550.54.15" in text
    assert "Do not install the two side by side" in text
    # No library or driver advice is added to a build that cannot use it.
    assert machine.calls == ["plain"]


def test_cpu_only_wheel_with_a_new_driver(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=CPU_PROVIDERS)
    r = machine.examine()
    f = finding(r, "cpu-only-build")
    assert commands(f)[1] == "python -m pip install onnxruntime-gpu"
    assert 'For CUDA 12 install "onnxruntime-gpu>=1.19,<1.27" instead.' in all_text(f)


def test_cpu_only_wheel_next_to_a_cuda12_torch(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.write_dist("torch", "2.5.1+cu121", {})
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert commands(f)[1] == "python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"
    assert "torch 2.5.1+cu121 is built for CUDA 12" in all_text(f)


def test_cpu_only_wheel_without_any_driver(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.driver = DriverInfo(checked=True, found=False)
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert "nvidia-smi was not found here either" in all_text(f)


def test_cpu_only_wheel_on_linux_arm(machine):
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert (
        "For Python 3.12 on Linux aarch64, PyPI has onnxruntime-gpu wheels from 1.29 on"
        in all_text(f)
    )


def test_macos_has_no_cuda_build(machine):
    machine.system = "Darwin"
    machine.machine = "arm64"
    machine.driver = DriverInfo(checked=False)
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=["CoreMLExecutionProvider", "AzureExecutionProvider", CPU])
    r = machine.examine()
    f = finding(r, "cpu-only-build")
    assert f.steps == []
    assert "There is no CUDA build of ONNX Runtime for macOS" in all_text(f)
    assert "CoreMLExecutionProvider, which this build has." in all_text(f)


def test_nothing_installed(machine):
    machine.session(None, import_error="ModuleNotFoundError: No module named 'onnxruntime'")
    r = machine.examine()
    assert codes(r) == ["no-onnxruntime"]
    assert "ortdoctor --python /path/to/python" in all_text(finding(r, "no-onnxruntime"))


# --------------------------------------------------------------------------
# CUDA 12 against CUDA 13
# --------------------------------------------------------------------------


def test_cuda13_build_on_a_machine_with_cuda12_libraries(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda12_wheels()
    machine.write_dist("torch", "2.5.1+cu121", {})
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    r = machine.examine()

    assert codes(r) == ["cuda-version-mismatch"]
    f = finding(r, "cuda-version-mismatch")
    assert f.title == "This build needs CUDA 13, and the CUDA libraries here are CUDA 12"
    text = all_text(f)
    assert "onnxruntime-gpu 1.30.0 is built for CUDA 13" in text
    assert f"The CUDA 12 libraries here were installed by pip under {machine.site}/nvidia." in text
    assert "torch 2.5.1+cu121 is built for CUDA 12 and brought those libraries." in text
    downgrade, add = f.steps[0].options
    assert downgrade.commands == ["python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"]
    assert "1.26 is the last release line whose PyPI wheel is built for CUDA 12" in downgrade.note
    assert add.commands == ['python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"']
    assert "Maxwell, Pascal and Volta" in add.note
    # No path fix is tried: the libraries on disk are the wrong ones.
    assert machine.calls == ["plain"]


def test_cuda13_build_with_cuda12_libraries_and_an_old_driver(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda12_wheels()
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    r = machine.examine()

    # One finding: it already says the driver rules out CUDA 13.
    assert codes(r) == ["cuda-version-mismatch"]
    f = finding(r, "cuda-version-mismatch")
    assert len(f.steps[0].options) == 1
    assert commands(f) == ["python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"]
    assert "The driver here is 550.54.15. CUDA 13 needs 580 or newer" in all_text(f)


def test_wrong_cudnn_major(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    (machine.site / "nvidia/cudnn/lib/libcudnn.so.9").rename(
        machine.site / "nvidia/cudnn/lib/libcudnn.so.8"
    )
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine(verify=False)
    text = all_text(finding(r, "cuda-libraries-not-loadable"))
    assert "cuDNN 8 is installed, but this build needs cuDNN 9." in text


# --------------------------------------------------------------------------
# Driver and device
# --------------------------------------------------------------------------


def _working_libraries(machine, cuda: int = 12) -> None:
    if cuda == 12:
        machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
        machine.install_cuda12_wheels()
    else:
        machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
        machine.install_cuda13_wheels()
        machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    folders = sorted((machine.site / "nvidia").glob("*/lib"))
    machine.environ["LD_LIBRARY_PATH"] = ":".join(str(f) for f in folders)


def test_everything_works(machine):
    _working_libraries(machine)
    machine.session([CUDA, CPU], available=GPU_PROVIDERS)
    r = machine.examine()
    assert r.ok and r.findings == []
    assert all(lib.resolvable for lib in r.libs)
    assert render_report(r).rstrip().endswith("Result: CUDAExecutionProvider is in use.")


def test_driver_too_old_for_cuda13(machine):
    _working_libraries(machine, cuda=13)
    machine.session(
        [CPU], available=GPU_PROVIDERS, log=read_log("sd-webui-rembg-35-driver-too-old")
    )
    r = machine.examine()
    assert codes(r) == ["driver-too-old"]
    f = finding(r, "driver-too-old")
    assert "CUDA failure 35: CUDA driver version is insufficient" in all_text(f)
    assert [fix.title for fix in f.steps[0].options] == [
        "Update the NVIDIA driver to 580 or newer",
        "Or use an ONNX Runtime built for CUDA 12",
    ]
    assert commands(f) == ["python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"]


def test_error_35_without_any_driver_is_not_called_an_old_driver(machine):
    _working_libraries(machine)
    machine.driver = DriverInfo(checked=True, found=False)
    machine.session(
        [CPU], available=GPU_PROVIDERS, log=read_log("sd-webui-rembg-35-driver-too-old")
    )
    r = machine.examine()
    assert codes(r) == ["no-driver-visible"]
    text = all_text(finding(r, "no-driver-visible"))
    assert "CUDA failure 35" in text
    assert "cannot load the driver library libcuda.so.1 at all" in text
    assert commands(finding(r, "no-driver-visible")) == ["docker run --gpus all <image> ..."]


def test_old_driver_is_reported_even_when_the_log_is_silent(machine):
    _working_libraries(machine, cuda=13)
    machine.session([CPU], available=GPU_PROVIDERS)
    assert codes(machine.examine()) == ["driver-too-old"]


def test_container_started_without_the_gpu(machine):
    _working_libraries(machine)
    machine.driver = DriverInfo(checked=True, found=False)
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log("rembg-849-no-device"))
    r = machine.examine()
    assert codes(r) == ["no-cuda-device"]
    f = finding(r, "no-cuda-device")
    assert "nvidia-smi was not found here" in all_text(f)
    assert commands(f) == ["docker run --gpus all <image> ..."]


def test_hidden_gpus(machine):
    _working_libraries(machine)
    machine.environ["CUDA_VISIBLE_DEVICES"] = ""
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log("piper-162-no-device"))
    f = finding(machine.examine(), "no-cuda-device")
    assert "CUDA_VISIBLE_DEVICES is set to ''" in all_text(f)
    assert commands(f)[0] == "unset CUDA_VISIBLE_DEVICES"


def test_missing_libraries_and_no_driver_are_both_reported(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.driver = DriverInfo(checked=True, found=False)
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine()
    assert codes(r) == ["cuda-libraries-not-loadable", "no-driver-visible"]


def test_driver_library_missing(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    folders = sorted((machine.site / "nvidia").glob("*/lib"))
    machine.environ["LD_LIBRARY_PATH"] = ":".join(str(f) for f in folders)
    machine.driver = DriverInfo(checked=True, found=False)
    log = "Failed to load library libonnxruntime_providers_cuda.so with error: libcuda.so.1: "
    log += "cannot open shared object file: No such file or directory"  # same format, other name
    machine.session([CPU], available=GPU_PROVIDERS, log=log)
    r = machine.examine()
    assert codes(r) == ["driver-library-missing"]
    f = finding(r, "driver-library-missing")
    assert "libcuda.so.1 is part of the NVIDIA driver. No pip package provides it." in all_text(f)


def test_gpu_too_old_for_cuda13(machine):
    _working_libraries(machine, cuda=13)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["GTX 1080"])
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log("rembg-849-cublas-feature"))
    r = machine.examine()
    assert codes(r) == ["gpu-not-supported"]
    f = finding(r, "gpu-not-supported")
    assert "nvidia-smi reports driver 580.65.06 (GTX 1080)." in all_text(f)
    assert "CUDA 13 removed support for Maxwell, Pascal and Volta" in all_text(f)
    assert commands(f) == ["python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"]


def test_session_works_but_an_on_demand_library_is_hidden(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.environ["LD_LIBRARY_PATH"] = str(machine.site / "nvidia/cu13/lib")
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CUDA, CPU], available=GPU_PROVIDERS)
    r = machine.examine()
    assert r.ok
    assert codes(r) == ["on-demand-library-not-visible"]
    f = finding(r, "on-demand-library-not-visible")
    assert f.severity == "warning"
    assert f.title == "Not visible to the loader, and loaded only when needed: libcudnn.so.9"


def test_unrecognised_fallback_shows_what_was_printed(machine):
    _working_libraries(machine)
    machine.session([CPU], available=GPU_PROVIDERS, log="something new went wrong\n")
    r = machine.examine()
    assert codes(r) == ["unexplained-fallback"]
    text = all_text(finding(r, "unexplained-fallback"))
    assert "something new went wrong" in text
    assert "ortdoctor does not recognise this failure." in text


def test_a_model_that_cannot_be_loaded_is_not_called_a_provider_problem(machine):
    _working_libraries(machine)
    # Printed by ONNX Runtime 1.30.0 for a file that is not a model.
    error = (
        "InvalidProtobuf: [ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model from "
        "broken.onnx failed:Protobuf parsing failed."
    )
    machine.session(None, available=GPU_PROVIDERS, error=error)
    r = machine.examine(model="broken.onnx")
    assert not r.ok
    assert codes(r) == ["model-not-loaded"]
    f = finding(r, "model-not-loaded")
    assert f.title == "ONNX Runtime could not load broken.onnx"
    assert "INVALID_PROTOBUF" in all_text(f)


def test_other_providers_get_facts_only(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    r = machine.examine(provider="TensorrtExecutionProvider")
    assert codes(r) == ["provider-not-in-use"]
    assert "ortdoctor explains CUDA failures" in all_text(finding(r, "provider-not-in-use"))


# --------------------------------------------------------------------------
# The shell line the fix prints
# --------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_the_export_line_really_builds_the_path(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine(verify=False)
    export = finding(r, "cuda-libraries-not-loadable").steps[0].options[1].commands[0]

    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    done = subprocess.run(
        ["sh", "-c", export + '; printf %s "$LD_LIBRARY_PATH"'],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert done.stdout.split(":") == [
        str(p) for p in sorted((machine.site / "nvidia").glob("*/lib"))
    ]
    env["LD_LIBRARY_PATH"] = "/already/there"
    again = subprocess.run(
        ["sh", "-c", export + '; printf %s "$LD_LIBRARY_PATH"'],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert again.stdout.endswith(":/already/there")
    assert again.stdout.count(":") == 6


def test_report_for_another_python_names_that_python_in_commands(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    env = machine.env()
    env = Environment(**{**env.__dict__, "python": "/opt/app/venv/bin/python"})
    from ortdoctor.collect import collect
    from ortdoctor.diagnose import diagnose

    r = collect(env)
    diagnose(r)
    assert commands(finding(r, "cpu-only-build"))[0] == (
        "/opt/app/venv/bin/python -m pip uninstall -y onnxruntime"
    )


# --------------------------------------------------------------------------
# Which pip the printed commands call
# --------------------------------------------------------------------------


def _python_layout(tmp_path):
    """A base install and a virtual environment whose python links to it, as venv makes them."""
    base = tmp_path / "base" / "bin"
    base.mkdir(parents=True)
    real = base / "python3.12"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    (base / "python3").symlink_to("python3.12")
    (base / "python").symlink_to("python3")
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(real)
    (venv / "python3").symlink_to("python")
    return base, venv


def _env_for(python) -> Environment:
    return Environment(
        python=str(python),
        version="3.12.11",
        sys_path=[],
        prefix="",
        system="Linux",
        machine="x86_64",
    )


def test_pip_for_a_venv_that_is_not_activated_names_the_venv(tmp_path, monkeypatch):
    from ortdoctor.diagnose import _pip

    base, venv = _python_layout(tmp_path)
    monkeypatch.setenv("PATH", str(base))
    # python on PATH is the base install. Both resolve to one file, and a command
    # that said "python -m pip" would change the base install.
    assert os.path.realpath(venv / "python") == os.path.realpath(base / "python")
    assert _pip(_env_for(venv / "python")) == f"{venv / 'python'} -m pip"
    assert _pip(_env_for(venv / "python3")) == f"{venv / 'python3'} -m pip"


def test_pip_is_short_only_when_python_on_path_is_the_examined_one(tmp_path, monkeypatch):
    from ortdoctor.diagnose import _pip

    base, venv = _python_layout(tmp_path)
    monkeypatch.setenv("PATH", str(base))
    assert _pip(_env_for(base / "python3.12")) == "python -m pip"
    assert _pip(_env_for(base / "python")) == "python -m pip"
    monkeypatch.setenv("PATH", f"{venv}{os.pathsep}{base}")  # the venv is activated
    assert _pip(_env_for(venv / "python")) == "python -m pip"
    assert _pip(_env_for(base / "python3.12")) == f"{base / 'python3.12'} -m pip"


def test_pip_for_a_bare_interpreter_name_is_resolved_on_path(tmp_path, monkeypatch):
    from ortdoctor.diagnose import _pip

    base, venv = _python_layout(tmp_path)
    monkeypatch.setenv("PATH", f"{venv}{os.pathsep}{base}")
    # --python python3.12 finds the base install, which is not the python on PATH.
    assert _pip(_env_for("python3.12")) == f"{base / 'python3.12'} -m pip"


def test_two_wheels_in_a_venv_print_commands_for_that_venv(machine, tmp_path, monkeypatch):
    base, venv = _python_layout(tmp_path)
    monkeypatch.setenv("PATH", str(base))
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    env = Environment(**{**machine.env().__dict__, "python": str(venv / "python")})
    from ortdoctor.collect import collect
    from ortdoctor.diagnose import diagnose

    r = collect(env, verify=False)
    diagnose(r)
    lines = commands(finding(r, "two-wheels-cpu-on-disk"))
    assert lines[0] == f"{venv / 'python'} -m pip uninstall -y onnxruntime onnxruntime-gpu"
    assert all(line.startswith(f"{venv / 'python'} -m pip ") for line in lines)


# --------------------------------------------------------------------------
# Linux aarch64: PyPI has no wheel built for CUDA 12
# --------------------------------------------------------------------------


def test_aarch64_cpu_only_wheel_with_an_old_driver_gets_no_cuda12_pin(machine):
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    r = machine.examine()
    f = finding(r, "cpu-only-build")
    assert commands(f) == [
        "python -m pip uninstall -y onnxruntime",
        "python -m pip install onnxruntime-gpu",
    ]
    text = all_text(f)
    assert "<1.27" not in text and "1.19" not in text
    assert "PyPI has onnxruntime-gpu wheels from 1.29 on" in text
    assert "There is no wheel built for CUDA 12." in text
    assert "The driver here is 550.54.15, so update it as well." in text


def test_aarch64_with_a_cuda12_torch_gets_no_cuda12_pin(machine):
    machine.machine = "aarch64"
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.write_dist("torch", "2.5.1+cu121", {})
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert commands(f)[-1] == "python -m pip install onnxruntime-gpu"
    text = all_text(f)
    assert "<1.27" not in text
    assert "torch 2.5.1+cu121 is built for CUDA 12, so ONNX Runtime needs its own CUDA 13" in text
    assert "update it as well" not in text


def test_aarch64_cuda_mismatch_offers_no_cuda12_build(machine):
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    f = finding(machine.examine(), "cuda-version-mismatch")
    text = all_text(f)
    assert "<1.27" not in text
    assert "There is no wheel built for CUDA 12." in text
    # The driver here is 550, so the one thing left to do is update it.
    assert commands(f) == []
    assert [fix.title for fix in f.steps[0].options] == [
        "Update the NVIDIA driver to 580 or newer, then run ortdoctor again for the CUDA 13 "
        "libraries"
    ]


def test_aarch64_cuda_mismatch_with_a_new_driver_adds_the_cuda13_libraries(machine):
    machine.machine = "aarch64"
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    f = finding(machine.examine(), "cuda-version-mismatch")
    assert commands(f) == ['python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"']
    assert f.steps[0].options[0].title == "Add the CUDA 13 libraries"
    assert "<1.27" not in all_text(f)


def test_aarch64_old_driver_offers_no_older_build(machine):
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    for lib in (machine.site / "nvidia").glob("*/lib/*.so*"):
        machine.ldconfig += f"\t{lib.name} (libc6,AArch64) => {lib}\n"
    machine.system_lib("/usr/lib/aarch64-linux-gnu/libcuda.so.1", cached=True)
    machine.session(
        [CPU], available=GPU_PROVIDERS, log=read_log("sd-webui-rembg-35-driver-too-old")
    )
    r = machine.examine()
    f = finding(r, "driver-too-old")
    assert commands(f) == []
    assert "<1.27" not in all_text(f)
    assert [fix.title for fix in f.steps[0].options] == ["Update the NVIDIA driver to 580 or newer"]


def test_x86_64_still_gets_the_cuda12_pin(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert commands(f)[-1] == "python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"


# --------------------------------------------------------------------------
# The loader cache fix and who owns the folders
# --------------------------------------------------------------------------


def _hidden_cuda12(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.in_container()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))


def _loader_cache_options(machine):
    report = machine.examine(verify=False)
    return finding(report, "cuda-libraries-not-loadable").steps[0].options


def _assert_warned(options, start: str) -> None:
    # Last, even in a container, and with the warning in place of the usual note.
    conf = options[-1]
    assert conf.commands[0].endswith("> /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig")
    assert all("ld.so.conf.d" not in c for fix in options[:-1] for c in fix.commands)
    assert conf.title.endswith("Only on a machine that is yours alone")
    assert conf.note.startswith(start), conf.note
    assert "root's programs included" in conf.note


def test_loader_cache_fix_warns_when_the_folders_are_not_roots(machine):
    _hidden_cuda12(machine)
    machine.owner_uid = 54321
    options = _loader_cache_options(machine)
    # Every folder is that account's here, so the outermost one is named.
    _assert_warned(options, "Warning: / belongs to ")
    assert "user id 54321" in options[-1].note or "the account " in options[-1].note


def test_loader_cache_fix_warns_when_only_a_parent_folder_is_not_roots(machine):
    # Root installed nvidia/ into an environment that another account owns.
    # That account can rename nvidia/ and put its own libraries there.
    _hidden_cuda12(machine)
    venv = machine.root / "venv"
    machine.owners[venv] = (54321, 0o40755)
    _assert_warned(_loader_cache_options(machine), f"Warning: {venv} belongs to ")


def test_loader_cache_fix_warns_about_a_folder_others_can_write(machine):
    _hidden_cuda12(machine)
    machine.owners[machine.site] = (0, 0o40775)
    options = _loader_cache_options(machine)
    _assert_warned(options, f"Warning: {machine.site} can be written by its group (drwxrwxr-x)")
    machine.owners[machine.site] = (0, 0o40777)
    options = _loader_cache_options(machine)
    _assert_warned(options, f"Warning: {machine.site} can be written by everyone (drwxrwxrwx)")


def test_loader_cache_fix_warns_about_a_library_file_that_is_not_roots(machine):
    _hidden_cuda12(machine)
    library = machine.site / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12"
    assert library.exists()
    machine.owners[library] = (54321, 0o100644)
    _assert_warned(_loader_cache_options(machine), f"Warning: {library} belongs to ")


def test_loader_cache_fix_has_no_warning_for_root_owned_folders(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    f = finding(machine.examine(verify=False), "cuda-libraries-not-loadable")
    assert "Warning" not in all_text(f) and "yours alone" not in all_text(f)


posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX links and owners")


@posix_only
def test_a_library_that_is_a_link_is_checked_along_the_way_to_its_target(machine):
    # A root-owned link to a root-owned file in a folder that another account
    # owns: that account can put any file where the link points.
    _hidden_cuda12(machine)
    theirs = machine.root / "home" / "alice" / "libs"
    theirs.mkdir(parents=True)
    (theirs / "libevil.so.1").write_bytes(b"lib")
    machine.owners[theirs] = (54321, 0o40755)
    link = machine.site / "nvidia" / "cublas" / "lib" / "libextra.so.1"
    link.symlink_to(theirs / "libevil.so.1")
    _assert_warned(_loader_cache_options(machine), f"Warning: {theirs} belongs to ")
    # The same for a link whose target does not exist yet.
    link.unlink()
    link.symlink_to(theirs / "nothing.so")
    _assert_warned(_loader_cache_options(machine), f"Warning: {theirs} belongs to ")
    # And for a link that gets there through a second link, with a relative step.
    link.unlink()
    hop = machine.root / "opt" / "hop"
    hop.parent.mkdir()
    hop.symlink_to("../home/alice/libs")
    link.symlink_to(hop / "libevil.so.1")
    _assert_warned(_loader_cache_options(machine), f"Warning: {theirs} belongs to ")


@posix_only
def test_a_link_through_a_folder_others_can_write_is_flagged(machine):
    # The target is root's all the way down, but the link goes through a
    # folder where anyone can replace the second link.
    _hidden_cuda12(machine)
    safe = machine.root / "usr" / "lib" / "libsafe.so.1"
    safe.parent.mkdir(parents=True)
    safe.write_bytes(b"lib")
    shared = machine.root / "shared"
    shared.mkdir()
    (shared / "hop").symlink_to(safe)
    (machine.site / "nvidia" / "cublas" / "lib" / "libextra.so.1").symlink_to(shared / "hop")
    f = finding(machine.examine(verify=False), "cuda-libraries-not-loadable")
    assert "Warning" not in all_text(f)
    machine.owners[shared] = (0, 0o41777)
    options = _loader_cache_options(machine)
    _assert_warned(options, f"Warning: {shared} can be written by everyone (drwxrwxrwt)")


@posix_only
def test_folders_read_follows_links_the_way_the_kernel_does(tmp_path):
    from ortdoctor.diagnose import _folders_read

    base = Path(os.path.realpath(tmp_path))
    (base / "a" / "b").mkdir(parents=True)
    (base / "c").mkdir()
    (base / "c" / "file").write_bytes(b"x")
    (base / "a" / "b" / "up").symlink_to("../../c")
    (base / "a" / "loop").symlink_to("loop")
    (base / "a" / "gone").symlink_to(base / "c" / "missing" / "deeper")

    def below(path) -> list[str]:
        return [str(p.relative_to(base)) for p in _folders_read(str(path)) if base in p.parents]

    assert below(base / "a" / "b" / "up" / "file") == ["a", "a/b", "c", "c/file"]
    assert below(f"{base}/a/b/.././b/up") == ["a", "a/b", "a/b", "c"]
    # ".." after a link is the parent of the link's target, so this is a, not a/b.
    assert below(f"{base}/a/b/up/../a") == ["a", "a/b", "c", "a"]
    assert below(base / "a" / "loop") == ["a"]
    assert below(base / "a" / "gone") == ["a", "c"]
    assert below(base / "a" / "nothing" / "here") == ["a"]
    assert _folders_read("/")[0] == Path("/")


def test_ownership_check_reads_the_real_folders(tmp_path):
    from ortdoctor.diagnose import _loader_cache_risk, _not_only_roots, _path_stat

    uid, mode = _path_stat(tmp_path)
    assert uid == os.getuid() and mode & 0o40000
    assert _path_stat(tmp_path / "missing") is None
    assert _not_only_roots(tmp_path / "missing") is None
    assert _not_only_roots(Path("/")) is None
    # A temporary folder is never root's alone all the way down: it belongs to
    # the account that runs the tests, or it is under a folder everyone can write.
    risk = _loader_cache_risk([tmp_path])
    assert risk is not None and risk.startswith("/"), risk
    assert " belongs to " in risk or " can be written by " in risk


def test_explained_log_says_when_the_loader_cache_fix_is_safe():
    from ortdoctor.diagnose import diagnose_log

    r = diagnose_log(read_log(MISSING_12))
    notes = [fix.note for f in r.findings for step in f.steps for fix in step.options]
    assert any(n and n.endswith("Do this only where root owns those folders.") for n in notes)


# --------------------------------------------------------------------------
# Wording
# --------------------------------------------------------------------------


def test_cpu_wheel_over_gpu_wheel_does_not_claim_that_nothing_is_printed(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS, log=read_log("layerdivider-50-not-available"))
    text = all_text(finding(machine.examine(), "two-wheels-cpu-on-disk"))
    assert "Nothing is printed" not in text
    assert "No error is raised: at most ONNX Runtime warns" in text


# --------------------------------------------------------------------------
# Which onnxruntime-gpu wheels exist for this Python, system and CPU
# --------------------------------------------------------------------------


def _cpu_only(machine, **driver):
    machine.install_ort("onnxruntime", "1.23.2", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    if driver:
        machine.driver = DriverInfo(checked=True, found=True, **driver)
    return finding(machine.examine(), "cpu-only-build")


def _assert_no_replacement(f, reason: str) -> None:
    # No uninstall line: nothing could be installed in the CPU wheel's place.
    assert commands(f) == [] and f.steps == []
    text = all_text(f)
    assert reason in text
    assert "So there is no GPU wheel to put in its place here." in text
    assert "Uninstalling it would leave this environment without ONNX Runtime." in text
    assert "uninstall -y" not in text


def test_python_310_on_aarch64_has_no_gpu_wheel_so_nothing_is_uninstalled(machine):
    machine.machine = "aarch64"
    machine.python_version = "3.10.22"
    f = _cpu_only(machine)
    _assert_no_replacement(
        f,
        "PyPI has no onnxruntime-gpu wheel for Python 3.10 on Linux aarch64. On Linux aarch64 "
        "its wheels are for Python 3.11 to 3.14 (releases 1.29 to 1.32). A newer Python is "
        "needed.",
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"python_version": "3.15.0"},
            "PyPI has no onnxruntime-gpu wheel for Python 3.15 on Linux x86-64.",
        ),
        ({"libc": "musl"}, "This system uses musl, as Alpine Linux does"),
        (
            {"machine": "aarch64", "libc": "glibc 2.31"},
            "need glibc 2.34 or newer, and this system has glibc 2.31.",
        ),
        ({"machine": "ppc64le"}, "are for x86-64 and aarch64 only, not for ppc64le."),
        ({"implementation": "pypy"}, "built for CPython only, and this interpreter is pypy."),
        (
            {"free_threaded": True},
            "PyPI has no onnxruntime-gpu wheel for free-threaded Python 3.12 on Linux x86-64.",
        ),
    ],
)
def test_no_gpu_wheel_for_this_platform_prints_no_commands(machine, change, reason):
    for name, value in change.items():
        setattr(machine, name, value)
    _assert_no_replacement(_cpu_only(machine), reason)


def test_python_310_on_x86_64_is_told_that_its_newest_wheel_is_cuda12(machine):
    machine.python_version = "3.10.22"
    f = _cpu_only(machine, version="580.65.06", gpus=["L4"])
    assert commands(f) == [
        "python -m pip uninstall -y onnxruntime",
        "python -m pip install onnxruntime-gpu",
    ]
    text = all_text(f)
    assert (
        "For Python 3.10 on Linux x86-64, PyPI has onnxruntime-gpu wheels up to 1.23. The "
        "newest are built for CUDA 12, which needs driver 525 or newer. There is no wheel "
        "built for CUDA 13."
    ) in text
    assert "Releases from 1.27 on" not in text


def test_python_310_on_x86_64_with_an_older_driver_keeps_the_cuda12_pin(machine):
    machine.python_version = "3.10.22"
    f = _cpu_only(machine)  # the driver here is 550
    assert commands(f)[-1] == "python -m pip install 'onnxruntime-gpu>=1.19,<1.27'"


def test_old_glibc_on_x86_64_is_told_which_wheels_are_left(machine):
    machine.python_version = "3.11.9"
    machine.libc = "glibc 2.26"
    f = _cpu_only(machine)
    assert commands(f)[-1] == "python -m pip install onnxruntime-gpu"
    text = all_text(f)
    assert "PyPI has onnxruntime-gpu wheels up to 1.16. All of them are built for CUDA 11" in text
    assert "There is no wheel built for CUDA 12." in text
    assert "<1.27" not in text


def test_python_313_with_a_cuda11_torch_gets_no_cuda11_pin(machine):
    machine.python_version = "3.13.7"
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.write_dist("torch", "2.6.0+cu118", {})
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.session([CPU], available=CPU_PROVIDERS)
    f = finding(machine.examine(), "cpu-only-build")
    assert commands(f)[-1] == "python -m pip install onnxruntime-gpu"
    text = all_text(f)
    assert "<1.19" not in text
    assert "There is no wheel built for CUDA 11." in text
    assert "torch 2.6.0+cu118 is built for CUDA 11, so ONNX Runtime needs its own CUDA 13" in text


def test_nothing_installed_and_no_gpu_wheel_prints_no_install_line(machine):
    machine.machine = "aarch64"
    machine.python_version = "3.10.22"
    machine.session(None, import_error="ModuleNotFoundError: No module named 'onnxruntime'")
    f = finding(machine.examine(), "no-onnxruntime")
    assert commands(f) == [] and f.steps == []
    assert "PyPI has no onnxruntime-gpu wheel for Python 3.10 on Linux aarch64." in all_text(f)


def test_cuda_mismatch_on_python_310_offers_no_cuda13_build(machine):
    # The newest wheel for Python 3.10 is 1.23, a CUDA 12 build. With CUDA 13
    # libraries on the machine there is no ONNX Runtime to switch to.
    machine.python_version = "3.10.22"
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    machine.install_ort("onnxruntime-gpu", "1.23.2", cuda="12.8")
    machine.install_cuda13_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    f = finding(machine.examine(), "cuda-version-mismatch")
    text = all_text(f)
    assert ">=1.27" not in text
    assert "There is no wheel built for CUDA 13." in text
    assert all("onnxruntime-gpu>=" not in line for line in commands(f))


def test_pasted_log_text_still_gets_the_general_advice():
    from ortdoctor.diagnose import diagnose_log

    report = diagnose_log(read_log(NOT_AVAILABLE))
    f = finding(report, "cpu-only-build")
    assert commands(f)[-1] == "python -m pip install onnxruntime-gpu"
    assert "For CUDA 12 install" in all_text(f)


# --------------------------------------------------------------------------
# An nvidia-smi that is installed but does not work
# --------------------------------------------------------------------------


def _hung_smi() -> DriverInfo:
    return DriverInfo(
        checked=True,
        found=True,
        path="/usr/bin/nvidia-smi",
        problem="timeout",
        error="no answer within 60 seconds",
    )


def test_a_hung_nvidia_smi_is_not_reported_as_missing(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.driver = _hung_smi()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    r = machine.examine(verify=False)
    out = render_report(r)
    assert "Driver      nvidia-smi does not answer (no answer within 60 seconds)" in out
    assert "not found" not in out
    f = finding(r, "driver-not-working")
    assert f.title == "nvidia-smi does not answer"
    text = all_text(f)
    assert "/usr/bin/nvidia-smi gave no answer within 60 seconds, and ortdoctor stopped it." in text
    assert "usually means that the GPU or the NVIDIA driver is stuck" in text
    assert commands(f) == ["dmesg | grep -iE 'nvrm|xid'"]
    assert "no-driver-visible" not in codes(r)


def test_a_hung_nvidia_smi_beside_a_missing_driver_library(machine):
    # A container without the driver library, where nvidia-smi also hangs.
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    for lib in (machine.site / "nvidia").glob("*/lib/*.so*"):
        machine.ldconfig += f"\t{lib.name} (libc6,x86-64) => {lib}\n"
    machine.driver = _hung_smi()
    machine.session(
        [CPU],
        available=GPU_PROVIDERS,
        log="Failed to load library libonnxruntime_providers_cuda.so with error: "
        "libcuda.so.1: cannot open shared object file: No such file or directory",
    )
    r = machine.examine(verify=False)
    text = all_text(finding(r, "driver-library-missing"))
    assert "nvidia-smi was not found" not in text
    assert "nvidia-smi is installed here (/usr/bin/nvidia-smi) but gave no answer" in text
    assert "not that the driver is missing" in text


def _unstartable_smi() -> DriverInfo:
    return DriverInfo(
        checked=True,
        found=True,
        path="/usr/bin/nvidia-smi",
        problem="cannot-run",
        error="No such file or directory",
    )


def test_an_nvidia_smi_that_cannot_start_is_not_reported_as_missing(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda13_wheels()
    machine.system_lib("/usr/lib/x86_64-linux-gnu/libcuda.so.1", cached=True)
    machine.driver = _unstartable_smi()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_13))
    r = machine.examine(verify=False)
    out = render_report(r)
    assert "Driver      nvidia-smi could not be started (No such file or directory)" in out
    assert "not found" not in out
    f = finding(r, "driver-not-working")
    assert f.title == "nvidia-smi could not be started"
    assert "This says nothing yet about the driver itself." in all_text(f)


def test_cpu_only_wheel_beside_an_nvidia_smi_that_does_not_work(machine):
    machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    for driver, said in [
        (_unstartable_smi(), "but could not be started: No such file or directory."),
        (_hung_smi(), "but gave no answer within 60 seconds."),
    ]:
        machine.driver = driver
        text = all_text(finding(machine.examine(), "cpu-only-build"))
        assert "nvidia-smi was not found" not in text
        assert f"nvidia-smi is installed here (/usr/bin/nvidia-smi) {said}" in text


# --------------------------------------------------------------------------
# One source for every GPU install line: the wheel table
# --------------------------------------------------------------------------

_NO_ATTRIBUTE = "AttributeError: module 'onnxruntime' has no attribute 'InferenceSession'"


def _leftover_folder(machine):
    """What uninstalling the only wheel can leave: the folder, with a stray file in it."""
    stray = machine.site / "onnxruntime" / "capi" / "stray.txt"
    stray.parent.mkdir(parents=True)
    stray.write_text("x")
    machine.session(None, error=_NO_ATTRIBUTE)
    return machine.examine()


def _every_command(report) -> list[str]:
    return [c for f in report.findings for c in commands(f)]


def _onnxruntime_pip_lines(report) -> list[str]:
    """The pip lines that install or uninstall an ONNX Runtime wheel."""
    lines = [line for line in _every_command(report) if " -m pip " in line]
    return [line for line in lines if "onnxruntime" in line or "<the one you want>" in line]


def test_leftover_folder_on_python_310_aarch64_prints_no_gpu_install_line(machine):
    # It printed "pip install --force-reinstall --no-deps onnxruntime-gpu",
    # and pip has no such wheel for this Python and CPU.
    machine.machine = "aarch64"
    machine.python_version = "3.10.22"
    f = finding(_leftover_folder(machine), "broken-install")
    assert commands(f) == []
    text = all_text(f)
    assert "PyPI has no onnxruntime-gpu wheel for Python 3.10 on Linux aarch64." in text
    assert "So ortdoctor prints no command for the GPU package." in text
    assert "The other package is onnxruntime, which has no CUDA provider." in text


def test_leftover_folder_where_a_gpu_wheel_exists_gets_the_line_the_table_picks(machine):
    f = finding(_leftover_folder(machine), "broken-install")
    # The fake machine's driver is 550, so the table picks the CUDA 12 releases.
    assert commands(f) == [
        "python -m pip install --force-reinstall --no-deps 'onnxruntime-gpu>=1.19,<1.27'"
    ]
    assert "so this picks the releases built for CUDA 12" in all_text(f)
    machine.driver = DriverInfo(checked=True, found=True, version="580.65.06", gpus=["L4"])
    f = finding(machine.examine(), "broken-install")
    assert commands(f) == ["python -m pip install --force-reinstall --no-deps onnxruntime-gpu"]


def test_a_gpu_wheel_that_pypi_does_not_have_is_not_reinstalled_from_pypi(machine):
    # onnxruntime-gpu 1.19 on aarch64 comes from another index, as on a Jetson.
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime-gpu", "1.19.0", cuda="12.2")
    machine.install_ort("onnxruntime", "1.19.0", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)
    r = machine.examine()
    f = finding(r, "two-wheels-cpu-on-disk")
    assert _every_command(r) == []
    text = all_text(f)
    assert (
        "PyPI has no onnxruntime-gpu 1.19.0 wheel for Python 3.12 on Linux aarch64, so this "
        "copy did not come from PyPI and pip cannot fetch it from there again."
    ) in text
    assert "from where it came from" in text

    machine.uninstall("onnxruntime", "1.19.0")
    machine.session(None, error=_NO_ATTRIBUTE)
    r = machine.examine()
    f = finding(r, "broken-install")
    assert _every_command(r) == []
    assert "did not come from PyPI" in all_text(f)
    assert "Install it again from where it came from." in all_text(f)


def test_extras_of_a_gpu_wheel_that_pypi_does_not_have_are_not_used(machine):
    machine.machine = "aarch64"
    machine.install_ort("onnxruntime-gpu", "1.23.0", cuda="12.8")
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))
    r = machine.examine(verify=False)
    assert _onnxruntime_pip_lines(r) == []
    assert any("nvidia-cublas-cu12" in line for line in _every_command(r))
    # Where PyPI has that wheel, its own extras are the shortest way.
    machine.machine = "x86_64"
    lines = _every_command(machine.examine(verify=False))
    assert 'python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.23.0"' in lines


def _nothing_installed(machine):
    machine.session(None, import_error="ModuleNotFoundError: No module named 'onnxruntime'")


def _cpu_wheel(machine):
    machine.install_ort("onnxruntime", "1.23.2", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)


def _leftover(machine):
    (machine.site / "onnxruntime" / "capi").mkdir(parents=True)
    machine.session(None, error=_NO_ATTRIBUTE)


def _two_wheels(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    machine.session([CPU], available=CPU_PROVIDERS)


def _two_gpu_wheels(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.install_ort("ort-nightly-gpu", "1.25.0", cuda="12.8")
    machine.session([CPU], available=GPU_PROVIDERS)


def _gpu_wheel_left_broken(machine):
    _two_wheels(machine)
    machine.uninstall("onnxruntime", "1.24.4")
    machine.session(None, error=_NO_ATTRIBUTE)


def _gpu_wheel_without_libraries(machine):
    machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log(MISSING_12))


def _gpu_wheel_for_another_cuda(machine):
    machine.install_ort("onnxruntime-gpu", "1.30.0", cuda="13.0")
    machine.install_cuda12_wheels()
    machine.session([CPU], available=GPU_PROVIDERS, log=read_log("rembg-849-libcublaslt13"))


_STATES = [
    _nothing_installed,
    _cpu_wheel,
    _leftover,
    _two_wheels,
    _two_gpu_wheels,
    _gpu_wheel_left_broken,
    _gpu_wheel_without_libraries,
    _gpu_wheel_for_another_cuda,
]


@pytest.mark.parametrize(
    "platform",
    [
        {"machine": "aarch64", "python_version": "3.10.22"},
        {"python_version": "3.15.0"},
        {"libc": "musl"},
        {"machine": "ppc64le"},
        {"implementation": "pypy"},
        {"system": "Darwin", "machine": "arm64"},
    ],
    ids=["py310-aarch64", "py315", "musl", "ppc64le", "pypy", "macos"],
)
@pytest.mark.parametrize("state", _STATES)
def test_no_onnxruntime_command_where_pypi_has_no_gpu_wheel(machine, platform, state):
    # The rule, whatever state the installation is in: where the wheel table
    # has nothing for this Python, system and CPU, no command installs
    # onnxruntime-gpu, and none uninstalls what could not be put back.
    for name, value in platform.items():
        setattr(machine, name, value)
    if machine.system == "Darwin":
        machine.driver = DriverInfo(checked=False)
    state(machine)
    report = machine.examine(verify=False)
    assert report.findings
    assert _onnxruntime_pip_lines(report) == []


@pytest.mark.parametrize("state", _STATES)
def test_the_same_states_get_a_command_where_a_gpu_wheel_exists(machine, state):
    state(machine)
    assert _onnxruntime_pip_lines(machine.examine(verify=False))


def _windows_report(machine, arch: str):
    from ortdoctor import diagnose as module
    from ortdoctor.dists import OrtDist
    from ortdoctor.logparse import parse_log
    from ortdoctor.report import Report

    machine.system, machine.machine = "Windows", arch
    report = Report(env=machine.env(), version="1.30.0")
    report.dists = [
        OrtDist(
            "onnxruntime-gpu",
            "1.30.0",
            machine.site,
            has_cuda_provider=True,
            extras={"cuda": ["nvidia-cuda-runtime~=13.0"], "cudnn": ["nvidia-cudnn-cu13~=9.0"]},
        )
    ]
    report.parsed = parse_log(read_log("deface-26-loadlibrary-126"))
    return module._windows_findings(report)[0]


def test_windows_preload_line_goes_through_the_wheel_table(machine):
    f = _windows_report(machine, "AMD64")
    assert commands(f)[0] == 'python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"'
    assert f.steps[0].options[1].title.startswith("Or install CUDA and cuDNN yourself")
    f = _windows_report(machine, "ARM64")
    assert commands(f) == []
    assert "PyPI has no onnxruntime-gpu 1.30.0 wheel for Python 3.12 on Windows" in all_text(f)
    assert [fix.title for fix in f.steps[0].options] == [
        "Install CUDA and cuDNN yourself and add their bin folders to PATH"
    ]


def test_which_installed_gpu_wheels_pypi_has():
    from ortdoctor import facts

    x86 = facts.Platform("Linux", "x86_64", (3, 12), libc="glibc 2.39")
    arm = facts.Platform("Linux", "aarch64", (3, 12), libc="glibc 2.39")
    assert facts.gpu_wheel_on_pypi(x86, "1.30.0") is True
    assert facts.gpu_wheel_on_pypi(arm, "1.30.0") is True
    assert facts.gpu_wheel_on_pypi(arm, "1.28.0") is False
    assert facts.gpu_wheel_on_pypi(x86, "1.16.3") is False  # no Python 3.12 wheels then
    # Outside the releases the table lists, it cannot say.
    assert facts.gpu_wheel_on_pypi(arm, "1.40.0") is True  # the newest row is open-ended
    assert facts.gpu_wheel_on_pypi(facts.Platform("Linux", "x86_64", (3, 15)), "1.40.0") is None
    assert facts.gpu_wheel_on_pypi(x86, "1.10.0") is None
    assert facts.gpu_wheel_on_pypi(x86, None) is None
    assert facts.gpu_wheel_on_pypi(x86, "nightly") is None
    mac = facts.Platform("Darwin", "arm64", (3, 12))
    assert mac.label == "Python 3.12 on macOS arm64"
    assert facts.no_gpu_wheel_reason(mac).endswith("for Linux and Windows only, not for macOS.")
