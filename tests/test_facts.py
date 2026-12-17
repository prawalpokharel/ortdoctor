"""The version tables. Each expectation is a fact with a source in facts.py."""

from __future__ import annotations

import pytest

from ortdoctor import facts


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.17.1", (11, 8)),
        ("1.18.0", (11, 8)),
        ("1.19.0", (12, 9)),
        ("1.24.4", (12, 9)),
        ("1.26.0", (12, 9)),
        ("1.27.0", (13, 9)),
        ("1.32.0", (13, 9)),
        ("1.6.0", None),
        (None, None),
        ("nightly", None),
    ],
)
def test_default_pypi_build(version, expected):
    assert facts.pypi_default_build(version) == expected


def test_preload_exists_from_1_21():
    assert not facts.has_preload("1.20.2")
    assert facts.has_preload("1.21.0")
    assert facts.has_preload("1.30.0")
    assert not facts.has_preload(None)


def test_version_tuple():
    assert facts.version_tuple("1.24.4") == (1, 24, 4)
    assert facts.version_tuple("1.25.0.dev20260301") == (1, 25, 0)
    assert facts.version_tuple("1.30.0rc1") == (1, 30, 0)
    assert facts.version_tuple("") == ()


def test_pins():
    assert facts.pin_for_cuda(12) == "onnxruntime-gpu>=1.19,<1.27"
    assert facts.pin_for_cuda(11) == "onnxruntime-gpu>=1.7,<1.19"
    assert facts.pin_for_cuda(13) == "onnxruntime-gpu>=1.27"
    assert facts.pin_for_cuda(10) is None


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("libcublasLt.so.12", "cuda"),
        ("libcudart.so.13", "cuda"),
        ("libnvrtc.so.12", "cuda"),
        ("libcudnn.so.9", "cudnn"),
        ("libcudnn_ops_infer.so.8", "cudnn"),
        ("libcuda.so.1", "driver"),
        ("libnvidia-ml.so.1", "driver"),
        ("libnvinfer.so.10", "tensorrt"),
        ("libstdc++.so.6", "system"),
        ("libz.so.1", "system"),
        ("not a library", "system"),
    ],
)
def test_library_kind(name, kind):
    assert facts.library_kind(name) == kind


def test_cuda_major_from_library_name():
    assert facts.cuda_major_of("libcublasLt.so.12") == 12
    assert facts.cuda_major_of("libcublas.so.13") == 13
    assert facts.cuda_major_of("libcufft.so.11") == 12
    assert facts.cuda_major_of("libcufft.so.12") == 13
    assert facts.cuda_major_of("libcufft.so.10") == 11
    assert facts.cuda_major_of("libcurand.so.10") is None
    assert facts.cuda_major_of("libcudnn.so.9") is None
    assert facts.cuda_major_of("libcuda.so.1") is None
    assert facts.cudnn_major_of("libcudnn.so.9") == 9
    assert facts.cudnn_major_of("libcublas.so.12") is None


def test_pip_package_for_cuda12():
    lib = facts.pip_library("libcublasLt.so.12", 12)
    assert (lib.package, lib.requirement, lib.subdir) == (
        "nvidia-cublas-cu12",
        "nvidia-cublas-cu12",
        "nvidia/cublas/lib",
    )
    assert facts.pip_library("libcudart.so.12", 12).package == "nvidia-cuda-runtime-cu12"
    assert facts.pip_library("libcudart.so.12", 12).subdir == "nvidia/cuda_runtime/lib"
    assert facts.pip_library("libnvrtc.so.12", 12).package == "nvidia-cuda-nvrtc-cu12"
    assert facts.pip_library("libcudnn.so.9", 12).requirement == "nvidia-cudnn-cu12==9.*"


def test_pip_package_for_cuda13_has_no_suffix_and_one_folder():
    lib = facts.pip_library("libcublasLt.so.13", 13)
    assert (lib.package, lib.requirement, lib.subdir) == (
        "nvidia-cublas",
        "nvidia-cublas~=13.0",
        "nvidia/cu13/lib",
    )
    assert facts.pip_library("libcufft.so.12", 13).requirement == "nvidia-cufft~=12.0"
    assert facts.pip_library("libcurand.so.10", 13).requirement == "nvidia-curand~=10.0"
    cudnn = facts.pip_library("libcudnn.so.9", 13)
    assert (cudnn.package, cudnn.subdir) == ("nvidia-cudnn-cu13", "nvidia/cudnn/lib")


def test_pip_package_unknown_cases():
    assert facts.pip_library("libcuda.so.1", 12) is None
    assert facts.pip_library("libcudnn.so.9", None) is None
    assert facts.pip_library("libstdc++.so.6", 12) is None
    # The CUDA major comes from the name when the build is unknown.
    assert facts.pip_library("libcublas.so.12", None).package == "nvidia-cublas-cu12"


def test_expected_libraries():
    assert facts.expected_libraries(12, 9) == [
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libnvrtc.so.12",
        "libcurand.so.10",
        "libcufft.so.11",
        "libcudart.so.12",
        "libcudnn.so.9",
    ]
    assert "libcufft.so.12" in facts.expected_libraries(13, 9)
    assert facts.expected_libraries(11, 8) == []
    assert facts.expected_libraries(None, None) == []


def test_placeholder_requirements():
    assert facts.is_placeholder_requirement("nvidia-cuda-nvrtc-cu13~=13.0")
    assert facts.is_placeholder_requirement("nvidia-cufft-cu13~=12.0")
    assert not facts.is_placeholder_requirement("nvidia-cudnn-cu13~=9.0")
    assert not facts.is_placeholder_requirement("nvidia-cuda-nvrtc~=13.0")
    assert not facts.is_placeholder_requirement("nvidia-cuda-nvrtc-cu12~=12.0")


def test_provider_names():
    assert facts.provider_name("cuda") == "CUDAExecutionProvider"
    assert facts.provider_name("CUDA") == "CUDAExecutionProvider"
    assert facts.provider_name("tensorrt") == "TensorrtExecutionProvider"
    assert facts.provider_name("CoreMLExecutionProvider") == "CoreMLExecutionProvider"
    with pytest.raises(ValueError, match="unknown provider"):
        facts.provider_name("gpu")


# The wheels of every onnxruntime-gpu release, 1.11.0 to 1.32.0, as PyPI listed
# them on 2026-12-09.
def _platform(python, arch="x86_64", system="Linux", **more):
    return facts.Platform(system=system, arch=arch, python=python, **more)


def _spans(platform):
    return [(row.first, row.last) for row in facts.gpu_wheels_for(platform)]


def test_gpu_wheels_by_python_on_linux_x86_64():
    assert _spans(_platform((3, 14))) == [((1, 29), None), ((1, 24), (1, 28))]
    assert _spans(_platform((3, 13)))[-1] == ((1, 20), (1, 23))
    assert _spans(_platform((3, 12)))[-1] == ((1, 17), (1, 17))
    assert _spans(_platform((3, 11)))[-1] == ((1, 15), (1, 16))
    # Python 3.10 ends at 1.23, and 3.8 and 3.9 at 1.19.
    assert _spans(_platform((3, 10)))[0] == ((1, 20), (1, 23))
    assert _spans(_platform((3, 9)))[0] == ((1, 18), (1, 19))
    assert _spans(_platform((3, 15))) == []
    assert _spans(_platform((3, 6))) == []
    assert _spans(_platform((2, 7))) == []


def test_gpu_wheels_on_linux_aarch64_start_at_1_29_and_python_3_11():
    for minor in (11, 12, 13, 14):
        assert _spans(_platform((3, minor), "aarch64")) == [((1, 29), None)]
    assert _spans(_platform((3, 10), "aarch64")) == []
    assert _spans(_platform((3, 12), "aarch64", libc="glibc 2.34")) == [((1, 29), None)]
    assert _spans(_platform((3, 12), "aarch64", libc="glibc 2.31")) == []


def test_gpu_wheels_need_glibc_and_cpython():
    assert _spans(_platform((3, 12), libc="musl")) == []
    assert _spans(_platform((3, 12), implementation="pypy")) == []
    assert _spans(_platform((3, 12), "ppc64le")) == []
    assert _spans(_platform((3, 12), "arm64", "Darwin")) == []
    # glibc 2.27 has everything up to 1.28. The wheels from 1.29 on need 2.28.
    assert _spans(_platform((3, 12), libc="glibc 2.27"))[0] == ((1, 24), (1, 28))
    assert _spans(_platform((3, 12), libc="glibc 2.26")) == []
    assert _spans(_platform((3, 11), libc="glibc 2.26")) == [((1, 15), (1, 16))]


def test_gpu_wheels_for_free_threaded_python_and_windows():
    assert _spans(_platform((3, 13), free_threaded=True))[-1] == ((1, 20), (1, 23))
    assert _spans(_platform((3, 14), free_threaded=True))[-1] == ((1, 24), (1, 28))
    assert _spans(_platform((3, 12), free_threaded=True)) == []
    assert _spans(_platform((3, 13), system="Windows", free_threaded=True)) == []
    assert _spans(_platform((3, 13), system="Windows"))[0] == ((1, 29), None)
    assert _spans(_platform((3, 13), "aarch64", "Windows")) == []


def test_which_cuda_the_installable_wheels_cover():
    py310 = facts.gpu_wheels_for(_platform((3, 10)))
    assert facts.newest_wheel_cuda(py310) == 12
    assert facts.wheels_cover_cuda(py310, 12) and facts.wheels_cover_cuda(py310, 11)
    assert not facts.wheels_cover_cuda(py310, 13)
    arm = facts.gpu_wheels_for(_platform((3, 12), "aarch64"))
    assert facts.newest_wheel_cuda(arm) == 13
    assert not facts.wheels_cover_cuda(arm, 12)
    py313 = facts.gpu_wheels_for(_platform((3, 13)))
    assert facts.wheels_cover_cuda(py313, 12) and not facts.wheels_cover_cuda(py313, 11)


def test_every_platform_without_a_wheel_gets_a_reason():
    for platform in [
        _platform((3, 10), "aarch64"),
        _platform((3, 15)),
        _platform((3, 12), libc="musl"),
        _platform((3, 12), "aarch64", libc="glibc 2.31"),
        _platform((3, 12), "riscv64"),
        _platform((3, 12), "aarch64", "Windows"),
        _platform((3, 13), system="Windows", free_threaded=True),
        _platform((3, 12), implementation="pypy"),
        _platform((3, 12), "arm64", "Darwin"),
    ]:
        assert facts.gpu_wheels_for(platform) == []
        reason = facts.no_gpu_wheel_reason(platform)
        assert reason.endswith(".") and "onnxruntime-gpu" in reason, reason
    newer = facts.no_gpu_wheel_reason(_platform((3, 15)))
    assert newer.endswith("Release 1.32 is the newest checked. A later one may add this Python.")
