"""The parser against error text that real users posted. See fixtures/logs/README.md."""

from __future__ import annotations

import time
import tracemalloc

import pytest

import hard_logs
from conftest import read_log
from ortdoctor import logparse
from ortdoctor.diagnose import diagnose_log
from ortdoctor.logparse import GpuFailure, key_lines, parse_log, plain, tail
from ortdoctor.render import render_report
from ortdoctor.report import CUDA


def test_missing_library_cuda12():
    log = parse_log(read_log("ragflow-15687-libcublaslt12"))
    assert [m.name for m in log.missing] == ["libcublasLt.so.12"]
    assert log.missing[0].while_loading == "libonnxruntime_providers_cuda.so"
    assert (log.required_cuda, log.required_cudnn) == (12, 9)
    assert log.failed_providers == [CUDA]
    assert log.key_lines[0] == (
        "Failed to load library libonnxruntime_providers_cuda.so with error: "
        "libcublasLt.so.12: cannot open shared object file: No such file or directory"
    )
    assert log.key_lines[1] == (
        "Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 12.*."
    )


def test_missing_library_cuda13_with_full_provider_path():
    log = parse_log(read_log("rembg-849-libcublaslt13"))
    assert [m.name for m in log.missing] == ["libcublasLt.so.13"]
    assert log.missing[0].while_loading.endswith(
        "dist-packages/onnxruntime/capi/libonnxruntime_providers_cuda.so"
    )


def test_missing_nvrtc():
    log = parse_log(read_log("latentsync-225-libnvrtc12"))
    assert [m.name for m in log.missing] == ["libnvrtc.so.12"]


def test_missing_library_when_the_line_was_wrapped():
    log = parse_log(read_log("onnxruntime-ros-17-libcudnn9"))
    assert [m.name for m in log.missing] == ["libcudnn.so.9"]


def test_requirement_line_alone():
    log = parse_log(read_log("viseron-1451-require-cuda13"))
    assert (log.required_cuda, log.required_cudnn) == (13, 9)
    assert log.failed_providers == [CUDA]
    assert not log.missing
    assert not log.recognised


def test_provider_not_in_build():
    for name in ("latentsync-225-not-available", "layerdivider-50-not-available"):
        log = parse_log(read_log(name))
        assert log.not_available == {CUDA: ["AzureExecutionProvider", "CPUExecutionProvider"]}
        assert log.recognised


def test_no_cuda_device():
    for name, expr_line in (("rembg-849-no-device", 345), ("piper-162-no-device", 238)):
        log = parse_log(read_log(name))
        assert log.gpu_failures == [
            GpuFailure(
                "CUDA", 100, "no CUDA-capable device is detected", "cudaSetDevice(info_.device_id)"
            )
        ], (name, expr_line)
        assert log.key_lines == ["CUDA failure 100: no CUDA-capable device is detected"]


def test_driver_too_old():
    log = parse_log(read_log("sd-webui-rembg-35-driver-too-old"))
    assert len(log.gpu_failures) == 1
    failure = log.gpu_failures[0]
    assert (failure.api, failure.code) == ("CUDA", 35)
    assert failure.message == "CUDA driver version is insufficient for CUDA runtime version"


def test_cublas_feature_missing():
    log = parse_log(read_log("rembg-849-cublas-feature"))
    failure = log.gpu_failures[0]
    assert (failure.api, failure.code) == ("CUBLAS", 8)
    assert "architectural feature absent" in failure.message
    assert failure.expr == "cublasCreate(&cublas_handle_)"


def test_windows_loadlibrary_126():
    log = parse_log(read_log("deface-26-loadlibrary-126"))
    assert log.loadlibrary == [
        (
            126,
            r"d:\program files\python\python39\lib\site-packages\onnxruntime\capi"
            r"\onnxruntime_providers_cuda.dll",
        )
    ]


def test_windows_cuda_path_and_fallback():
    log = parse_log(read_log("liveportrait-337-loadlibrary-126"))
    assert log.loadlibrary[0][0] == 126
    assert log.loadlibrary[0][1].endswith("onnxruntime_providers_cuda.dll")
    assert log.cuda_path_set_but_failed
    assert log.fell_back_to == [CUDA, "CPUExecutionProvider"]


def test_ctranslate2_wording():
    log = parse_log(read_log("faster-whisper-516-ctranslate2"))
    assert [m.name for m in log.missing] == ["libcudnn_ops_infer.so.8", "libcublas.so.12"]


def test_broken_install_message():
    # What Python prints after one of two ONNX Runtime wheels is uninstalled.
    log = parse_log("AttributeError: module 'onnxruntime' has no attribute 'InferenceSession'")
    assert log.missing_attribute == "InferenceSession"
    assert log.recognised


def test_loader_messages_about_symbols_and_versions():
    # Written to the glibc loader's message formats, not recorded from a report.
    text = (
        "ImportError: /x/libonnxruntime_providers_cuda.so: undefined symbol: cudnnCreate\n"
        "ImportError: /lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.30' not found "
        "(required by /x/onnxruntime_pybind11_state.so)\n"
    )
    log = parse_log(text)
    assert log.undefined_symbols == [("/x/libonnxruntime_providers_cuda.so", "cudnnCreate")]
    assert log.version_not_found == [("GLIBCXX_3.4.30", "/x/onnxruntime_pybind11_state.so")]


def test_bundled_plugin_warning():
    # The format string is in onnxruntime/__init__.py of the 1.30.0 wheel.
    log = parse_log("Failed to register bundled CUDA plugin EP from /x/lib.so: boom")
    assert log.plugin_failure == "boom"


def test_nothing_recognised_in_ordinary_output():
    log = parse_log("Loading model...\ndone in 3.2 s\n")
    assert not log.recognised
    assert log.key_lines == []
    assert parse_log(None).missing == []


def test_key_lines_are_unique_and_limited():
    text = read_log("latentsync-225-libnvrtc12") * 5
    assert len(key_lines(text)) == 1
    many = "\n".join(
        f"libx{i}.so.1: cannot open shared object file: No such file or directory" for i in range(9)
    )
    assert len(key_lines(many, limit=4)) == 4


def test_tail_skips_blank_lines():
    assert tail("a\n\n b \n\n", 5) == ["a", " b"]
    assert tail(None) == []


def test_terminal_colour_codes_are_removed():
    # ONNX Runtime wraps each log line in colour codes when it writes to a terminal.
    raw = (
        "\x1b[1;31m2026-12-04 13:29:30.219 [E:onnxruntime:Default, provider_bridge_ort.cc:2395 "
        "TryGetProviderInfo_CUDA] Failed to load library "
        "/site/onnxruntime/capi/libonnxruntime_providers_cuda.so with error: "
        "libcuda.so.1: cannot open shared object file: No such file or directory\x1b[m\n"
    )
    assert "\x1b" not in plain(raw)
    assert [m.name for m in parse_log(raw).missing] == ["libcuda.so.1"]
    lines = key_lines(raw)
    assert lines and all("\x1b" not in line for line in lines)
    assert lines[0].endswith("No such file or directory")
    assert plain(None) == ""


def test_one_long_word_does_not_slow_the_parser_down():
    # A base64 blob or a minified line. Patterns that began with an open-ended
    # run of characters took time quadratic in its length: 6.6 s for 20,000
    # characters, so minutes for these.
    import time

    blobs = ("A" * 400_000, "lib.so." * 60_000, ("x" * 300 + ": ") * 1_500)
    start = time.process_time()
    for blob in blobs:
        assert parse_log(blob).missing == []
        assert key_lines(blob) == []
    assert time.process_time() - start < 5


def test_an_error_is_still_found_beside_a_long_word():
    blob = "QUJD" * 50_000
    text = blob + "\n" + read_log("ragflow-15687-libcublaslt12") + "\n" + blob + "\n"
    parsed = parse_log(text)
    assert [m.name for m in parsed.missing] == ["libcublasLt.so.12"]
    assert parsed.missing[0].while_loading.endswith("libonnxruntime_providers_cuda.so")
    assert parsed.required_cuda == 12
    assert key_lines(text)[0].startswith("Failed to load library ")


def test_library_names_are_read_from_the_words_in_front_of_the_phrase():
    text = (
        "OSError: /opt/venv/lib/libfoo-1.2+cu12.so.9.1: cannot open shared object file: "
        "No such file or directory\n"
        "ImportError: libbar.so: cannot open shared object file: No such file or directory\n"
        "nothing: cannot open shared object file\n"
    )
    assert [m.name for m in parse_log(text).missing] == ["libfoo-1.2+cu12.so.9.1", "libbar.so"]
    assert key_lines(text) == [
        "libfoo-1.2+cu12.so.9.1: cannot open shared object file: No such file or directory",
        "libbar.so: cannot open shared object file: No such file or directory",
    ]


def test_undefined_symbol_is_read_without_a_leading_pattern():
    text = (
        "ImportError: /site/onnxruntime/capi/libonnxruntime_providers_cuda.so: undefined symbol: "
        "cudnnGetVersion (ignored)\n"
    )
    parsed = parse_log(text)
    assert parsed.undefined_symbols == [
        ("/site/onnxruntime/capi/libonnxruntime_providers_cuda.so", "cudnnGetVersion")
    ]
    assert key_lines(text) == [
        "/site/onnxruntime/capi/libonnxruntime_providers_cuda.so: undefined symbol: cudnnGetVersion"
    ]


_CUBLAS_ERROR = (
    "Failed to load library libonnxruntime_providers_cuda.so with error: libcublasLt.so.12: "
    "cannot open shared object file: No such file or directory"
)


def test_an_error_far_into_a_long_line_is_found():
    # A JSON log line: one line of 17,000 characters with the error at its end.
    line = '{"msg": "' + "a" * 17000 + " " + _CUBLAS_ERROR + '"}'
    assert [m.name for m in parse_log(line).missing] == ["libcublasLt.so.12"]
    middle = "x " * 200_000 + _CUBLAS_ERROR + " y" * 200_000
    assert [m.name for m in parse_log(middle).missing] == ["libcublasLt.so.12"]
    assert key_lines(middle)[0].startswith(_CUBLAS_ERROR)
    assert len(key_lines(middle)[0]) < 500


def _cpu_seconds(text: str) -> float:
    import time

    start = time.process_time()
    parse_log(text)
    return time.process_time() - start


def test_text_that_opens_a_phrase_and_never_closes_it_is_parsed_in_linear_time():
    # Each of these took 10 to 35 seconds before: the pattern read on from
    # every opening mark to the end of the text.
    cases = [
        "version `a\n" * 20000,
        "Falling back to [a\n" * 20000,
        "\n".join(["CUDA failure 1: x " * 900] * 50),
        "version `a " * 100_000,
        "Falling back to [a " * 60_000,
        " ; GPU=0 ; hostname=h" * 50_000,
        "CUDA failure 1: x ; GPU=0 ; hostname=" * 30_000,
        "x.so" + ".1" * 500_000 + "x: cannot open shared object file",
        ("a" * 250 + ".sox: cannot open shared object file ") * 4000,
        "' not found (required by " * 40_000,
        "\n" * 1_000_000,
    ]
    for text in cases:
        assert _cpu_seconds(text) < 5, text[:40]


def test_many_different_names_are_kept_to_a_fixed_number():
    text = "".join(f"lib{i}.so: cannot open shared object file\n" for i in range(20000))
    assert _cpu_seconds(text) < 5
    assert len(parse_log(text).missing) == 64


def test_gpu_failure_is_read_without_a_pattern_that_can_run_on():
    line = (
        "CUDA failure 100: CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected ; GPU=0 ; "
        "hostname=box ; file=/onnxruntime_src/cuda_call.cc ; line=282 ; expr=cuInit(0); "
    )
    expected = GpuFailure(
        api="CUDA",
        code=100,
        message="CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected",
        expr="cuInit(0)",
    )
    assert parse_log(line).gpu_failures == [expected]
    assert parse_log("noise ; GPU=1 " + line + line).gpu_failures == [expected]
    # Without the rest of ONNX Runtime's line it is not counted as a failure.
    assert parse_log("CUDA failure 100: x ; GPU=0 and nothing else").gpu_failures == []
    assert parse_log("CUDA failure 100: x\n ; GPU=0 ; hostname=b ; expr=y;").gpu_failures == []
    assert key_lines(line) == [
        "CUDA failure 100: CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected"
    ]


def test_version_not_found_and_fallback_are_read_on_their_own_line():
    line = (
        "/lib/x86_64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.30' not found "
        "(required by /site/onnxruntime/capi/libonnxruntime_providers_cuda.so)"
    )
    parsed = parse_log(line)
    assert parsed.version_not_found == [
        ("GLIBCXX_3.4.30", "/site/onnxruntime/capi/libonnxruntime_providers_cuda.so")
    ]
    assert key_lines(line) == [
        "version `GLIBCXX_3.4.30' not found "
        "(required by /site/onnxruntime/capi/libonnxruntime_providers_cuda.so)"
    ]
    assert parse_log("version `A\n' not found (required by b)").version_not_found == []
    fallback = "Falling back to ['CUDAExecutionProvider', 'CPUExecutionProvider'] and retrying."
    assert parse_log(fallback).fell_back_to == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert parse_log("Falling back to ['A'\n] and retrying").fell_back_to == []


# --------------------------------------------------------------------------
# The real error wins, and every extractor reads the text once
# --------------------------------------------------------------------------

_ORT_CUBLAS = (
    "[E:onnxruntime:Default, provider_bridge_ort.cc:2195 TryGetProviderInfo_CUDA] "
    "Failed to load library libonnxruntime_providers_cuda.so with error: libcublasLt.so.12: "
    "cannot open shared object file: No such file or directory"
)


def _unrelated(count: int) -> str:
    return "".join(
        f"ImportError: libunrelated{i}.so.1: cannot open shared object file: "
        "No such file or directory\n"
        for i in range(count)
    )


def test_onnxruntimes_own_line_is_kept_ahead_of_other_missing_libraries():
    # 64 other libraries filled the list before, and libcublasLt was dropped.
    text = _unrelated(64) + _ORT_CUBLAS + "\n"
    parsed = parse_log(text)
    assert len(parsed.missing) == 64
    assert parsed.missing[0].name == "libcublasLt.so.12"
    assert parsed.missing[0].while_loading == "libonnxruntime_providers_cuda.so"
    assert parsed.missing[1].name == "libunrelated0.so.1"
    assert parsed.key_lines[0].startswith("Failed to load library libonnxruntime_providers_cuda")
    report = diagnose_log(text)
    assert report.findings[0].code == "cuda-libraries-not-loadable"
    assert "libcublasLt.so.12" in report.findings[0].title
    assert render_report(report).startswith("Problem 1: The loader could not find libcublasLt")


def test_onnxruntimes_own_line_wins_wherever_it_is_and_however_many_there_are():
    cudnn = _ORT_CUBLAS.replace("libcublasLt.so.12", "libcudnn.so.9")
    # Both of its lines on one physical line, as in a log written as JSON.
    one_line = _unrelated(200).replace("\n", " ") + _ORT_CUBLAS + " " + cudnn
    assert [m.name for m in parse_log(one_line).missing[:2]] == [
        "libcublasLt.so.12",
        "libcudnn.so.9",
    ]
    last = _unrelated(5000) + cudnn + "\n" + _unrelated(5000) + _ORT_CUBLAS + "\n"
    parsed = parse_log(last)
    assert [m.name for m in parsed.missing[:2]] == ["libcudnn.so.9", "libcublasLt.so.12"]
    assert all(m.while_loading for m in parsed.missing[:2])
    assert len(parsed.missing) == 64
    # A name both kinds of line give is listed once, with the library that asked for it.
    both = "libcublasLt.so.12: cannot open shared object file\n" + _ORT_CUBLAS
    assert [(m.name, m.while_loading) for m in parse_log(both).missing] == [
        ("libcublasLt.so.12", "libonnxruntime_providers_cuda.so")
    ]


def test_key_lines_put_onnxruntimes_load_failure_first():
    noise = "".join(f"Failed to create P{i}ExecutionProvider.\n" for i in range(10))
    lines = key_lines(noise + _ORT_CUBLAS + "\n")
    assert len(lines) == 4
    assert lines[0].startswith("Failed to load library libonnxruntime_providers_cuda.so")
    assert lines[1] == "Failed to create P0ExecutionProvider."


def test_key_lines_read_a_fixed_number_of_lines(monkeypatch):
    monkeypatch.setattr(logparse, "_LINES_READ", 3)
    text = "Failed to create AExecutionProvider.\n" * 5 + "Failed to create BExecutionProvider.\n"
    assert key_lines(text) == ["Failed to create AExecutionProvider."]
    monkeypatch.setattr(logparse, "_LINES_READ", 4096)
    assert key_lines(text) == [
        "Failed to create AExecutionProvider.",
        "Failed to create BExecutionProvider.",
    ]


def test_every_list_is_capped_without_repeats():
    size = 300_000
    for group, name, field_name in [
        ("gpu-failure", "different failures", "gpu_failures"),
        ("gpu-failure", "different failures, own lines", "gpu_failures"),
        ("undefined-symbol", "different symbols", "undefined_symbols"),
        ("loadlibrary", "different paths", "loadlibrary"),
        ("fell-back-to", "different names", "fell_back_to"),
        ("version-not-found", "different versions", "version_not_found"),
        ("plugin, attribute, provider", "different providers", "failed_providers"),
        ("not-available", "different providers", "not_available"),
        ("cannot-open", "different names", "missing"),
        ("not-found-or-loaded", "different names", "missing"),
        ("failed-to-load", "different names", "missing"),
    ]:
        items = getattr(parse_log(hard_logs.CASES[group][name](size)), field_name)
        assert len(items) == 64, (group, name)
        assert len({repr(item) for item in items}) == 64, (group, name)
    repeated = parse_log(hard_logs.CASES["fell-back-to"]["120 marks before a list"](size))
    assert repeated.fell_back_to == ["a"]


def test_a_gpu_failure_takes_only_its_own_expr():
    first = "CUDA failure 1: x ; GPU=0 ; hostname=h "
    second = "CUDA failure 2: y ; GPU=0 ; hostname=h ; file=f ; line=1 ; expr=g(); "
    # The first has no expr of its own, so it is not counted, and it does not take the second's.
    assert parse_log(first + second).gpu_failures == [GpuFailure("CUDA", 2, "y", "g()")]
    assert parse_log(first * 50 + " ; expr=" + "z" * 500).gpu_failures == []
    # A code too long to be a number used to stop Python's int() with an error.
    huge = "CUDA failure " + "1" * 5000 + ": x ; GPU=0 ; hostname=h ; expr=y;"
    assert parse_log(huge).gpu_failures == []
    assert parse_log("LoadLibrary failed with error " + "1" * 5000 + ' "" when').loadlibrary == []
    assert parse_log("Require cuDNN " + "9" * 5000 + ".* and CUDA 12.*").required_cuda is None


def test_tail_reads_from_the_end():
    text = "first\n" * 100_000 + "\x1b[0;93mlast but one\x1b[m  \r\n\n   \nlast"
    assert tail(text, 2) == ["last but one", "last"]
    assert tail("only", 3) == ["only"]
    assert tail(None) == [] and tail("\n\n") == []


_FIVE_MIB = 5 * 1024 * 1024


@pytest.mark.parametrize("extractor", list(hard_logs.CASES))
def test_five_megabytes_of_hard_text_per_extractor(extractor):
    # Quadratic reading took 4 to 13 seconds of CPU on inputs like these, and
    # the slowest of them now takes about one. Each is explained in full, as
    # `ortdoctor explain` does it.
    for name, build in hard_logs.CASES[extractor].items():
        text = build(_FIVE_MIB)[:_FIVE_MIB]
        start = time.process_time()
        render_report(diagnose_log(text))
        spent = time.process_time() - start
        assert spent < 4, f"{extractor}, {name}: {spent:.1f} s of CPU for 5 MiB"


@pytest.mark.parametrize("extractor", list(hard_logs.CASES))
def test_memory_stays_near_the_size_of_the_text(extractor):
    # One of these took 237 MB for 1 MB of text before: every opening mark
    # read the same list again and kept all of it.
    size = 512 * 1024
    for name, build in hard_logs.CASES[extractor].items():
        text = build(size)[:size]
        tracemalloc.start()
        try:
            render_report(diagnose_log(text))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peak < 3 * size, f"{extractor}, {name}: {peak / size:.1f} times the text"
