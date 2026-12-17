from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest

import ortdoctor
from conftest import CPU_PROVIDERS, GPU_PROVIDERS, LOGS, read_log
from ortdoctor import cli
from ortdoctor.report import CPU, CUDA


@pytest.fixture
def on_machine(machine, monkeypatch):
    """Make the CLI examine the fake machine."""
    monkeypatch.setattr(cli, "_environment", lambda python: machine.env())
    return machine


def _model(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"\x08\x07")
    return path


# -- ortdoctor ---------------------------------------------------------------


def test_doctor_exits_1_and_prints_the_fix_when_the_provider_is_not_used(on_machine, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    on_machine.session([CPU], available=GPU_PROVIDERS, log=read_log("ragflow-15687-libcublaslt12"))
    on_machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="preload")
    on_machine.session([CUDA, CPU], available=GPU_PROVIDERS, when="path")

    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "Installed   onnxruntime-gpu 1.24.4" in out
    assert (
        "Providers   TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider" in out
    )
    assert "Built for   CUDA 12 and cuDNN 9 (the provider library links libcublasLt.so.12" in out
    assert "asked for CUDAExecutionProvider, got CPUExecutionProvider" in out
    assert (
        "  libcublasLt.so.12  NOT VISIBLE  site-packages/nvidia/cublas/lib "
        "(pip package folder, nvidia-cublas-cu12 12.8.4.1)\n"
    ) in out
    assert "(pip package folder, nvidia-cuda-nvrtc-cu12 12.8.93, loaded on demand)" in out
    assert "Driver      550.54.15, Tesla T4" in out
    assert "Problem: The CUDA 12 libraries are installed, but the loader cannot see them" in out
    assert "onnxruntime.preload_dlls()" in out
    assert "Tried here: with this, the session gets CUDAExecutionProvider." in out
    assert out.rstrip().endswith(
        "Result: CUDAExecutionProvider is NOT in use (CPUExecutionProvider)."
    )


def test_doctor_exits_0_when_the_provider_is_used(on_machine, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        path = on_machine.site / "nvidia/cublas/lib" / name
        on_machine.ldconfig += f"\t{name} (libc6,x86-64) => {path}\n"
    folders = sorted((on_machine.site / "nvidia").glob("*/lib"))
    on_machine.environ["LD_LIBRARY_PATH"] = ":".join(str(f) for f in folders[1:])
    on_machine.session([CUDA, CPU], available=GPU_PROVIDERS)
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "(loader cache)" in out and "(LD_LIBRARY_PATH)" in out
    assert out.rstrip().endswith("Result: CUDAExecutionProvider is in use.")


def test_doctor_json(on_machine, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_ort("onnxruntime", "1.24.4", cuda=None)
    on_machine.environ["SECRET_TOKEN"] = "do-not-print"
    on_machine.session([CPU], available=CPU_PROVIDERS)
    assert cli.main(["--json"]) == 1
    raw = capsys.readouterr().out
    data = json.loads(raw)
    assert data["ok"] is False
    assert data["provider"] == CUDA
    assert sorted(d["name"] for d in data["distributions"]) == ["onnxruntime", "onnxruntime-gpu"]
    assert data["on_disk"]["owner"] == "onnxruntime"
    assert data["session"]["providers"] == [CPU]
    assert [f["code"] for f in data["findings"]] == ["two-wheels-cpu-on-disk"]
    assert data["findings"][0]["steps"][0]["options"][0]["commands"][1] == (
        "python -m pip install onnxruntime-gpu==1.24.4"
    )
    assert "do-not-print" not in raw


def test_no_session_creates_no_session(on_machine, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    assert cli.main(["--no-session"]) == 1
    assert on_machine.calls == []
    out = capsys.readouterr().out
    assert "Session  " not in out and "Model  " not in out
    assert "Result: problems found. No session was created (--no-session)." in out


def test_no_verify(on_machine, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    on_machine.session([CPU], available=GPU_PROVIDERS, log=read_log("ragflow-15687-libcublaslt12"))
    assert cli.main(["--no-verify"]) == 1
    assert on_machine.calls == ["plain"]
    assert "Tried here" not in capsys.readouterr().out


# -- ortdoctor check -----------------------------------------------------------


def test_check_fails_when_the_session_is_on_the_cpu(on_machine, tmp_path, capsys):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    model = _model(tmp_path)
    assert cli.main(["check", str(model), "--require", "cuda"]) == 1
    out = capsys.readouterr().out
    assert on_machine.last_model == str(model.resolve())
    assert f"Model       {model}" in out.replace("\n" + " " * 12, " ")
    assert "Session     asked for CUDAExecutionProvider, got CPUExecutionProvider" in out
    assert "Problem: This ONNX Runtime build has no CUDA provider" in out


def test_check_passes_and_prints_one_line(on_machine, tmp_path, capsys):
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    folders = sorted((on_machine.site / "nvidia").glob("*/lib"))
    on_machine.environ["LD_LIBRARY_PATH"] = ":".join(str(f) for f in folders)
    on_machine.session([CUDA, CPU], available=GPU_PROVIDERS)
    model = _model(tmp_path)
    assert cli.main(["check", str(model)]) == 0
    assert capsys.readouterr().out == (
        f"ok: {model}: required CUDAExecutionProvider, session has "
        "CUDAExecutionProvider, CPUExecutionProvider\n"
    )


def test_check_quiet_failure_is_one_line(on_machine, tmp_path, capsys):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    model = _model(tmp_path)
    assert cli.main(["check", str(model), "--require", "cuda", "--quiet"]) == 1
    assert capsys.readouterr().out == (
        f"FAILED: {model}: required CUDAExecutionProvider, session has CPUExecutionProvider\n"
    )


def test_check_can_require_the_cpu_provider(on_machine, tmp_path, capsys):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    assert cli.main(["check", str(_model(tmp_path)), "--require", "cpu"]) == 0
    assert capsys.readouterr().out.startswith("ok: ")


def test_check_json(on_machine, tmp_path, capsys):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    model = _model(tmp_path)
    assert cli.main(["check", str(model), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["model"] == str(model)
    assert data["ok"] is False


def test_check_usage_errors(on_machine, tmp_path, capsys):
    assert cli.main(["check", str(tmp_path / "missing.onnx")]) == 2
    assert "no such model file" in capsys.readouterr().err
    assert cli.main(["check", str(_model(tmp_path)), "--require", "gpu"]) == 2
    assert "unknown provider 'gpu'" in capsys.readouterr().err
    assert on_machine.calls == []
    with pytest.raises(SystemExit) as exc:
        cli.main(["--no-session", "check", str(_model(tmp_path))])
    assert exc.value.code == 2


# -- ortdoctor explain ---------------------------------------------------------


def test_explain_a_file(capsys):
    path = LOGS / "ragflow-15687-libcublaslt12.txt"
    assert cli.main(["explain", str(path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("Problem: The loader could not find libcublasLt.so.12 (CUDA 12)")
    assert "libcublasLt.so.12 comes from the pip package nvidia-cublas-cu12." in out
    assert "onnxruntime.preload_dlls()" in out
    assert "/etc/ld.so.conf.d/nvidia-pip.conf && ldconfig" in out
    assert "Result:" not in out


def test_explain_standard_input(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(read_log("latentsync-225-not-available")))
    assert cli.main(["explain"]) == 1
    assert "Problem: This ONNX Runtime build has no CUDA provider" in capsys.readouterr().out


def test_explain_standard_input_that_is_not_utf8():
    # With strict decoding of standard input, as under a UTF-8 locale, reading
    # it as text stopped at the first byte that is not UTF-8.
    log = b"caf\xe9 \xff\xfe\n" + read_log("ragflow-15687-libcublaslt12").encode()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8:strict", "LC_ALL": "en_US.UTF-8"}
    done = subprocess.run(
        [sys.executable, "-m", "ortdoctor", "explain"],
        input=log,
        capture_output=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert done.returncode == 1, done.stderr.decode(errors="replace")
    assert done.stderr == b""
    assert done.stdout.startswith(b"Problem: The loader could not find libcublasLt.so.12")


def test_explain_json(capsys):
    assert cli.main(["explain", str(LOGS / "rembg-849-no-device.txt"), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert [f["code"] for f in data["findings"]] == ["no-cuda-device"]


_WINDOWS_LOG = "deface-26-loadlibrary-126"


@pytest.mark.parametrize(
    "encode",
    [
        lambda text: b"\xff\xfe" + text.encode("utf-16-le"),  # PowerShell 5.1: ortdoctor > log
        lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
        lambda text: text.encode("utf-16-le"),
        lambda text: text.encode("utf-16-be"),
        lambda text: b"\xef\xbb\xbf" + text.encode("utf-8"),
        lambda text: text.encode("utf-32"),
        lambda text: ("\u65e5\u672c\u8a9e\u306e\u30ed\u30b0 " * 600 + text).encode("utf-16"),
    ],
    ids=["utf16le-bom", "utf16be-bom", "utf16le", "utf16be", "utf8-bom", "utf32", "utf16-cjk"],
)
def test_explain_reads_what_windows_tools_write(tmp_path, capsys, monkeypatch, encode):
    # A UTF-16 log was read as UTF-8, and nothing in it was recognised.
    raw = encode(read_log(_WINDOWS_LOG))
    path = tmp_path / "log.txt"
    path.write_bytes(raw)
    assert cli.main(["explain", str(path)]) == 1
    from_file = capsys.readouterr().out
    assert from_file.startswith("Problem: The CUDA provider DLL cannot load one of its")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8"))
    assert cli.main(["explain"]) == 1
    assert capsys.readouterr().out == from_file


def test_decode_log_never_raises_and_keeps_utf8_as_it_is():
    text = read_log(_WINDOWS_LOG)
    assert cli.decode_log(text.encode()) == text
    assert cli.decode_log(b"") == ""
    assert cli.decode_log(b"\xff\xfe") == ""
    assert cli.decode_log(b"\xff\xfe\x41") == "\ufffd"  # half a character
    # A few zero bytes do not make UTF-8 text UTF-16.
    assert cli.decode_log(b"ab\x00cd " * 50 + text.encode()).endswith(text)
    assert cli.decode_log(bytes(range(256)) * 40)
    assert "caf\ufffd" in cli.decode_log(b"caf\xe9 " + text.encode())


def test_explain_with_standard_input_closed(capsys, monkeypatch):
    # `ortdoctor explain <&-` ended in an AttributeError traceback.
    monkeypatch.setattr(sys, "stdin", None)
    assert cli.main(["explain"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "ortdoctor: standard input is closed. Give a file name, or pipe the log in.\n"
    )


@pytest.mark.skipif(os.name != "posix", reason="closes a file descriptor before exec")
def test_explain_with_standard_streams_closed_in_a_real_process():
    command = [sys.executable, "-m", "ortdoctor", "explain"]
    done = subprocess.run(
        command,
        preexec_fn=lambda: os.close(0),
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert (done.returncode, done.stdout) == (2, b"")
    assert done.stderr.startswith(b"ortdoctor: standard input is closed.")
    assert b"Traceback" not in done.stderr
    # With standard output closed the exit status is still the answer.
    done = subprocess.run(
        [*command, str(LOGS / "ragflow-15687-libcublaslt12.txt")],
        preexec_fn=lambda: os.close(1),
        stderr=subprocess.PIPE,
        timeout=120,
        check=False,
    )
    assert (done.returncode, done.stderr) == (1, b"")


def test_closed_output_streams_do_not_stop_any_command(on_machine, monkeypatch, tmp_path):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    assert cli.main([]) == 1
    assert cli.main(["--json"]) == 1
    assert cli.main(["check", str(_model(tmp_path)), "--quiet"]) == 1
    assert cli.main(["check", str(tmp_path / "missing.onnx")]) == 2
    assert cli.main(["explain", str(tmp_path / "missing.txt")]) == 2
    assert cli.main(["explain", str(LOGS / "ragflow-15687-libcublaslt12.txt")]) == 1


def test_explain_text_it_does_not_know(tmp_path, capsys):
    path = tmp_path / "log.txt"
    path.write_text("all good here\n")
    assert cli.main(["explain", str(path)]) == 0
    assert "did not recognise" in capsys.readouterr().out
    assert cli.main(["explain", str(tmp_path / "missing.txt")]) == 2
    assert "cannot read" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("ragflow-15687-libcublaslt12", "cuda-libraries-not-loadable"),
        ("rembg-849-libcublaslt13", "cuda-libraries-not-loadable"),
        ("latentsync-225-libnvrtc12", "cuda-libraries-not-loadable"),
        ("onnxruntime-ros-17-libcudnn9", "cuda-libraries-not-loadable"),
        ("faster-whisper-516-ctranslate2", "cuda-libraries-not-loadable"),
        ("latentsync-225-not-available", "cpu-only-build"),
        ("layerdivider-50-not-available", "cpu-only-build"),
        ("rembg-849-no-device", "no-cuda-device"),
        ("piper-162-no-device", "no-cuda-device"),
        ("sd-webui-rembg-35-driver-too-old", "driver-too-old"),
        ("rembg-849-cublas-feature", "gpu-not-supported"),
        ("deface-26-loadlibrary-126", "windows-dll-missing"),
        ("liveportrait-337-loadlibrary-126", "windows-dll-missing"),
        ("viseron-1451-require-cuda13", "cuda-provider-not-created"),
    ],
)
def test_every_recorded_log_gets_a_diagnosis(name, code, capsys):
    assert cli.main(["explain", str(LOGS / f"{name}.txt"), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert [f["code"] for f in data["findings"]] == [code]


def test_every_fixture_file_is_covered():
    rows = test_every_recorded_log_gets_a_diagnosis.pytestmark[0].args[1]
    assert {p.stem for p in LOGS.glob("*.txt")} == {row[0] for row in rows}


# -- the program itself ---------------------------------------------------------


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out == f"ortdoctor {ortdoctor.__version__}\n"


def test_runs_as_a_module():
    done = subprocess.run(
        [sys.executable, "-m", "ortdoctor", "explain", str(LOGS / "piper-162-no-device.txt")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1
    assert done.stdout.startswith("Problem: No CUDA device is visible to this process")


def test_a_python_that_does_not_exist(capsys):
    assert cli.main(["--python", "/no/such/python"]) == 2
    assert "cannot run /no/such/python" in capsys.readouterr().err


def test_a_long_finding_title_wraps_under_itself():
    from ortdoctor.render import WIDTH, render_finding
    from ortdoctor.report import Finding

    title = "The CPU wheel has overwritten the GPU wheel " + "(onnxruntime 1.30.0) " * 4
    lines = render_finding(Finding("two-wheels-cpu-on-disk", "error", title.strip()))
    assert lines[0].startswith("Problem: The CPU wheel")
    assert len(lines) > 1
    assert all(line.startswith(" " * len("Problem: ")) for line in lines[1:])
    assert all(len(line) <= WIDTH for line in lines)


# -- how many sessions check creates -------------------------------------------


@pytest.fixture
def hidden_libraries(on_machine, tmp_path, monkeypatch):
    """A GPU wheel whose libraries are hidden: the case in which the fixes are tried."""
    on_machine.install_ort("onnxruntime-gpu", "1.24.4", cuda="12.8")
    on_machine.install_cuda12_wheels()
    on_machine.session([CPU], available=GPU_PROVIDERS, log=read_log("ragflow-15687-libcublaslt12"))
    seen: dict = {}
    real = cli.collect

    def spy(env, **kwargs):
        seen.clear()
        seen.update(kwargs)
        return real(env, **kwargs)

    monkeypatch.setattr(cli, "collect", spy)
    return on_machine, _model(tmp_path), seen


def test_check_quiet_creates_the_session_once(hidden_libraries, capsys):
    machine, model, seen = hidden_libraries
    assert cli.main(["check", str(model), "--quiet"]) == 1
    assert machine.calls == ["plain"]
    assert seen["verify"] is False and seen["ask_loader"] is False
    assert capsys.readouterr().out.count("\n") == 1


def test_check_without_quiet_tries_the_fixes(hidden_libraries, capsys):
    machine, model, seen = hidden_libraries
    assert cli.main(["check", str(model)]) == 1
    assert machine.calls == ["plain", "preload", "path"]
    assert seen["verify"] is True and seen["ask_loader"] is True
    assert "Tried here" in capsys.readouterr().out


@pytest.mark.parametrize("before", [True, False])
def test_check_honours_no_verify_on_either_side_of_the_command(hidden_libraries, capsys, before):
    machine, model, seen = hidden_libraries
    argv = ["check", str(model), "--no-verify"]
    if before:
        argv = ["--no-verify", "check", str(model)]
    assert cli.main(argv) == 1
    assert machine.calls == ["plain"]
    assert seen["verify"] is False and seen["ask_loader"] is True
    out = capsys.readouterr().out
    assert "Tried here" not in out and "Problem" in out


def test_check_quiet_with_json_still_examines_the_libraries(hidden_libraries, capsys):
    _machine, model, seen = hidden_libraries
    assert cli.main(["check", str(model), "--quiet", "--json"]) == 1
    assert seen["ask_loader"] is True
    assert json.loads(capsys.readouterr().out)["libraries"]


def test_no_verify_after_the_plain_command_still_works(hidden_libraries):
    machine, _model_path, _seen = hidden_libraries
    assert cli.main(["--no-verify"]) == 1
    assert machine.calls == ["plain"]


# -- a --python that is not Python --------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="needs a shell script")
@pytest.mark.parametrize("answer", ["{}", '{"version": "3.12"}', "[1, 2]", "not json", ""])
def test_a_program_that_answers_like_no_python_is_a_usage_error(tmp_path, capsys, answer):
    fake = tmp_path / "fakepython"
    fake.write_text(f"#!/bin/sh\necho '{answer}'\n")
    fake.chmod(0o755)
    assert cli.main(["--python", str(fake), "--no-session"]) == 2
    captured = capsys.readouterr()
    assert "did not answer as a Python interpreter" in captured.err
    assert "Traceback" not in captured.err and captured.out == ""


# -- explain --json describes no machine --------------------------------------


def test_explain_json_reports_no_environment(capsys):
    assert cli.main(["explain", str(LOGS / "rembg-849-no-device.txt"), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["log_only"] is True
    assert data["python"] is None
    assert "x86_64" not in json.dumps(data) and '"Linux"' not in json.dumps(data)


def test_doctor_json_reports_the_examined_environment(on_machine, capsys):
    on_machine.install_ort("onnxruntime", "1.30.0", cuda=None)
    on_machine.session([CPU], available=CPU_PROVIDERS)
    assert cli.main(["--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["log_only"] is False
    assert data["python"]["system"] == "Linux" and data["python"]["machine"] == "x86_64"


def test_no_session_help_says_what_still_runs(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "ldconfig -p and nvidia-smi" in text
    assert "only read files" not in text
