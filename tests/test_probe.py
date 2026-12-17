"""The parts that start a real child process, and the ones that need ONNX Runtime.

The tests marked ``needs_ort`` run only where ONNX Runtime is importable. The
others run everywhere.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import sysconfig
import time

import pytest

from ortdoctor import driver
from ortdoctor.collect import collect
from ortdoctor.diagnose import diagnose
from ortdoctor.driver import parse_nvidia_smi, query_driver
from ortdoctor.environment import Environment, EnvironmentError_
from ortdoctor.model import tiny_model
from ortdoctor.probe import run_probe
from ortdoctor.report import CPU, CUDA

# An uninstall can leave an empty onnxruntime folder. Python finds that as a
# namespace package with no file behind it, so ask for the file.
_SPEC = importlib.util.find_spec("onnxruntime")
HAS_ORT = _SPEC is not None and _SPEC.origin is not None
needs_ort = pytest.mark.skipif(not HAS_ORT, reason="ONNX Runtime is not installed")


def test_environment_of_this_interpreter():
    env = Environment.current()
    assert env.python == sys.executable
    assert env.is_current
    assert env.arch in ("x86_64", "aarch64") or env.arch


def test_environment_of_another_interpreter():
    env = Environment.for_python(sys.executable)
    assert env.version == Environment.current().version
    assert env.system == Environment.current().system
    assert not env.is_current
    assert any("site-packages" in p for p in env.sys_path)


def test_environment_of_a_missing_interpreter():
    with pytest.raises(EnvironmentError_, match="cannot run"):
        Environment.for_python("/no/such/python")


def test_child_asks_the_loader_for_a_library():
    result = run_probe(Environment.current(), dlopen=["libortdoctor-not-there.so.99"])
    assert result.returncode == 0
    assert set(result.dlopen) == {"libortdoctor-not-there.so.99"}
    assert result.dlopen["libortdoctor-not-there.so.99"]


def test_child_reports_an_import_failure_or_a_session():
    result = run_probe(Environment.current(), providers=[CPU], model=tiny_model())
    assert result.returncode == 0
    if HAS_ORT:
        assert result.got(CPU)
    else:
        # An empty folder imports and then fails at the first use.
        assert "onnxruntime" in (result.import_error or result.session_error)


def test_tiny_model_is_a_small_protobuf():
    data = tiny_model()
    assert data[:2] == b"\x08\x07"  # ir_version = 7
    assert b"Add" in data and len(data) < 200


def test_parse_nvidia_smi():
    assert parse_nvidia_smi("550.54.15, Tesla T4\n550.54.15, Tesla T4\n") == (
        "550.54.15",
        ["Tesla T4", "Tesla T4"],
    )
    assert parse_nvidia_smi("NVIDIA-SMI has failed because it couldn't communicate\n") == (None, [])


@needs_ort
def test_tiny_model_runs_in_onnxruntime():
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(tiny_model(), providers=[CPU])
    x = np.array([[1, 2, 3, 4]], dtype=np.float32)
    (y,) = session.run(None, {"x": x})
    assert y.tolist() == [[2, 4, 6, 8]]


@needs_ort
def test_real_session_probe_reports_what_onnxruntime_has():
    import onnxruntime as ort

    result = run_probe(Environment.current(), providers=[CUDA, CPU], model=tiny_model())
    assert result.version == ort.__version__
    assert result.available_providers == ort.get_available_providers()
    assert result.module_file == ort.__file__
    assert result.session_providers is not None


@needs_ort
def test_real_diagnosis_agrees_with_onnxruntime():
    import onnxruntime as ort

    report = collect(Environment.current())
    diagnose(report)
    assert report.version == ort.__version__
    # One wheel as a rule. An environment with both wheels has two of one version.
    assert {d.version for d in report.active_dists} == {ort.__version__}
    if CUDA not in ort.get_available_providers():
        assert not report.ok
        one_wheel = len(report.active_dists) == 1
        expected = "cpu-only-build" if one_wheel else "two-wheels-cpu-on-disk"
        assert [f.code for f in report.findings] == [expected]


def test_environment_records_what_pip_looks_at():
    here = Environment.current()
    assert here.implementation == sys.implementation.name
    assert here.free_threaded == bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert here.libc == "" or here.libc == "musl" or here.libc.startswith("glibc ")
    if sys.platform.startswith("linux"):
        assert here.libc, "a Linux system has glibc or musl"
    other = Environment.for_python(sys.executable)
    assert (other.libc, other.implementation, other.free_threaded) == (
        here.libc,
        here.implementation,
        here.free_threaded,
    )


def test_libc_is_read_as_glibc_or_musl(monkeypatch):
    import glob

    from ortdoctor.environment import _own_wheel_facts

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "confstr", lambda name: "glibc 2.41", raising=False)
    assert _own_wheel_facts()["libc"] == "glibc 2.41"

    def no_such_name(name):
        raise ValueError("unrecognized configuration name")

    # musl has no CS_GNU_LIBC_VERSION, and its loader is /lib/ld-musl-<cpu>.so.1.
    monkeypatch.setattr(os, "confstr", no_such_name, raising=False)
    monkeypatch.setattr(glob, "glob", lambda pattern: ["/lib/ld-musl-aarch64.so.1"])
    assert _own_wheel_facts()["libc"] == "musl"
    monkeypatch.setattr(glob, "glob", lambda pattern: [])
    assert _own_wheel_facts()["libc"] == ""


# nvidia-smi, played by small scripts. A driver problem must not read as "no
# nvidia-smi here".

_LINUX = Environment(
    python="python", version="3.12.0", sys_path=[], prefix="", system="Linux", machine="x86_64"
)
posix_only = pytest.mark.skipif(os.name != "posix", reason="the fake nvidia-smi is a shell script")


def _fake_smi(tmp_path, monkeypatch, script: str | None):
    folder = tmp_path / "bin"
    folder.mkdir()
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}/usr/bin{os.pathsep}/bin")
    if script is None:
        monkeypatch.setenv("PATH", str(folder))
        return None
    exe = folder / "nvidia-smi"
    exe.write_text(script, encoding="utf-8")
    exe.chmod(0o755)
    return exe


@posix_only
def test_nvidia_smi_that_answers(tmp_path, monkeypatch):
    exe = _fake_smi(tmp_path, monkeypatch, "#!/bin/sh\necho '550.54.15, Tesla T4'\n")
    info = query_driver(_LINUX)
    assert (info.found, info.version, info.gpus) == (True, "550.54.15", ["Tesla T4"])
    assert (info.error, info.problem, info.path) == (None, None, str(exe))


@posix_only
def test_no_nvidia_smi_on_the_path(tmp_path, monkeypatch):
    _fake_smi(tmp_path, monkeypatch, None)
    info = query_driver(_LINUX)
    assert (info.checked, info.found, info.error, info.problem) == (True, False, None, None)


@posix_only
@pytest.mark.parametrize("script", ["exec sleep 60", "sleep 60"])
def test_nvidia_smi_that_hangs_is_found_and_timed_out(tmp_path, monkeypatch, script):
    # The second script leaves a child holding the output open after the
    # shell is killed, as a wedged tool can. Neither may hold ortdoctor up.
    exe = _fake_smi(tmp_path, monkeypatch, f"#!/bin/sh\n{script}\n")
    monkeypatch.setattr(driver, "SMI_TIMEOUT", 1)
    start = time.monotonic()
    info = query_driver(_LINUX)
    assert time.monotonic() - start < 30
    assert (info.checked, info.found, info.problem) == (True, True, "timeout")
    assert info.error == "no answer within 1 seconds"
    assert (info.path, info.version) == (str(exe), None)


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        # A killed process that nobody has waited for yet still has its number.
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            return f.read().rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return True


@posix_only
def test_what_a_hung_nvidia_smi_started_is_stopped_with_it(tmp_path, monkeypatch):
    # nvidia-smi can be a wrapper script. Killing the script alone left the
    # program it had started running.
    noted = tmp_path / "child.pid"
    script = f"#!/bin/sh\nsleep 300 &\necho $! > {noted}\nsleep 300\n"
    _fake_smi(tmp_path, monkeypatch, script)
    monkeypatch.setattr(driver, "SMI_TIMEOUT", 2)
    info = query_driver(_LINUX)
    assert info.problem == "timeout"
    child = int(noted.read_text())
    deadline = time.monotonic() + 10
    while _running(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _running(child), f"process {child} outlived nvidia-smi"


@posix_only
def test_nvidia_smi_is_stopped_when_ortdoctor_is_interrupted(tmp_path, monkeypatch):
    # It runs in a session of its own, where Ctrl-C does not reach it.
    noted = tmp_path / "own.pid"
    _fake_smi(tmp_path, monkeypatch, f"#!/bin/sh\necho $$ > {noted}\nexec sleep 300\n")

    def interrupted(self, *args, **kwargs):
        deadline = time.monotonic() + 10
        while not noted.exists() or not noted.read_text().strip():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(driver.subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        query_driver(_LINUX)
    pid = int(noted.read_text())
    deadline = time.monotonic() + 10
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _running(pid)


@posix_only
def test_nvidia_smi_that_cannot_start_is_found(tmp_path, monkeypatch):
    exe = _fake_smi(tmp_path, monkeypatch, "#!/no/such/interpreter\n")
    info = query_driver(_LINUX)
    assert (info.checked, info.found, info.problem) == (True, True, "cannot-run")
    assert info.error and "TimeoutExpired" not in info.error
    assert info.path == str(exe)


@posix_only
def test_nvidia_smi_that_reports_a_driver_problem(tmp_path, monkeypatch):
    said = "NVIDIA-SMI has failed because it could not communicate with the NVIDIA driver."
    _fake_smi(tmp_path, monkeypatch, f"#!/bin/sh\necho '{said}'\nexit 9\n")
    info = query_driver(_LINUX)
    assert (info.found, info.problem, info.error) == (True, "failed", said)
