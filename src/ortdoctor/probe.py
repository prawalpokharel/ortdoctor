"""Try things in a child process and capture what ONNX Runtime prints.

ONNX Runtime writes the reason for a failed provider from C++, straight to
the process's standard error, where Python cannot catch it. Running the
attempt in a child process with both streams piped captures all of it, and a
crash inside a provider library cannot take ortdoctor down with it.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .environment import Environment
from .logparse import plain

# Runs inside the examined interpreter, which may be older than ortdoctor's
# own. Keep it to plain syntax and the standard library.
_CHILD = r"""
import json
import sys


def describe(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def main():
    with open(sys.argv[1], "r") as fh:
        cfg = json.load(fh)
    res = {}
    try:
        if cfg.get("dlopen") is not None:
            import ctypes

            loaded = {}
            for name in cfg["dlopen"]:
                try:
                    ctypes.CDLL(name)
                    loaded[name] = None
                except OSError as exc:
                    loaded[name] = str(exc)
            res["dlopen"] = loaded
            return
        try:
            import onnxruntime as ort
        except BaseException as exc:
            res["import_error"] = describe(exc)
            return
        res["module_file"] = getattr(ort, "__file__", None)
        res["version"] = getattr(ort, "__version__", None)
        res["has_preload"] = hasattr(ort, "preload_dlls")
        for key, attr in (
            ("available_providers", "get_available_providers"),
            ("build_info", "get_build_info"),
        ):
            try:
                res[key] = getattr(ort, attr)()
            except BaseException as exc:
                res[key + "_error"] = describe(exc)
        if cfg.get("preload"):
            try:
                ort.preload_dlls()
            except BaseException as exc:
                res["preload_error"] = describe(exc)
        if cfg.get("model") is None:
            return
        try:
            session = ort.InferenceSession(cfg["model"], providers=cfg["providers"])
            res["session_providers"] = session.get_providers()
        except BaseException as exc:
            res["session_error"] = describe(exc)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        with open(cfg["out"], "w") as fh:
            json.dump(res, fh)


main()
"""


@dataclass
class ProbeResult:
    requested: list[str] = field(default_factory=list)
    import_error: str | None = None
    module_file: str | None = None
    version: str | None = None
    has_preload: bool | None = None
    available_providers: list[str] | None = None
    build_info: str | None = None
    session_providers: list[str] | None = None
    session_error: str | None = None
    preload_error: str | None = None
    dlopen: dict[str, str | None] | None = None
    log: str = ""
    returncode: int | None = None
    timed_out: bool = False
    launch_error: str | None = None

    def got(self, provider: str) -> bool:
        return provider in (self.session_providers or [])

    @property
    def text(self) -> str:
        """Everything worth parsing: the captured output and the exceptions."""
        parts = [self.log, self.import_error or "", self.session_error or ""]
        return "\n".join(p for p in parts if p)


def run_probe(
    env: Environment,
    *,
    providers: list[str] | None = None,
    model: bytes | str | None = None,
    preload: bool = False,
    dlopen: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> ProbeResult:
    """Run one attempt in the examined interpreter.

    ``model`` is model bytes or a path. With ``dlopen`` the child only asks
    the loader for each named library and reports what the loader said.
    """
    result = ProbeResult(requested=list(providers or []))
    with tempfile.TemporaryDirectory(prefix="ortdoctor-") as tmp:
        folder = Path(tmp)
        script = folder / "ortdoctor_probe_child.py"
        script.write_text(_CHILD, encoding="utf-8")
        out_path = folder / "result.json"
        model_path: str | None
        if isinstance(model, bytes):
            (folder / "probe.onnx").write_bytes(model)
            model_path = str(folder / "probe.onnx")
        else:
            model_path = model
        cfg = {
            "out": str(out_path),
            "providers": list(providers or []),
            "model": model_path,
            "preload": preload,
            "dlopen": dlopen,
        }
        cfg_path = folder / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        child_env = dict(env.environ)
        child_env.update(extra_env or {})
        child_env["PYTHONUNBUFFERED"] = "1"
        try:
            done = subprocess.run(
                [env.python, str(script), str(cfg_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=child_env,
                timeout=timeout,
                check=False,
            )
            result.returncode = done.returncode
            result.log = plain(done.stdout.decode("utf-8", "replace"))
        except subprocess.TimeoutExpired as exc:
            result.timed_out = True
            result.log = plain((exc.stdout or b"").decode("utf-8", "replace"))
        except OSError as exc:
            result.launch_error = f"{type(exc).__name__}: {exc}"
            return result

        try:
            data = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    result.import_error = data.get("import_error")
    result.module_file = data.get("module_file")
    result.version = data.get("version")
    result.has_preload = data.get("has_preload")
    result.available_providers = data.get("available_providers")
    result.build_info = data.get("build_info")
    result.session_providers = data.get("session_providers")
    result.session_error = data.get("session_error")
    result.preload_error = data.get("preload_error")
    result.dlopen = data.get("dlopen")
    return result
