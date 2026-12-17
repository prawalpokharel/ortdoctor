"""Print a report as text or as JSON."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

from .report import Finding, Report

WIDTH = 88
_LABEL = 12


def _wrap(text: str, indent: str, width: int = WIDTH, hang: int = 0) -> list[str]:
    if text.startswith("  "):  # quoted output: keep as it is
        return [indent + text]
    return textwrap.wrap(
        text,
        width=width,
        initial_indent=indent,
        subsequent_indent=indent + " " * hang,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [indent]


def _row(label: str, value: str) -> list[str]:
    head = f"{label:<{_LABEL}}"
    lines = textwrap.wrap(
        value,
        width=WIDTH,
        initial_indent=head,
        subsequent_indent=" " * _LABEL,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return lines or [head.rstrip()]


# --------------------------------------------------------------------------
# Facts
# --------------------------------------------------------------------------


def render_facts(r: Report) -> list[str]:
    env = r.env
    out: list[str] = []
    where = f"{env.system} {env.machine}" + (", in a container" if env.in_container else "")
    out += _row("Python", f"{env.python} ({env.version}, {where})")

    # 1. Distributions, and whose files are on disk.
    if r.dists:
        out += _row("Installed", ", ".join(d.label for d in r.dists))
    else:
        out += _row("Installed", "no ONNX Runtime distribution")
    if r.on_disk.package_dir is not None:
        value = str(r.on_disk.package_dir)
        if r.on_disk.owner_evidence and len(r.active_dists) > 1:
            value += f". {r.on_disk.owner_evidence}"
        elif not r.on_disk.has_init:
            value += ". It has no __init__.py"
        out += _row("On disk", value)

    # 2. Providers and the build.
    probe = r.probe
    if probe is not None and probe.available_providers is not None:
        out += _row("Providers", ", ".join(probe.available_providers) or "none")
    if r.build.cuda_major is not None:
        out += _row("Built for", r.build.describe())

    # 3. The session.
    if probe is not None:
        if not probe.import_error and not probe.launch_error:
            out += _row("Model", r.model if r.model else "a one-node test model (y = x + x)")
        if probe.launch_error:
            out += _row("Session", f"could not start {env.python}: {probe.launch_error}")
        elif probe.timed_out:
            out += _row("Session", "the test did not finish in time")
        elif probe.import_error:
            out += _row("Session", f"import onnxruntime failed: {probe.import_error}")
        elif probe.session_providers is not None:
            got = ", ".join(probe.session_providers)
            out += _row("Session", f"asked for {r.provider}, got {got}")
        elif probe.session_error:
            out += _row("Session", f"failed: {_first_line(probe.session_error)}")
        elif probe.returncode not in (0, None):
            out += _row("Session", f"the test process ended with status {probe.returncode}")
        for line in r.parsed.key_lines:
            out += _wrap(f"said: {line}", " " * _LABEL)

    # 4. Libraries.
    if r.libs:
        site = r.on_disk.package_dir.parent if r.on_disk.package_dir is not None else None
        out.append("Libraries")
        width = max(len(lib.soname) for lib in r.libs)
        for lib in r.libs:
            state, where = _lib_state(lib, site)
            out.append(f"  {lib.soname:<{width}}  {state:<11}  {where}".rstrip())

    # 5. Driver.
    d = r.driver
    if d.checked:
        if not d.found:
            out += _row("Driver", "nvidia-smi not found")
        elif d.error and d.problem == "timeout":
            out += _row("Driver", f"nvidia-smi does not answer ({d.error})")
        elif d.error and d.problem == "cannot-run":
            out += _row("Driver", f"nvidia-smi could not be started ({d.error})")
        elif d.error:
            out += _row("Driver", f"nvidia-smi failed: {d.error}")
        else:
            gpus = f", {', '.join(d.gpus)}" if d.gpus else ""
            out += _row("Driver", f"{d.version}{gpus}")
    return out


def _first_line(text: str) -> str:
    rows = [row for row in text.splitlines() if row.strip()]
    return rows[0] if rows else text


def _short(directory: Path, site: Path | None) -> str:
    """A folder, written from ``site-packages`` on when it is inside it."""
    if site is not None:
        try:
            return f"{site.name}/{directory.relative_to(site).as_posix()}"
        except ValueError:
            pass
    return str(directory)


def _paren(*parts: str | None) -> str:
    kept = [part for part in parts if part]
    return f" ({', '.join(kept)})" if kept else ""


def _lib_state(lib, site: Path | None = None) -> tuple[str, str]:
    """``(state, where)`` for one row of the library table."""
    late = None if lib.linked else "loaded on demand"
    visible = next((c for c in lib.copies if c.visible), None)
    if lib.resolvable:
        if visible is not None:
            return "ok", _short(visible.directory, site) + _paren(visible.where, late)
        return "ok", "the loader finds it" + _paren(late)
    if visible is not None:
        return "DOES NOT LOAD", _short(visible.directory, site) + _paren(visible.where, late)
    if lib.copies:
        copy = lib.copies[0]
        return "NOT VISIBLE", _short(copy.directory, site) + _paren(copy.where, copy.package, late)
    if lib.other_versions:
        others = sorted({c.path.name for c in lib.other_versions})
        return "NOT FOUND", f"only {', '.join(others[:3])} is here" + _paren(late)
    return "NOT FOUND", _paren(late).strip()


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


def render_finding(f: Finding, number: int | None = None) -> list[str]:
    word = {"error": "Problem", "warning": "Warning", "info": "Note"}.get(f.severity, "Note")
    head = f"{word} {number}: " if number is not None else f"{word}: "
    out = _wrap(head + f.title, "", hang=len(head))
    for line in f.detail:
        out += _wrap(line, "  ")
    numbered = len(f.steps) > 1
    for index, step in enumerate(f.steps, 1):
        out.append("")
        if numbered:
            out += _wrap(f"Fix, step {index}: {step.title}", "  ")
        else:
            out += _wrap("Fix" + (f": {step.title}" if step.title else ""), "  ")
        several = len(step.options) > 1
        if several:
            out += _wrap("Any one of these:", "  ")
        for letter, fix in zip("abcdefgh", step.options, strict=False):
            mark = f"{letter}) " if several else ""
            out += _wrap(mark + fix.title, "    ", hang=len(mark))
            pad = "    " + " " * len(mark)
            for command in fix.commands:
                out.append(f"{pad}    {command}")
            if fix.note:
                out += _wrap(fix.note, pad)
            if fix.checked:
                out += _wrap(fix.checked, pad)
    return out


def render_findings(r: Report) -> list[str]:
    out: list[str] = []
    for number, finding in enumerate(r.findings, 1):
        out.append("")
        out += render_finding(finding, number if len(r.findings) > 1 else None)
    return out


def verdict(r: Report) -> str:
    if r.log_only:
        return ""
    if r.probe is None:
        if r.errors:
            return "Result: problems found. No session was created (--no-session)."
        return "Result: no problem found. No session was created (--no-session)."
    if r.got_provider:
        if any(f.severity == "warning" for f in r.findings):
            return f"Result: {r.provider} is in use, with warnings."
        return f"Result: {r.provider} is in use."
    got = ", ".join(r.probe.session_providers or []) or "no session"
    return f"Result: {r.provider} is NOT in use ({got})."


def render_report(r: Report, *, facts: bool = True) -> str:
    out: list[str] = []
    if facts and not r.log_only:
        out += render_facts(r)
    out += render_findings(r)
    if r.log_only and not r.findings:
        out.append("")
        out.append("ortdoctor did not recognise an ONNX Runtime provider failure in this text.")
    last = verdict(r)
    if last:
        out += ["", last]
    while out and not out[0]:
        out.pop(0)
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def to_dict(r: Report) -> dict[str, Any]:
    """A JSON-ready summary. Environment variables are left out on purpose."""
    probe = r.probe
    return _plain(
        {
            "ok": r.ok,
            "provider": r.provider,
            "model": r.model,
            "log_only": r.log_only,
            "python": None
            if r.log_only  # explain examines text: no interpreter or machine was observed
            else {
                "executable": r.env.python,
                "version": r.env.version,
                "system": r.env.system,
                "machine": r.env.machine,
                "in_container": r.env.in_container,
            },
            "distributions": [
                {
                    "name": d.name,
                    "version": d.version,
                    "location": d.location,
                    "gpu": d.is_gpu,
                    "missing_files": d.missing_files,
                }
                for d in r.dists
            ],
            "on_disk": {
                "package_dir": r.on_disk.package_dir,
                "owner": r.on_disk.owner,
                "owner_evidence": r.on_disk.owner_evidence,
                "provider_libraries": {k: v.name for k, v in r.on_disk.provider_libs.items()},
            },
            "version": r.version,
            "build": {
                "cuda_major": r.build.cuda_major,
                "cuda_source": r.build.cuda_source,
                "cudnn_major": r.build.cudnn_major,
                "cudnn_source": r.build.cudnn_source,
            },
            "session": None
            if probe is None
            else {
                "requested": probe.requested,
                "available_providers": probe.available_providers,
                "providers": probe.session_providers,
                "error": probe.session_error,
                "import_error": probe.import_error,
                "log": probe.log,
            },
            "libraries": [
                {
                    "name": lib.soname,
                    "kind": lib.kind,
                    "linked": lib.linked,
                    "resolvable": lib.resolvable,
                    "loader_error": lib.loader_error,
                    "copies": [
                        {
                            "path": c.path,
                            "where": c.where,
                            "visible": c.visible,
                            "package": c.package,
                        }
                        for c in lib.copies
                    ],
                }
                for lib in r.libs
            ],
            "driver": {
                "checked": r.driver.checked,
                "found": r.driver.found,
                "version": r.driver.version,
                "gpus": r.driver.gpus,
                "error": r.driver.error,
                "problem": r.driver.problem,
                "path": r.driver.path,
            },
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity,
                    "title": f.title,
                    "detail": f.detail,
                    "steps": [
                        {
                            "title": s.title,
                            "options": [
                                {
                                    "title": o.title,
                                    "commands": o.commands,
                                    "note": o.note,
                                    "checked": o.checked,
                                }
                                for o in s.options
                            ],
                        }
                        for s in f.steps
                    ],
                }
                for f in r.findings
            ],
        }
    )


def render_json(r: Report) -> str:
    return json.dumps(to_dict(r), indent=2) + "\n"
