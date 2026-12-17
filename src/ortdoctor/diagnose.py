"""Turn collected facts into problems, each with the fix that fits it.

Nothing here touches the machine. Every function takes a
:class:`~ortdoctor.report.Report` and returns text, so each rule can be
tested with facts built by hand.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
from pathlib import Path

from . import facts
from .collect import _is_under, hidden_dirs
from .dists import OrtDist, normalize
from .driver import DriverInfo
from .environment import Environment
from .libsearch import LibStatus
from .logparse import GpuFailure, parse_log, tail
from .probe import ProbeResult
from .report import CUDA, Finding, Fix, Report, Step

PIP_FOLDER_NOTE = (
    "pip installs NVIDIA's libraries into site-packages/nvidia. The dynamic loader looks in "
    "LD_LIBRARY_PATH, in the ldconfig cache and in the system library folders. That folder is "
    "in none of them."
)


def diagnose(r: Report) -> list[Finding]:
    """Fill ``r.findings`` and return it."""
    r.findings = _diagnose(r)
    return r.findings


def _diagnose(r: Report) -> list[Finding]:
    out: list[Finding] = []
    probe = r.probe
    active = r.active_dists

    nothing_installed = not r.dists and r.on_disk.package_dir is None
    if nothing_installed and (probe is None or probe.import_error):
        return [_no_onnxruntime(r)]

    broken = _broken_install(r)
    if broken is not None:
        out.append(broken)
    if len(active) >= 2:
        out.append(_several_wheels(r, active))
    shadowed = [d for d in r.dists if d not in active]
    if shadowed:
        out.append(_shadowed(r, shadowed))

    if r.got_provider:
        out.extend(_on_demand_libraries(r))
        return out
    if broken is not None and (probe is None or probe.session_providers is None):
        return out
    if probe is not None and probe.import_error:
        out.append(_import_failed(r))
        return out
    if _model_failed(r):
        out.append(_model_not_loaded(r))
        return out
    if r.provider != CUDA:
        out.append(_other_provider(r))
        return out

    if not r.binary_has_cuda:
        if not any(f.code == "two-wheels-cpu-on-disk" for f in out):
            out.append(_cpu_only_build(r))
        return out

    out.extend(_library_findings(r))
    out.extend(_gpu_failure_findings(r))
    out.extend(_windows_findings(r))
    out.extend(_driver_findings(r, out))
    if probe is not None and not any(f.severity == "error" for f in out):
        out.append(_unexplained(r))
    return out


def diagnose_log(text: str) -> Report:
    """Explain pasted log text. Nothing about this machine is examined."""
    env = Environment(
        python="python", version="", sys_path=[], prefix="", system="Linux", machine="x86_64"
    )
    r = Report(env=env, log_only=True)
    r.parsed = parse_log(text)
    out: list[Finding] = []

    for provider, available in r.parsed.not_available.items():
        if provider == CUDA:
            out.append(_cpu_only_build(r, available=available))
        else:
            out.append(
                Finding(
                    code="provider-not-in-build",
                    severity="error",
                    title=f"This ONNX Runtime build has no {provider}",
                    detail=[f"Providers in the build: {', '.join(available) or 'none'}."],
                )
            )
    if r.parsed.missing:
        majors = [facts.cuda_major_of(m.name) for m in r.parsed.missing]
        major = next((m for m in majors if m is not None), r.parsed.required_cuda)
        r.build.cuda_major, r.build.cuda_source = major, "the library name in the log"
        cudnn = next(
            (c for c in (facts.cudnn_major_of(m.name) for m in r.parsed.missing) if c is not None),
            r.parsed.required_cudnn,
        )
        r.build.cudnn_major, r.build.cudnn_source = cudnn, "the log"
        r.libs = [
            LibStatus(soname=m.name, kind=facts.library_kind(m.name), linked=True)
            for m in r.parsed.missing
            if "onnxruntime" not in m.name
        ]
        out.extend(_library_findings(r))
    elif r.parsed.required_cuda is not None:
        r.build.cuda_major, r.build.cuda_source = r.parsed.required_cuda, "the log"
    out.extend(_gpu_failure_findings(r))
    out.extend(_windows_findings(r))
    if r.parsed.missing_attribute:
        out.append(_broken_install(r, force=True))
    if not out and CUDA in r.parsed.failed_providers:
        out.append(_not_created(r))
    r.findings = [f for f in out if f is not None]
    return r


def _not_created(r: Report) -> Finding:
    """The log has the summary line only, without the line that names the cause."""
    need, cudnn = r.build.cuda_major, r.parsed.required_cudnn
    detail = ["ONNX Runtime said: Failed to create CUDAExecutionProvider."]
    if need is not None:
        detail.append(f"This build needs CUDA {need} and cuDNN {cudnn or '?'}.")
    detail.append(
        "This line is the summary. The cause is on the line before it in the same log, which "
        "starts with 'Failed to load library' and names the file the loader could not find. "
        "Give ortdoctor that line too, or run ortdoctor on the machine itself."
    )
    steps = []
    whole = [
        LibStatus(soname=name, kind=facts.library_kind(name), linked=False)
        for name in facts.expected_libraries(need, cudnn)
    ]
    install = _install_fix(r, whole) if whole else None
    if install is not None:
        install.title = "If the CUDA libraries are not installed, install the set this build needs"
        steps.append(Step("Install", [install]))
        steps.append(Step("Make the libraries visible to the loader", _visibility_options(r, None)))
    return Finding(
        "cuda-provider-not-created",
        "error",
        "ONNX Runtime could not create the CUDA provider"
        + (f" (the build needs CUDA {need})" if need else ""),
        detail,
        steps,
    )


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _pip(env: Environment) -> str:
    """How to call pip for the examined interpreter.

    ``python -m pip`` is printed only when ``python`` on PATH is the examined
    interpreter itself. Everywhere else the command names the interpreter by
    its full path, so that it cannot change another installation.
    """
    if env.python in ("python", "python3"):
        return f"{env.python} -m pip"
    exe = env.python
    if not os.path.dirname(exe):
        exe = shutil.which(exe) or exe
    exe = os.path.abspath(exe)
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found and _same_interpreter(found, exe):
            return f"{name} -m pip"
    return f"{shlex.quote(exe)} -m pip"


def _same_interpreter(found: str, exe: str) -> bool:
    """True when two paths are the same Python in the same environment.

    The python of a virtual environment is a link to the base interpreter, so
    the link targets alone cannot tell the two apart: they must also be in one
    folder, as ``python`` and ``python3.12`` are inside any ``bin``.
    """
    found = os.path.abspath(found)
    if found == exe:
        return True
    if os.path.dirname(found) != os.path.dirname(exe):
        return False
    return os.path.realpath(found) == os.path.realpath(exe)


def _site(r: Report) -> Path | None:
    return r.on_disk.package_dir.parent if r.on_disk.package_dir is not None else None


def _names(items: list[str], limit: int = 6) -> str:
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f" and {len(items) - limit} more"


def _platform(r: Report) -> facts.Platform | None:
    """What pip sees on the examined machine. ``None`` for pasted log text."""
    version = facts.version_tuple(r.env.version)[:2]
    if r.log_only or len(version) < 2:
        return None
    return facts.Platform(
        system=r.env.system,
        arch=r.env.arch,
        python=(version[0], version[1]),
        implementation=r.env.implementation,
        free_threaded=r.env.free_threaded,
        libc=r.env.libc,
    )


def _wheel_rows(r: Report) -> list[facts.GpuWheels] | None:
    """The ``onnxruntime-gpu`` releases pip can install here. ``None``: not known."""
    platform = _platform(r)
    return None if platform is None else facts.gpu_wheels_for(platform)


def _pin(r: Report, cuda_major: int) -> str | None:
    """A pip requirement for wheels built for ``cuda_major`` that this machine can install."""
    rows = _wheel_rows(r)
    if rows is not None and not facts.wheels_cover_cuda(rows, cuda_major):
        return None
    return facts.pin_for_cuda(cuda_major)


def _no_wheel_note(r: Report, cuda_major: int) -> str | None:
    """Why no ONNX Runtime built for ``cuda_major`` is offered here, when none can be installed."""
    platform = _platform(r)
    if platform is None:
        return None
    rows = facts.gpu_wheels_for(platform)
    if not rows:
        return facts.no_gpu_wheel_reason(platform)
    if facts.wheels_cover_cuda(rows, cuda_major):
        return None
    return facts.describe_gpu_wheels(platform, rows, missing_cuda=cuda_major)


def _gpu_requirement(r: Report) -> tuple[str | None, str | None]:
    """Which ``onnxruntime-gpu`` to install, and the reason for the choice.

    The requirement is ``None`` when PyPI has no GPU wheel for this Python,
    system and CPU. The second item then says why.
    """
    platform = _platform(r)
    rows = facts.gpu_wheels_for(platform) if platform is not None else None
    if platform is not None and not rows:
        return None, facts.no_gpu_wheel_reason(platform)
    newest = 13 if rows is None else facts.newest_wheel_cuda(rows)
    branch = r.driver.branch
    torch_cuda = r.torch[1] if r.torch is not None and r.torch[1] in (11, 12) else None
    want = torch_cuda
    if want is None and branch is not None and branch < facts.MIN_DRIVER_BRANCH[13]:
        want = 12
    if want is not None and (rows is None or facts.wheels_cover_cuda(rows, want)):
        if torch_cuda is not None:
            return facts.pin_for_cuda(want), (
                f"torch {r.torch[0]} is built for CUDA {want} and brings those libraries, "
                f"so this picks ONNX Runtime releases built for CUDA {want}."
            )
        return facts.pin_for_cuda(12), (
            f"The driver here is {r.driver.version}. ONNX Runtime 1.27 and later are built for "
            f"CUDA 13, which needs driver {facts.MIN_DRIVER_BRANCH[13]} or newer, so this picks "
            "the releases built for CUDA 12."
        )
    if want is None and (rows is None or (newest == 13 and facts.wheels_cover_cuda(rows, 12))):
        return "onnxruntime-gpu", (
            "Releases from 1.27 on are built for CUDA 13 and need driver "
            f"{facts.MIN_DRIVER_BRANCH[13]} or newer. For CUDA 12 install "
            f'"{facts.pin_for_cuda(12)}" instead.'
        )
    # pip can only install what exists for this platform, so say what that is.
    missing = want
    if missing is None and newest in (12, 13):
        missing = 12 if newest == 13 else 13
    why = facts.describe_gpu_wheels(platform, rows, missing_cuda=missing)
    if torch_cuda is not None and newest is not None:
        why += (
            f" torch {r.torch[0]} is built for CUDA {torch_cuda}, so ONNX Runtime needs its "
            f"own CUDA {newest} libraries beside it."
        )
    minimum = facts.MIN_DRIVER_BRANCH.get(newest or 0)
    if branch is not None and minimum is not None and branch < minimum:
        why += f" The driver here is {r.driver.version}, so update it as well."
    return "onnxruntime-gpu", why


def _same_wheel_again(r: Report, dist: OrtDist) -> tuple[str | None, str | None]:
    """The pip requirement that fetches ``dist`` again.

    It is ``None`` when the wheel table says PyPI has no such wheel for this
    platform, as for a build from another index. The second item then says so.
    """
    platform = _platform(r)
    if (
        platform is not None
        and normalize(dist.name) == "onnxruntime-gpu"
        and facts.gpu_wheel_on_pypi(platform, dist.version) is False
    ):
        return None, (
            f"PyPI has no onnxruntime-gpu {dist.version} wheel for {platform.label}, so this "
            "copy did not come from PyPI and pip cannot fetch it from there again."
        )
    return f"{dist.name}=={dist.version}", None


def _with_extras(requirement: str) -> str:
    """``onnxruntime-gpu>=1.19`` as ``onnxruntime-gpu[cuda,cudnn]>=1.19``."""
    name, rest = requirement, ""
    for at, char in enumerate(requirement):
        if char in "=<>!~ ;":
            name, rest = requirement[:at], requirement[at:]
            break
    return f"{name}[cuda,cudnn]{rest}"


def _requirer_note(r: Report) -> str | None:
    required = [q for q in r.requirers if not q.optional]
    if not required:
        return None
    listed = _names([f"{q.name} {q.version}" for q in required])
    return (
        f"Installed packages that depend on the CPU wheel by name: {listed}. "
        "Installing or syncing them again can put it back."
    )


# --------------------------------------------------------------------------
# Installation problems
# --------------------------------------------------------------------------


def _no_onnxruntime(r: Report) -> Finding:
    detail = [f"No ONNX Runtime distribution is installed for {r.env.python}."]
    if r.probe is not None and r.probe.import_error:
        detail.append(f"Importing it fails: {r.probe.import_error}")
    detail.append(
        "If ONNX Runtime is in another environment, point ortdoctor at that interpreter: "
        "ortdoctor --python /path/to/python"
    )
    steps = []
    requirement, why = _gpu_requirement(r)
    if requirement is None and why and r.env.system != "Darwin":
        detail.append(why)
    if requirement is not None:
        steps = [
            Step(
                "",
                [
                    Fix(
                        "Install the GPU build",
                        [f"{_pip(r.env)} install {shlex.quote(requirement)}"],
                        why,
                    )
                ],
            )
        ]
    return Finding("no-onnxruntime", "error", "ONNX Runtime is not installed here", detail, steps)


def _broken_install(r: Report, force: bool = False) -> Finding | None:
    damaged = [d for d in r.dists if d.missing_files]
    leftover = r.on_disk.package_dir is not None and not r.on_disk.has_init
    attribute = r.parsed.missing_attribute
    if not (damaged or leftover or attribute or force):
        return None
    detail = []
    for d in damaged:
        detail.append(
            f"{d.label} is registered, but its files are gone: {_names(d.missing_files, 3)}."
        )
    if leftover and not damaged:
        detail.append(f"{r.on_disk.package_dir} exists but has no __init__.py.")
    if attribute:
        detail.append(
            f"Python reports: module 'onnxruntime' has no attribute '{attribute}'. An empty "
            "onnxruntime folder imports as a namespace package with nothing in it."
        )
    detail.append(
        "This is what uninstalling one of two ONNX Runtime wheels leaves behind. Both wheels own "
        "the same files, so removing one deletes the files of the other."
    )
    target = r.gpu_dist or (damaged[0] if damaged else None)
    if target is not None:
        requirement, why = _same_wheel_again(r, target)
        instead = "Install it again from where it came from."
    else:
        requirement, why = _gpu_requirement(r)
        instead = "The other package is onnxruntime, which has no CUDA provider."
    if requirement is None:
        fix = Fix(
            "Install an ONNX Runtime wheel again, so its files are written",
            note=f"{why} So ortdoctor prints no command for the GPU package. {instead}",
        )
    else:
        fix = Fix(
            "Reinstall the wheel you want, so its files are written again",
            [f"{_pip(r.env)} install --force-reinstall --no-deps {shlex.quote(requirement)}"],
            None if target is not None else why,
        )
    steps = [Step("", [fix])]
    return Finding(
        "broken-install", "error", "The ONNX Runtime installation is incomplete", detail, steps
    )


def _several_wheels(r: Report, active: list[OrtDist]) -> Finding:
    gpu = [d for d in active if d.is_gpu]
    cpu = [d for d in active if not d.is_gpu]
    labels = " and ".join(d.label for d in active)
    site = _site(r) or active[0].location
    owner = next((d for d in active if d.name == r.on_disk.owner), None)
    available = r.probe.available_providers if r.probe is not None else None
    detail = [
        f"{labels} are both installed into {site}/onnxruntime.",
        "They are separate pip distributions that write the same files, and the last one "
        "installed wins.",
    ]
    if r.on_disk.owner_evidence:
        detail.append(f"On disk now: {r.on_disk.owner_evidence}.")
    uninstall = f"{_pip(r.env)} uninstall -y {' '.join(d.name for d in active)}"

    if not (gpu and cpu):
        # With a wheel among them that pip cannot fetch, no uninstall line is printed.
        unavailable = [why for d in active for _, why in [_same_wheel_again(r, d)] if why]
        if unavailable:
            fix = Fix(
                "Keep one of them: remove them all, then install that one from where it came from",
                note=f"{unavailable[0]} So ortdoctor prints no command.",
            )
        else:
            fix = Fix(
                "Keep one of them",
                [uninstall, f"{_pip(r.env)} install <the one you want>"],
            )
        steps = [Step("", [fix])]
        return Finding(
            "several-wheels",
            "warning",
            "Several ONNX Runtime wheels share one folder",
            detail,
            steps,
        )

    keep = r.gpu_dist or gpu[0]
    requirement, why = _same_wheel_again(r, keep)
    if requirement is None:
        # Uninstalling both with no way to get the GPU wheel back would leave nothing.
        options = [
            Fix(
                "Remove both, then install the GPU wheel alone, from where it came from",
                note=f"{why} So ortdoctor prints no command. Uninstalling only the CPU wheel "
                "is not enough: it deletes the shared files and leaves the GPU wheel broken.",
            )
        ]
    else:
        wanted = shlex.quote(requirement)
        options = [
            Fix(
                "Remove both, then install the GPU wheel alone",
                [uninstall, f"{_pip(r.env)} install {wanted}"],
                "Uninstalling only the CPU wheel is not enough: it deletes the shared files "
                "and leaves the GPU wheel broken.",
            ),
            Fix(
                "Or, when something else needs the CPU wheel to stay registered, write the "
                "GPU files over it as the last install step",
                [f"{_pip(r.env)} install --force-reinstall --no-deps {wanted}"],
                _requirer_note(r),
            ),
        ]
    steps = [Step("", options)]

    cpu_on_disk = (owner is not None and not owner.is_gpu) or (
        owner is None and available is not None and CUDA not in available
    )
    gpu_on_disk = owner is not None and owner.is_gpu
    if cpu_on_disk:
        if available is not None:
            detail.append(f"Providers in the build that loads: {', '.join(available)}.")
        if "cuda" in r.on_disk.provider_libs:
            detail.append(
                f"{r.on_disk.provider_libs['cuda'].name} is still there from the GPU wheel, but "
                "the CPU build of the Python extension never loads it. No error is raised: "
                "at most ONNX Runtime warns that the provider is not available, and sessions "
                "are created on the CPU."
            )
        return Finding(
            "two-wheels-cpu-on-disk",
            "error",
            f"The CPU wheel has overwritten the GPU wheel ({labels})",
            detail,
            steps,
        )
    if gpu_on_disk:
        detail.append(
            "The GPU files are the ones on disk, so this works today. The next install of the "
            "CPU wheel switches every session to the CPU without an error."
        )
        note = _requirer_note(r)
        if note:
            detail.append(note)
        return Finding(
            "two-wheels-gpu-on-disk",
            "warning",
            f"Two ONNX Runtime wheels share one folder ({labels})",
            detail,
            steps,
        )
    detail.append("The files on disk match neither wheel's file list, so the folder is a mixture.")
    return Finding(
        "two-wheels-mixed",
        "error",
        f"Two ONNX Runtime wheels are mixed in one folder ({labels})",
        detail,
        steps,
    )


def _shadowed(r: Report, shadowed: list[OrtDist]) -> Finding:
    site = _site(r)
    detail = [f"Python imports ONNX Runtime from {site}."]
    detail += [
        f"{d.label} in {d.location} comes later on the import path and is ignored."
        for d in shadowed
    ]
    return Finding(
        "shadowed-install",
        "warning",
        "Another ONNX Runtime installation is shadowed",
        detail,
    )


def _import_failed(r: Report) -> Finding:
    detail = [f"import onnxruntime fails: {r.probe.import_error}"]
    detail += [f"  {line}" for line in r.parsed.key_lines]
    return Finding("import-failed", "error", "ONNX Runtime cannot be imported", detail)


def _model_failed(r: Report) -> bool:
    """The user's own model could not be loaded, for a reason that is not a provider."""
    probe = r.probe
    if probe is None or r.model is None or not probe.session_error:
        return False
    return probe.session_providers is None and not r.parsed.recognised


def _model_not_loaded(r: Report) -> Finding:
    detail = [f"ONNX Runtime said: {' '.join(r.probe.session_error.split())}"]
    detail.append(
        "No session was created, so no provider was chosen. The message above does not name "
        "a provider or a library, so the cause is most likely the model file itself."
    )
    return Finding("model-not-loaded", "error", f"ONNX Runtime could not load {r.model}", detail)


def _other_provider(r: Report) -> Finding:
    available = r.probe.available_providers if r.probe is not None else None
    detail = []
    if available is not None:
        detail.append(f"Providers in this build: {', '.join(available)}.")
    detail += [f"ONNX Runtime said: {line}" for line in r.parsed.key_lines]
    detail.append(
        "ortdoctor explains CUDA failures. For other providers it reports the facts only."
    )
    return Finding("provider-not-in-use", "error", f"{r.provider} is not in use", detail)


def _cpu_only_build(r: Report, available: list[str] | None = None) -> Finding:
    if available is None and r.probe is not None:
        available = r.probe.available_providers
    active = r.active_dists
    installed = _names([d.label for d in active]) if active else None
    detail = []
    if installed:
        detail.append(f"Installed: {installed}. It has no CUDA provider.")
    if available is not None:
        detail.append(f"Providers in this build: {', '.join(available) or 'none'}.")
    detail.append(
        "Asking for CUDAExecutionProvider on such a build gives a warning at most, and the "
        "session is created on the CPU."
    )

    if r.env.system == "Darwin" and not r.log_only:
        detail.append(
            "There is no CUDA build of ONNX Runtime for macOS. On Apple hardware the GPU "
            "provider is CoreMLExecutionProvider"
            + (", which this build has." if "CoreMLExecutionProvider" in (available or []) else ".")
        )
        return Finding(
            "cpu-only-build", "error", "This ONNX Runtime build has no CUDA provider", detail
        )

    if not r.log_only and r.driver.checked and not r.driver.found:
        detail.append(
            "nvidia-smi was not found here either. The GPU wheel also needs an NVIDIA driver "
            "that this process can see (in Docker: docker run --gpus all)."
        )
    elif not r.log_only and r.driver.found and r.driver.error:
        detail.append(_smi_problem(r.driver) + " The GPU wheel needs a working driver as well.")
    requirement, why = _gpu_requirement(r)
    if requirement is None:
        # Nothing could take the CPU wheel's place, so no uninstall line is printed.
        detail.append(f"{why} So there is no GPU wheel to put in its place here.")
        detail.append(
            "Keep the installed wheel until that changes. Uninstalling it would leave this "
            "environment without ONNX Runtime."
        )
        return Finding(
            "cpu-only-build", "error", "This ONNX Runtime build has no CUDA provider", detail
        )
    pip = _pip(r.env)
    names = " ".join(d.name for d in active) or "onnxruntime"
    notes = [why] if why else []
    requirer = _requirer_note(r)
    if requirer:
        notes.append(requirer)
    if r.log_only:
        detail.append(
            "Either only the CPU wheel is installed, or the CPU wheel was installed over "
            "onnxruntime-gpu. Run ortdoctor on that machine to see which."
        )
    steps = [
        Step(
            "",
            [
                Fix(
                    "Replace it with the GPU wheel. Do not install the two side by side",
                    [f"{pip} uninstall -y {names}", f"{pip} install {shlex.quote(requirement)}"],
                    " ".join(notes) or None,
                )
            ],
        )
    ]
    return Finding(
        "cpu-only-build", "error", "This ONNX Runtime build has no CUDA provider", detail, steps
    )


# --------------------------------------------------------------------------
# Libraries
# --------------------------------------------------------------------------


def _library_findings(r: Report) -> list[Finding]:
    named = {m.name for m in r.parsed.missing}
    unresolved = [lib for lib in r.libs if not lib.resolvable or lib.soname in named]
    out: list[Finding] = []
    cuda = [lib for lib in unresolved if lib.kind in ("cuda", "cudnn")]
    if cuda:
        out.append(_cuda_libraries(r, cuda, named))
    driver = [lib for lib in unresolved if lib.kind == "driver"]
    if driver:
        out.append(_driver_library(r, driver))
    for lib in unresolved:
        if lib.kind in ("system", "tensorrt"):
            out.append(_system_library(r, lib))
    return out


def _on_demand_libraries(r: Report) -> list[Finding]:
    """The session works, but a library that is loaded later is not visible."""
    late = [lib for lib in r.libs if lib.kind in ("cuda", "cudnn") and not lib.resolvable]
    if not late:
        return []
    finding = _cuda_libraries(r, late, set())
    finding.severity = "warning"
    finding.code = "on-demand-library-not-visible"
    names = _names([x.soname for x in late])
    finding.title = f"Not visible to the loader, and loaded only when needed: {names}"
    finding.detail.insert(
        0,
        "The session test passed, because the provider library does not link these. ONNX "
        "Runtime's preload_dlls() loads them, so a model that needs one can still fail. "
        "ortdoctor check <model.onnx> --require cuda tests your own model.",
    )
    return [finding]


def _cuda_libraries(r: Report, libs: list[LibStatus], named: set[str]) -> Finding:
    site = _site(r)
    need = r.build.cuda_major
    hidden = [lib for lib in libs if lib.copies and not lib.visible]
    absent = [lib for lib in libs if not lib.copies]
    severity = "error" if any(lib.linked or lib.soname in named for lib in libs) else "warning"

    found_majors = sorted(
        {
            major
            for lib in absent
            for copy in lib.other_versions
            if (major := facts.cuda_major_of(copy.path.name)) is not None and major != need
        }
    )
    detail: list[str] = []
    first = next((m.name for m in r.parsed.missing if m.name in {x.soname for x in libs}), None)
    if first:
        detail.append(f"The log names {first} as the library that could not be opened.")
    for lib in libs:
        if lib.loader_error and lib.visible:
            detail.append(
                f"{lib.soname} is on the loader's path but does not load: {lib.loader_error}"
            )

    if r.log_only:
        return _cuda_libraries_from_log(r, libs, detail)

    if found_majors and need is not None:
        return _cuda_mismatch(r, libs, absent, hidden, found_majors, detail, severity)

    if hidden:
        detail.extend(_where_hidden(hidden, site))
        if any(_is_pip_copy(lib, site) for lib in hidden):
            detail.append(PIP_FOLDER_NOTE)
    if absent:
        detail.append(f"No copy on this machine: {_names([lib.soname for lib in absent])}.")
        cudnn_found = sorted(
            {
                major
                for lib in absent
                if lib.kind == "cudnn"
                for copy in lib.other_versions
                if (major := facts.cudnn_major_of(copy.path.name)) is not None
            }
        )
        if cudnn_found:
            detail.append(
                f"cuDNN {_names([str(m) for m in cudnn_found])} is installed, but this build "
                f"needs cuDNN {r.build.cudnn_major}. The two are not interchangeable."
            )

    steps: list[Step] = []
    if absent:
        install = _install_fix(r, absent)
        if install is not None:
            steps.append(Step("Install the missing libraries", [install]))
    dirs = hidden_dirs(hidden, site) if hidden else []
    if hidden or absent:
        options = _visibility_options(
            r, dirs if not absent else None, extra_dirs=dirs if absent else []
        )
        steps.append(Step("Make the libraries visible to the loader", options))

    wanted = f"CUDA {need} " if need else "CUDA "
    if absent and not hidden:
        title = f"The {wanted}libraries this build needs are not installed"
    elif hidden and not absent:
        title = f"The {wanted}libraries are installed, but the loader cannot see them"
    elif not hidden and not absent:
        title = f"{_names([lib.soname for lib in libs])} cannot be loaded"
    else:
        hidden_part = "1 is" if len(hidden) == 1 else f"{len(hidden)} are"
        title = (
            f"{len(absent)} of the {wanted}libraries are not installed, and {hidden_part} "
            "where the loader cannot see them"
        )
    return Finding("cuda-libraries-not-loadable", severity, title, detail, steps)


def _where_hidden(hidden: list[LibStatus], site: Path | None) -> list[str]:
    """Where the hidden libraries are, one line per place."""
    by_pip: list[str] = []
    elsewhere: dict[tuple[Path, str], list[str]] = {}
    for lib in hidden:
        copy = lib.hidden_copies[0] if lib.hidden_copies else lib.copies[0]
        if site is not None and _is_under(copy.path, site / "nvidia"):
            by_pip.append(lib.soname)
        else:
            elsewhere.setdefault((copy.directory, copy.where), []).append(lib.soname)
    out = []
    if by_pip:
        out.append(f"Installed by pip under {site}/nvidia: {_names(by_pip, 8)}.")
    for (directory, where), names in elsewhere.items():
        out.append(f"In {directory} ({where}): {_names(names, 8)}.")
    return out


def _is_pip_copy(lib: LibStatus, site: Path | None) -> bool:
    return any(
        "site-packages" in str(c.path) or "dist-packages" in str(c.path) for c in lib.copies
    ) or (site is not None and any(_is_under(c.path, site) for c in lib.copies))


def _cuda_libraries_from_log(r: Report, libs: list[LibStatus], detail: list[str]) -> Finding:
    need = r.build.cuda_major
    for lib in libs:
        package = facts.pip_library(lib.soname, need)
        if package is not None:
            detail.append(f"{lib.soname} comes from the pip package {package.package}.")
        elif lib.kind == "cudnn":
            detail.append(
                f"{lib.soname} is cuDNN {facts.cudnn_major_of(lib.soname)}. Its pip package is "
                "nvidia-cudnn-cu12 for a CUDA 12 build of ONNX Runtime and nvidia-cudnn-cu13 for "
                "a CUDA 13 build."
            )
    detail.append(
        "The loader could not find it. Either the package is not installed, or it is installed "
        "under site-packages/nvidia, where the loader does not look."
    )
    detail.append(
        "The loader stops at the first library it cannot find, so the others this build needs "
        "may be missing as well."
    )
    steps = []
    whole = [
        LibStatus(soname=name, kind=facts.library_kind(name), linked=False)
        for name in facts.expected_libraries(need, r.build.cudnn_major)
    ]
    install = _install_fix(r, whole or libs)
    if install is not None:
        install.title = "If the packages are not installed, install the set this build needs"
        install.note = (
            'From ONNX Runtime 1.21 on, pip install "onnxruntime-gpu[cuda,cudnn]" names the same '
            "set. In 1.27.0 the cuda extra names placeholder packages and cannot be installed."
        )
        steps.append(Step("Install", [install]))
    steps.append(Step("Make the libraries visible to the loader", _visibility_options(r, None)))
    wanted = f" (CUDA {need})" if need else ""
    title = f"The loader could not find {_names([lib.soname for lib in libs])}{wanted}"
    finding = Finding("cuda-libraries-not-loadable", "error", title, detail, steps)
    finding.detail.append(
        "Run ortdoctor on the machine that printed this to get the real folders and to see "
        "which of the two cases it is."
    )
    return finding


def _cuda_mismatch(
    r: Report,
    libs: list[LibStatus],
    absent: list[LibStatus],
    hidden: list[LibStatus],
    found_majors: list[int],
    detail: list[str],
    severity: str,
) -> Finding:
    need = r.build.cuda_major
    have = found_majors[-1]
    dist = r.gpu_dist
    label = dist.label if dist is not None else f"ONNX Runtime {r.version or ''}".strip()
    detail.append(f"{label} is built for CUDA {need} ({r.build.cuda_source}).")
    places: list[Path] = []
    for lib in absent:
        for copy in lib.other_versions:
            if facts.cuda_major_of(copy.path.name) == have and copy.directory not in places:
                places.append(copy.directory)
    site = _site(r)
    if site is not None and places and all(_is_under(d, site / "nvidia") for d in places):
        detail.append(f"The CUDA {have} libraries here were installed by pip under {site}/nvidia.")
    elif places:
        detail.append(
            f"The CUDA {have} libraries here are in {_names([str(d) for d in places], 3)}."
        )
    if r.torch is not None and r.torch[1] == have:
        detail.append(f"torch {r.torch[0]} is built for CUDA {have} and brought those libraries.")
    detail.append(
        f"A CUDA {need} build cannot use CUDA {have} libraries: the file names differ "
        f"(libcublasLt.so.{need} against libcublasLt.so.{have}), so the loader finds nothing."
    )

    pip = _pip(r.env)
    options: list[Fix] = []
    pin = _pin(r, have)
    no_wheel = _no_wheel_note(r, have)
    if pin is None and no_wheel:
        detail.append(no_wheel)
    if pin is not None:
        note = None
        last = facts.LAST_PYPI_MINOR_FOR_CUDA.get(have)
        if last is not None:
            note = (
                f"{last[0]}.{last[1]} is the last release line whose PyPI wheel is built for "
                f"CUDA {have}."
            )
            if have in facts.CUDA_FEEDS and have == 12:
                note += (
                    " ONNX Runtime also publishes CUDA 12 builds of newer versions on a separate "
                    f"package feed ({facts.CUDA_FEEDS[12]}). ortdoctor has not tested installing "
                    "from it."
                )
        options.append(
            Fix(
                f"Use an ONNX Runtime built for CUDA {have}, which is what is installed here",
                [f"{pip} install {shlex.quote(pin)}"],
                note,
            )
        )
    install = _install_fix(r, absent)
    branch = r.driver.branch
    minimum = facts.MIN_DRIVER_BRANCH.get(need or 0)
    driver_blocks = branch is not None and minimum is not None and branch < minimum
    if install is not None and not driver_blocks:
        note = (
            f"The CUDA {need} libraries install beside the CUDA {have} ones. pip puts them in "
            "site-packages/nvidia, which the loader does not search, so afterwards "
        )
        if r.has_preload:
            note += "call onnxruntime.preload_dlls() before the first session, or "
        note += "run ortdoctor again for the path fix."
        if minimum is not None and branch is None:
            note += f" CUDA {need} needs NVIDIA driver {minimum} or newer."
        if need == 13:
            note += f" CUDA 13 does not support {facts.CUDA13_DROPPED_GPUS} GPUs."
        lead = "Or add" if options else "Add"
        options.append(Fix(f"{lead} the CUDA {need} libraries", install.commands, note))
    elif driver_blocks:
        detail.append(
            f"The driver here is {r.driver.version}. CUDA {need} needs {minimum} or newer, so "
            f"installing the CUDA {need} libraries would not be enough."
        )
        if not options:
            options.append(
                Fix(
                    f"Update the NVIDIA driver to {minimum} or newer, then run ortdoctor again "
                    f"for the CUDA {need} libraries"
                )
            )
    title = f"This build needs CUDA {need}, and the CUDA libraries here are CUDA {have}"
    steps = [Step("", options)] if options else []
    return Finding("cuda-version-mismatch", severity, title, detail, steps)


def _install_fix(r: Report, libs: list[LibStatus]) -> Fix | None:
    pip = _pip(r.env)
    dist = r.gpu_dist
    again = _same_wheel_again(r, dist)[0] if dist is not None else None
    if again is not None and {"cuda", "cudnn"} <= dist.extras.keys():
        wanted = dist.extras["cuda"] + dist.extras["cudnn"]
        if not any(facts.is_placeholder_requirement(req) for req in wanted):
            return Fix(
                "Install the NVIDIA packages this wheel names in its own extras",
                [f'{pip} install "{_with_extras(again)}"'],
                f"That adds: {', '.join(wanted)}.",
            )
    requirements: list[str] = []
    for lib in libs:
        package = facts.pip_library(lib.soname, r.build.cuda_major)
        if package is not None and package.requirement not in requirements:
            requirements.append(package.requirement)
    if not requirements:
        return None
    note = None
    if dist is not None and "cuda" in dist.extras:
        note = (
            f"The cuda extra of {dist.label} names packages that are placeholders on PyPI, so "
            "the real package names are listed here."
        )
    return Fix(
        "Install the NVIDIA packages that ship them",
        [f"{pip} install " + " ".join(shlex.quote(req) for req in requirements)],
        note,
    )


def _visibility_options(
    r: Report, dirs: list[Path] | None, extra_dirs: list[Path] | None = None
) -> list[Fix]:
    """Ways to let the loader find libraries.

    ``dirs`` is the exact list of folders when every library is already on
    disk. ``None`` means some will be installed by pip first, so the folders
    are given as ``<site-packages>/nvidia/*/lib``.
    """
    site = _site(r)
    preamble: list[str] = []
    if site is not None:
        pattern = f"{shlex.quote(str(site))}/nvidia/*/lib"
    else:
        preamble = [
            "SITE=$(python -c \"import sysconfig; print(sysconfig.get_paths()['purelib'])\")"
        ]
        pattern = '"$SITE"/nvidia/*/lib'

    outside: list[Path] = []
    for d in [*(dirs or []), *(extra_dirs or [])]:
        beside = site is not None and _is_under(d, site / "nvidia")
        if not beside and d not in outside:
            outside.append(d)
    use_glob = dirs is None or not outside

    preload: Fix | None = None
    cuda_ok = r.build.cuda_major is None or r.build.cuda_major >= 12
    if (r.log_only or r.has_preload) and cuda_ok and not outside:
        note = "It loads them straight from site-packages/nvidia, so nothing else has to change."
        if r.log_only:
            note = "ONNX Runtime 1.21 or newer. " + note
        if r.torch is not None and r.torch[1] == r.build.cuda_major:
            note += (
                f" Importing torch before creating the session also loads them, because torch "
                f"{r.torch[0]} uses the same CUDA {r.torch[1]} libraries (ONNX Runtime "
                "documentation, 'Compatibility with PyTorch')."
            )
        preload = Fix(
            "In Python, call preload_dlls() once before the first InferenceSession",
            ["import onnxruntime", "onnxruntime.preload_dlls()"],
            note,
            _checked(r, r.preload_probe) if dirs is not None else None,
        )

    tail_ = "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if use_glob:
        joined = f"$(ls -d {pattern} | paste -sd: -)"
        if outside:
            joined = ":".join([joined, *(str(d) for d in outside)])
        export = [*preamble, f'export LD_LIBRARY_PATH="{joined}{tail_}"']
        conf = [
            *preamble,
            f"ls -d {pattern} > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig",
        ]
        if outside:
            listed = " ".join(shlex.quote(str(d)) for d in outside)
            conf = [
                *preamble,
                f"{{ ls -d {pattern}; printf '%s\\n' {listed}; }}"
                " > /etc/ld.so.conf.d/nvidia-pip.conf"
                " && ldconfig",
            ]
    else:
        folders = [str(d) for d in dirs or []]
        export = [f'export LD_LIBRARY_PATH="{":".join(folders)}{tail_}"']
        listed = " ".join(shlex.quote(f) for f in folders)
        conf = [f"printf '%s\\n' {listed} > /etc/ld.so.conf.d/cuda-libs.conf && ldconfig"]

    env_fix = Fix(
        "In the shell, set LD_LIBRARY_PATH before Python starts",
        export,
        "The loader reads it when the process starts. Changing os.environ inside Python is too "
        "late.",
        _checked(r, r.path_probe) if dirs is not None else None,
    )
    conf_fix = Fix(
        "As root, add the folders to the loader cache",
        conf,
        "This fixes every process on the machine with no code or environment change. In a "
        "Dockerfile, put RUN in front and place the line after the pip install step.",
    )
    if r.log_only:
        conf_fix.note += " Do this only where root owns those folders."
        return [fix for fix in (preload, env_fix, conf_fix) if fix is not None]

    # The loader cache serves every program, root's included. A folder that an
    # ordinary account can change must not get there without a warning.
    if use_glob:
        nvidia = site / "nvidia" if site is not None else None
        if nvidia is not None and nvidia.is_dir():
            folders_ = sorted(nvidia.glob("*/lib")) or [nvidia]
        else:
            folders_ = [site] if site is not None else []
        folders_ += outside
    else:
        folders_ = list(dirs or [])
    if not folders_:
        conf_fix.note += " Do this only where root owns those folders."
        return [fix for fix in (preload, env_fix, conf_fix) if fix is not None]
    risk = _loader_cache_risk(folders_)
    if risk is not None:
        conf_fix.title = (
            "As root, add the folders to the loader cache. Only on a machine that is yours alone"
        )
        conf_fix.note = (
            f"Warning: {risk} This line puts the folders on the library path of every program "
            "on the machine, root's programs included, so that account could choose the "
            "libraries they load. On a shared machine use one of the other options."
        )
        return [fix for fix in (preload, env_fix, conf_fix) if fix is not None]
    ordered = [conf_fix, preload, env_fix] if r.env.in_container else [preload, env_fix, conf_fix]
    return [fix for fix in ordered if fix is not None]


def _path_stat(path: Path) -> tuple[int, int] | None:
    """Owner and mode of what ``path`` leads to, or ``None`` when it cannot be read."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_uid, status.st_mode


def _not_only_roots(path: Path) -> str | None:
    """Who else than root can change ``path``, as a sentence. ``None``: nobody."""
    status = _path_stat(path)
    if status is None:
        return None
    uid, mode = status
    if uid != 0:
        return f"{path} belongs to {_user_name(uid)}, not to root."
    if mode & (stat.S_IWGRP | stat.S_IWOTH):
        who = "everyone" if mode & stat.S_IWOTH else "its group"
        return f"{path} can be written by {who} ({stat.filemode(mode)}), not by root alone."
    return None


def _folders_read(path: str) -> list[Path]:
    """Every folder the kernel reads to open ``path``, and what it opens at the end.

    A link is followed the way the kernel does it, one name at a time, so the
    folder a link is in and the folders its target goes through are all
    there. The walk stops at the first name that does not exist.
    """
    out = [Path(os.sep)]
    full = os.path.join(os.getcwd(), path)
    names = [name for name in reversed(full.split(os.sep)) if name]
    here = os.sep
    links = 0
    while names:
        name = names.pop()
        if name == ".":
            continue
        if name == "..":
            here = os.path.dirname(here)
            continue
        step = os.path.join(here, name)
        try:
            target = os.readlink(step) if os.path.islink(step) else None
        except OSError:
            break
        if target is not None:
            links += 1
            if links > 40:  # the kernel gives up on a loop of links as well
                break
            if os.path.isabs(target):
                here = os.sep
            names += [part for part in reversed(target.split(os.sep)) if part]
            continue
        if not os.path.lexists(step):
            break
        here = step
        out.append(Path(here))
    return out


def _loader_cache_risk(folders: list[Path]) -> str | None:
    """Why ``folders`` are not safe in the loader cache, or ``None`` when they are.

    Whoever can write a folder on the way to a library can swap the library.
    So every folder from ``/`` down has to be root's alone, and so does each
    file in the folders themselves. A library that is a link is held to the
    same rule along the whole way to its target.
    """
    seen: set[Path] = set()

    def first_risk(paths: list[Path]) -> str | None:
        for path in paths:
            if path in seen:
                continue
            seen.add(path)
            risk = _not_only_roots(path)
            if risk is not None:
                return risk
        return None

    for folder in folders:
        lexical = Path(os.path.abspath(folder))
        risk = first_risk([*reversed(lexical.parents), lexical, *_folders_read(str(folder))])
        if risk is not None:
            return risk
        try:
            entries = sorted(Path(folder).iterdir())
        except OSError:
            entries = []
        for entry in entries:
            risk = first_risk([entry, *_folders_read(str(entry))])
            if risk is not None:
                return risk
    return None


def _user_name(uid: int) -> str:
    try:
        import pwd

        return f"the account {pwd.getpwuid(uid).pw_name}"
    except (ImportError, KeyError):
        return f"user id {uid}"


def _checked(r: Report, probe: ProbeResult | None) -> str | None:
    """What a verification run showed, in one sentence."""
    if probe is None:
        return None
    if probe.got(CUDA):
        return "Tried here: with this, the session gets CUDAExecutionProvider."
    after = parse_log(probe.text)
    before = {m.name for m in r.parsed.missing}
    still = [m.name for m in after.missing if m.name in before]
    if still:
        return f"Tried here: it did not help. {still[0]} is still not found."
    if after.key_lines:
        return (
            "Tried here: the library error is gone. ONNX Runtime now stops at the next problem: "
            f"{after.key_lines[0]}"
        )
    return "Tried here: the library error is gone, but the session still falls back to the CPU."


def _driver_library(r: Report, libs: list[LibStatus]) -> Finding:
    names = _names([lib.soname for lib in libs])
    detail = [
        f"{names} is part of the NVIDIA driver. No pip package provides it.",
    ]
    for lib in libs:
        for copy in lib.hidden_copies[:2]:
            detail.append(f"A copy is in {copy.directory}, which the loader does not search.")
    detail.append(_smi_line(r))
    options = []
    wsl = [c.directory for lib in libs for c in lib.hidden_copies if "wsl" in str(c.path)]
    if wsl:
        options.append(
            Fix(
                "On WSL, add the driver folder to the loader path",
                [f'export LD_LIBRARY_PATH="{wsl[0]}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"'],
            )
        )
    options.append(
        Fix(
            "In Docker, give the container the GPU",
            ["docker run --gpus all <image> ..."],
            "That needs the NVIDIA Container Toolkit on the host. It mounts the driver's "
            "libraries, libcuda.so.1 among them, into the container.",
        )
    )
    options.append(Fix("On a host without a driver, install the NVIDIA driver for your GPU"))
    return Finding(
        "driver-library-missing",
        "error",
        f"The NVIDIA driver library {names} is not visible",
        detail,
        [Step("", options)],
    )


def _system_library(r: Report, lib: LibStatus) -> Finding:
    detail = [f"{lib.soname} is not a CUDA or cuDNN library."]
    if lib.loader_error:
        detail.append(f"The loader said: {lib.loader_error}")
    steps = []
    hint = facts.SYSTEM_PACKAGE_HINTS.get(lib.soname)
    if hint:
        steps = [
            Step(
                "",
                [
                    Fix(
                        f"On Debian or Ubuntu it is in the package {hint}",
                        [f"apt-get install -y {hint}"],
                    )
                ],
            )
        ]
    elif lib.kind == "tensorrt":
        detail.append(
            "It belongs to TensorRT, which the TensorRT provider needs and the CUDA provider "
            "does not."
        )
    else:
        detail.append("Install the system package that provides it.")
    return Finding(
        "system-library-missing", "error", f"The loader cannot find {lib.soname}", detail, steps
    )


# --------------------------------------------------------------------------
# GPU and driver
# --------------------------------------------------------------------------


def _smi_line(r: Report) -> str:
    d = r.driver
    if r.log_only or not d.checked:
        return "Check that nvidia-smi runs in the same environment."
    if not d.found:
        return "nvidia-smi was not found here, so no NVIDIA driver is visible to this process."
    if d.error:
        return _smi_problem(d)
    gpus = f" ({_names(d.gpus, 2)})" if d.gpus else ""
    return f"nvidia-smi reports driver {d.version}{gpus}."


def _smi_problem(d: DriverInfo) -> str:
    """What went wrong when an nvidia-smi that is installed was run."""
    where = d.path or "nvidia-smi"
    if d.problem == "timeout":
        return (
            f"nvidia-smi is installed here ({where}) but gave {d.error}. A hung nvidia-smi "
            "usually means that the GPU or its driver is stuck, not that the driver is missing."
        )
    if d.problem == "cannot-run":
        return (
            f"nvidia-smi is installed here ({where}) but could not be started: {d.error}. So "
            "the driver version is not known."
        )
    return f"nvidia-smi fails here: {d.error}"


def _older_build_fix(r: Report, need: int | None) -> Fix | None:
    if need not in (12, 13):
        return None
    older = need - 1
    pin = _pin(r, older)
    if pin is None:
        return None
    return Fix(
        f"Or use an ONNX Runtime built for CUDA {older}",
        [f"{_pip(r.env)} install {shlex.quote(pin)}"],
        f"CUDA {older} needs driver {facts.MIN_DRIVER_BRANCH[older]} or newer.",
    )


def _gpu_failure_findings(r: Report) -> list[Finding]:
    out: list[Finding] = []
    seen = set()
    need = r.build.cuda_major
    for failure in r.parsed.gpu_failures:
        key = (failure.api, failure.code)
        if key in seen:
            continue
        seen.add(key)
        said = f"ONNX Runtime said: {failure.api} failure {failure.code}: {failure.message}"
        if failure.api == "CUDA" and failure.code == 100:
            out.append(_no_device(r, said))
        elif failure.api == "CUDA" and failure.code == 35:
            no_driver = not r.log_only and r.driver.checked and not r.driver.found
            out.append(_no_driver_at_all(r, said) if no_driver else _driver_too_old(r, said))
        elif "architectural feature absent" in failure.message:
            out.append(_gpu_unsupported(r, failure, said, need))
        else:
            out.append(
                Finding(
                    "cuda-start-failed",
                    "error",
                    f"The CUDA provider loaded, then failed in {failure.expr or failure.api}",
                    [said, _smi_line(r), f"Requirements: {facts.DOCS_CUDA_EP}#requirements"],
                )
            )
    return out


def _no_device(r: Report, said: str) -> Finding:
    detail = [said, "The CUDA libraries loaded. The driver then reported no usable GPU."]
    detail.append(_smi_line(r))
    options: list[Fix] = []
    visible = r.env.environ.get("CUDA_VISIBLE_DEVICES") if not r.log_only else None
    if visible is not None and visible.strip() in ("", "-1"):
        detail.append(f"CUDA_VISIBLE_DEVICES is set to {visible!r}, which hides every GPU.")
        options.append(Fix("Stop hiding the GPUs", ["unset CUDA_VISIBLE_DEVICES"]))
    options.append(
        Fix(
            "In Docker, give the container the GPU",
            ["docker run --gpus all <image> ..."],
            "That needs the NVIDIA Container Toolkit on the host.",
        )
    )
    return Finding(
        "no-cuda-device",
        "error",
        "No CUDA device is visible to this process",
        detail,
        [Step("", options)],
    )


def _no_driver_at_all(r: Report, said: str) -> Finding:
    """CUDA error 35 on a machine where nvidia-smi does not exist."""
    detail = [
        said,
        "nvidia-smi was not found here. CUDA reports this error when it cannot load the "
        "driver library libcuda.so.1 at all, not only when the driver is old.",
    ]
    options = [
        Fix(
            "In Docker, give the container the GPU",
            ["docker run --gpus all <image> ..."],
            "That needs the NVIDIA Container Toolkit on the host. It mounts the driver's "
            "libraries and nvidia-smi into the container.",
        ),
        Fix("On a host without a driver, install the NVIDIA driver for your GPU"),
    ]
    return Finding(
        "no-driver-visible",
        "error",
        "No NVIDIA driver is visible to this process",
        detail,
        [Step("", options)],
    )


def _driver_too_old(r: Report, said: str | None = None) -> Finding:
    need = r.build.cuda_major
    minimum = facts.MIN_DRIVER_BRANCH.get(need or 0)
    detail = [said] if said else []
    if r.driver.version:
        detail.append(f"The driver here is {r.driver.version}.")
    elif not r.log_only and r.driver.found and r.driver.error:
        detail.append(_smi_problem(r.driver))
    if minimum is not None:
        detail.append(
            f"This build uses CUDA {need}, which needs driver {minimum} or newer (NVIDIA CUDA "
            "release notes, table 3)."
        )
    if minimum is not None:
        options = [Fix(f"Update the NVIDIA driver to {minimum} or newer")]
    else:
        table = ", ".join(
            f"CUDA {major} needs {branch} or newer"
            for major, branch in sorted(facts.MIN_DRIVER_BRANCH.items())
        )
        detail.append(f"Minimum driver: {table} (NVIDIA CUDA release notes, table 3).")
        if said:
            detail.append(
                "CUDA reports the same error when it finds no driver at all, for example in a "
                "container started without --gpus all. Check that nvidia-smi runs there."
            )
        detail.append(
            "ONNX Runtime on PyPI is built for CUDA 12 from 1.19 to 1.26 and for CUDA 13 from "
            "1.27 on."
        )
        options = [Fix("Update the NVIDIA driver")]
        pin = _pin(r, 12)
        if pin is not None:
            options.append(
                Fix(
                    "Or use an ONNX Runtime built for an older CUDA",
                    [f"{_pip(r.env)} install {shlex.quote(pin)}"],
                    "This one is built for CUDA 12.",
                )
            )
        else:
            no_wheel = _no_wheel_note(r, 12)
            if no_wheel:
                detail.append(no_wheel)
    older = _older_build_fix(r, need)
    if older is not None:
        options.append(older)
    title = "The NVIDIA driver is too old for this build"
    if need is not None:
        title = f"The NVIDIA driver is too old for CUDA {need}"
    return Finding("driver-too-old", "error", title, detail, [Step("", options)])


def _gpu_unsupported(r: Report, failure: GpuFailure, said: str, need: int | None) -> Finding:
    detail = [said] if r.log_only else [said, _smi_line(r)]
    options: list[Fix] = []
    if need is None and r.log_only:
        detail.append(
            f"CUDA 13 removed support for {facts.CUDA13_DROPPED_GPUS} GPUs (NVIDIA CUDA release "
            "notes, 13.0), and ONNX Runtime 1.27 and later on PyPI are built for CUDA 13. If the "
            "GPU is one of those, this is the cause."
        )
        older = _older_build_fix(r, 13)
        if older is not None:
            older.title = "Use an ONNX Runtime built for CUDA 12"
            options.append(older)
    elif need == 13:
        detail.append(
            f"CUDA 13 removed support for {facts.CUDA13_DROPPED_GPUS} GPUs (NVIDIA CUDA release "
            "notes, 13.0). This build uses CUDA 13."
        )
        older = _older_build_fix(r, 13)
        if older is not None:
            older.title = "Use an ONNX Runtime built for CUDA 12"
            options.append(older)
        else:
            no_wheel = _no_wheel_note(r, 12)
            if no_wheel:
                detail.append(
                    no_wheel + " So the PyPI wheels here cannot use a GPU that CUDA 13 dropped."
                )
    else:
        detail.append("The GPU lacks a feature that this CUDA version needs.")
    return Finding(
        "gpu-not-supported",
        "error",
        "This GPU is not supported by the CUDA version of this build",
        detail,
        [Step("", options)] if options else [],
    )


def _windows_findings(r: Report) -> list[Finding]:
    if not r.parsed.loadlibrary and not r.parsed.cuda_path_set_but_failed:
        return []
    detail = []
    for code, path in r.parsed.loadlibrary[:1]:
        detail.append(
            f"ONNX Runtime said: LoadLibrary failed with error {code} when loading {path}"
        )
        if code == 126:
            detail.append(
                "Error 126 means a DLL that this file depends on was not found. Windows does "
                "not say which one."
            )
    if r.parsed.cuda_path_set_but_failed:
        detail.append("ONNX Runtime said: CUDA_PATH is set but CUDA wasnt able to be loaded.")
    need = r.build.cuda_major
    if need is not None:
        detail.append(f"This build needs CUDA {need} and cuDNN {r.build.cudnn_major or '?'}.")
    pip = _pip(r.env)
    dist = r.gpu_dist
    options = []
    if r.log_only or r.has_preload:
        if dist is not None:
            requirement, why = _same_wheel_again(r, dist)
        else:
            requirement, why = _gpu_requirement(r)
        if requirement is None:
            detail.append(why)
        else:
            target = _with_extras(requirement)
            options.append(
                Fix(
                    "Install the CUDA and cuDNN DLLs with pip and preload them (ONNX Runtime "
                    "1.21 or newer)",
                    [
                        f'{pip} install "{target}"',
                        "import onnxruntime",
                        "onnxruntime.preload_dlls()",
                    ],
                )
            )
    options.append(
        Fix(
            ("Or install" if options else "Install")
            + " CUDA and cuDNN yourself and add their bin folders to PATH",
            note=f"Versions: {facts.DOCS_CUDA_EP}#requirements. The Visual C++ runtime is "
            "needed too.",
        )
    )
    return [
        Finding(
            "windows-dll-missing",
            "error",
            "The CUDA provider DLL cannot load one of its dependencies",
            [*detail, "ortdoctor has not been run on Windows. Treat this advice as untested."],
            [Step("", options)],
        )
    ]


def _driver_findings(r: Report, existing: list[Finding]) -> list[Finding]:
    d = r.driver
    if r.log_only or not d.checked:
        return []
    codes = {f.code for f in existing}
    need = r.build.cuda_major
    minimum = facts.MIN_DRIVER_BRANCH.get(need or 0)
    if d.found and d.branch is not None and minimum is not None and d.branch < minimum:
        # The mismatch finding already says the driver rules out the newer CUDA.
        said = codes & {"driver-too-old", "cuda-version-mismatch"}
        return [] if said else [_driver_too_old(r)]
    if codes & {"no-cuda-device", "driver-library-missing", "no-driver-visible"}:
        return []
    if not d.found:
        return [
            Finding(
                "no-driver-visible",
                "error",
                "No NVIDIA driver is visible to this process",
                [
                    "nvidia-smi was not found.",
                    "The CUDA provider also needs the driver, so fixing the libraries alone will "
                    "not be enough here.",
                ],
                [
                    Step(
                        "",
                        [
                            Fix(
                                "In Docker, give the container the GPU",
                                ["docker run --gpus all <image> ..."],
                                "That needs the NVIDIA Container Toolkit on the host.",
                            ),
                            Fix(
                                "On a host without a driver, install the NVIDIA driver for your GPU"
                            ),
                        ],
                    )
                ],
            )
        ]
    if d.error and d.problem == "timeout":
        return [
            Finding(
                "driver-not-working",
                "error",
                "nvidia-smi does not answer",
                [
                    f"{d.path or 'nvidia-smi'} gave {d.error}, and ortdoctor stopped it.",
                    "A hung nvidia-smi usually means that the GPU or the NVIDIA driver is stuck. "
                    "It does not mean that the driver is missing.",
                    "The CUDA provider cannot work until nvidia-smi answers again.",
                ],
                [
                    Step(
                        "",
                        [
                            Fix(
                                "Look at what the kernel logged about the GPU",
                                ["dmesg | grep -iE 'nvrm|xid'"],
                                "The NVIDIA driver reports GPU errors there in lines with NVRM "
                                "and Xid. ortdoctor has not run this command.",
                            )
                        ],
                    )
                ],
            )
        ]
    if d.error and d.problem == "cannot-run":
        return [
            Finding(
                "driver-not-working",
                "error",
                "nvidia-smi could not be started",
                [
                    f"{d.path or 'nvidia-smi'} is installed but could not be started: {d.error}.",
                    "So ortdoctor does not know the driver version. This says nothing yet about "
                    "the driver itself.",
                ],
            )
        ]
    if d.error:
        return [
            Finding(
                "driver-not-working",
                "error",
                "nvidia-smi cannot talk to the NVIDIA driver",
                [f"nvidia-smi said: {d.error}"],
            )
        ]
    return []


def _unexplained(r: Report) -> Finding:
    got = ", ".join(r.probe.session_providers or []) or "no session"
    detail = [f"Asked for {r.provider}, got {got}."]
    if r.probe.session_error:
        detail.append(f"Session error: {r.probe.session_error}")
    lines = r.parsed.key_lines or tail(r.probe.log, 8)
    if lines:
        detail.append("ONNX Runtime printed:")
        detail += [f"  {line}" for line in lines]
    else:
        detail.append("ONNX Runtime printed nothing about it.")
    detail.append("ortdoctor does not recognise this failure.")
    return Finding("unexplained-fallback", "error", f"{r.provider} is not in use", detail)
