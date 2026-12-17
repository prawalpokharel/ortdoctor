"""Gather the facts, in the order the README describes them."""

from __future__ import annotations

from pathlib import Path

from . import facts
from .dists import (
    find_ort_dists,
    find_requirers,
    inspect_package,
    nvidia_file_owners,
    torch_cuda_major,
)
from .driver import query_driver
from .elf import ElfError, read_dynamic
from .environment import Environment
from .libsearch import (
    WHERE_PIP,
    WHERE_RUNPATH,
    LibStatus,
    build_search_space,
    find_libraries,
    run_ldconfig,
)
from .logparse import parse_log
from .model import tiny_model
from .probe import run_probe
from .report import CPU, CUDA, Build, Report


def collect(
    env: Environment,
    *,
    provider: str = CUDA,
    model: str | None = None,
    session: bool = True,
    verify: bool = True,
    ask_loader: bool = True,
) -> Report:
    """Examine ``env`` and return the facts, without judging them.

    Child processes: one for the session (``session``), one that asks the
    dynamic loader for each library (``ask_loader``), and up to two that try
    the candidate fixes with the same model (``verify``).
    """
    r = Report(env=env, provider=provider, model=model)

    # 1. Which distributions are installed, and whose files are on disk.
    r.dists = find_ort_dists(env.sys_path)
    r.on_disk = inspect_package(env.sys_path, r.dists)
    r.requirers = find_requirers(env.sys_path) if r.dists else []
    r.torch = torch_cuda_major(env.sys_path)

    # 2. Try to create a session and keep everything ONNX Runtime prints.
    providers = [provider] if provider == CPU else [provider, CPU]
    payload: bytes | str = model if model is not None else tiny_model()
    if session:
        r.probe = run_probe(env, providers=providers, model=payload)
        r.parsed = parse_log(r.probe.text)
    r.version = _best_version(r)

    # 3. What the CUDA provider library links against, and the build's CUDA.
    runpath: list[Path] = []
    cuda_lib = r.on_disk.provider_libs.get("cuda")
    # A CPU build never loads the provider library, even when a GPU wheel left
    # one behind, so its dependencies say nothing about that build.
    if cuda_lib is not None and cuda_lib.suffix == ".so" and r.binary_has_cuda:
        try:
            dynamic = read_dynamic(cuda_lib)
            r.linked = list(dynamic.needed)
            runpath = dynamic.search_dirs(cuda_lib.parent)
        except ElfError as exc:
            r.elf_error = str(exc)
    r.build = resolve_build(r)

    # 4. Where each needed library is, and whether the loader can see it.
    r.space = build_search_space(env, runpath, run_ldconfig(env))
    r.libs = find_libraries(needed_names(r), r.space, nvidia_file_owners(env.sys_path))
    if ask_loader and r.libs and env.is_linux and env.root == Path("/"):
        asked = run_probe(env, dlopen=[lib.soname for lib in r.libs])
        for lib in r.libs:
            if asked.dlopen is None or lib.soname not in asked.dlopen:
                continue
            error = asked.dlopen[lib.soname]
            # A plain dlopen does not use the provider library's run path, so a
            # copy found there keeps the result of the file search.
            if error is not None and any(c.where == WHERE_RUNPATH for c in lib.copies):
                continue
            lib.loader_error = error
            lib.loader_ok = error is None

    # 5. The driver.
    r.driver = query_driver(env)

    # 6. Try the candidate fixes, so the report can say which one works here.
    if verify and _worth_verifying(r):
        hidden = [lib for lib in unresolved_cuda_libs(r) if lib.hidden_copies]
        r.path_probe_dirs = hidden_dirs(hidden, _site(r))
        if r.has_preload and (r.build.cuda_major or 0) >= 12:
            r.preload_probe = run_probe(env, providers=providers, model=payload, preload=True)
        if env.is_linux and r.path_probe_dirs:
            current = env.environ.get("LD_LIBRARY_PATH", "")
            joined = ":".join(
                [*(str(d) for d in r.path_probe_dirs), *([current] if current else [])]
            )
            r.path_probe = run_probe(
                env, providers=providers, model=payload, extra_env={"LD_LIBRARY_PATH": joined}
            )
    return r


def _best_version(r: Report) -> str | None:
    if r.on_disk.build_info is not None and r.on_disk.build_info.version:
        return r.on_disk.build_info.version
    if r.probe is not None and r.probe.version:
        return r.probe.version
    active = r.active_dists
    owner = next((d for d in active if d.name == r.on_disk.owner), None)
    if owner is not None:
        return owner.version
    return active[0].version if len(active) == 1 else None


def _site(r: Report) -> Path | None:
    return r.on_disk.package_dir.parent if r.on_disk.package_dir is not None else None


def resolve_build(r: Report) -> Build:
    """Work out the CUDA and cuDNN majors, most direct evidence first."""
    build = Build()
    info = r.on_disk.build_info
    if info is not None:
        build.cuda_version = info.cuda_version
    if not r.binary_has_cuda and not r.parsed.missing and r.parsed.required_cuda is None:
        return build

    for name in r.linked:
        major = facts.cuda_major_of(name)
        if major is not None and build.cuda_major is None:
            build.cuda_major, build.cuda_source = major, f"the provider library links {name}"
        major = facts.cudnn_major_of(name)
        if major is not None and build.cudnn_major is None:
            build.cudnn_major, build.cudnn_source = major, f"the provider library links {name}"

    if build.cuda_major is None and info is not None and info.cuda_version:
        tup = facts.version_tuple(info.cuda_version)
        if tup:
            build.cuda_major = tup[0]
            build.cuda_source = f"build info file says {info.cuda_version}"

    if r.parsed.required_cuda is not None and build.cuda_major is None:
        build.cuda_major, build.cuda_source = r.parsed.required_cuda, "ONNX Runtime's log"
    if r.parsed.required_cudnn is not None and build.cudnn_major is None:
        build.cudnn_major, build.cudnn_source = r.parsed.required_cudnn, "ONNX Runtime's log"

    has_gpu_files = "cuda" in r.on_disk.provider_libs and r.binary_has_cuda
    default = facts.pypi_default_build(r.version) if has_gpu_files else None
    if default is not None:
        table = f"default PyPI build of {'.'.join(r.version.split('.')[:2])}"
        if build.cuda_major is None:
            build.cuda_major, build.cuda_source = default[0], table
        if build.cudnn_major is None and build.cuda_major == default[0]:
            build.cudnn_major, build.cudnn_source = default[1], table
    if build.cudnn_major is None and build.cuda_major in (12, 13):
        build.cudnn_major, build.cudnn_source = 9, "ONNX Runtime documentation"
    return build


def needed_names(r: Report) -> list[tuple[str, bool]]:
    """Libraries to look for: ``(name, linked by the provider library)``."""
    names: list[tuple[str, bool]] = []

    def add(name: str, linked: bool) -> None:
        if all(name != known for known, _ in names):
            names.append((name, linked))

    for name in r.linked:
        if facts.library_kind(name) != "system":
            add(name, True)
    if "cuda" in r.on_disk.provider_libs and r.binary_has_cuda:
        for name in facts.expected_libraries(r.build.cuda_major, r.build.cudnn_major):
            add(name, False)
    for item in r.parsed.missing:
        if facts.parse_soname(item.name) is not None and "onnxruntime" not in item.name:
            add(item.name, True)
    return names


def unresolved_cuda_libs(r: Report) -> list[LibStatus]:
    return [lib for lib in r.libs if lib.kind in ("cuda", "cudnn") and not lib.resolvable]


def hidden_dirs(libs: list[LibStatus], site: Path | None) -> list[Path]:
    """One folder per hidden library, preferring pip folders beside onnxruntime."""
    out: list[Path] = []
    for lib in libs:
        copies = lib.hidden_copies
        if not copies:
            continue

        def rank(copy) -> tuple[int, str]:
            beside = site is not None and _is_under(copy.path, site / "nvidia")
            return (0 if beside else 1 if copy.where == WHERE_PIP else 2, str(copy.path))

        best = min(copies, key=rank)
        if best.directory not in out:
            out.append(best.directory)
    return out


def _is_under(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except (OSError, ValueError):
        return False


def _worth_verifying(r: Report) -> bool:
    if r.probe is None or r.got_provider or r.provider != CUDA:
        return False
    if CUDA not in (r.probe.available_providers or []):
        return False
    unresolved = unresolved_cuda_libs(r)
    if any(lib.linked and not lib.copies for lib in unresolved):
        return False  # a linked library is not on this machine: no path can help
    return any(lib.hidden_copies for lib in unresolved)
