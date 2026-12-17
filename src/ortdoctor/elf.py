"""Read the dependency list of an ELF shared library without loading it.

Only what ortdoctor needs: the ``DT_NEEDED`` names, the run path and the
library's own name. The CUDA provider library is several hundred megabytes,
so this seeks to the few small tables it needs and reads nothing else.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

PT_LOAD = 1
PT_DYNAMIC = 2

DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_SONAME = 14
DT_RPATH = 15
DT_RUNPATH = 29

EM_X86_64 = 62
EM_AARCH64 = 183

_MAX_DYNAMIC_BYTES = 1 << 20
_MAX_STRTAB_BYTES = 64 << 20


class ElfError(ValueError):
    """The file is not an ELF shared object this reader understands."""


@dataclass(frozen=True)
class ElfDynamic:
    needed: tuple[str, ...]
    runpath: tuple[str, ...]
    soname: str | None
    machine: int

    def search_dirs(self, origin: Path) -> list[Path]:
        """Run-path entries with ``$ORIGIN`` replaced by the library's folder."""
        out = []
        for entry in self.runpath:
            if not entry:
                continue
            text = entry.replace("${ORIGIN}", str(origin)).replace("$ORIGIN", str(origin))
            out.append(Path(text))
        return out


def read_dynamic(path: str | Path) -> ElfDynamic:
    """Parse the dynamic section of a 32- or 64-bit ELF file."""
    try:
        with open(path, "rb") as fh:
            return _read(fh)
    except ElfError:
        raise
    except (OSError, struct.error, ValueError, OverflowError, MemoryError) as exc:
        # A damaged file can hold any number where an offset or a size belongs.
        raise ElfError(f"cannot read {path}: {exc}") from exc


def _read(fh) -> ElfDynamic:
    ident = fh.read(16)
    if len(ident) < 16 or ident[:4] != b"\x7fELF":
        raise ElfError("not an ELF file")
    if ident[4] not in (1, 2):
        raise ElfError("unknown ELF class")
    if ident[5] not in (1, 2):
        raise ElfError("unknown ELF byte order")
    is64 = ident[4] == 2
    end = "<" if ident[5] == 1 else ">"

    if is64:
        header = fh.read(48)
        _type, machine, _ver, _entry, phoff, _shoff, _flags, _ehsize, phentsize, phnum = (
            struct.unpack(end + "HHIQQQIHHH", header[:42])
        )
    else:
        header = fh.read(36)
        _type, machine, _ver, _entry, phoff, _shoff, _flags, _ehsize, phentsize, phnum = (
            struct.unpack(end + "HHIIIIIHHH", header[:30])
        )

    loads: list[tuple[int, int, int]] = []  # (vaddr, offset, filesz)
    dynamic: tuple[int, int] | None = None
    for index in range(phnum):
        fh.seek(phoff + index * phentsize)
        raw = fh.read(phentsize)
        if is64:
            p_type, _pflags, p_offset, p_vaddr, _paddr, p_filesz = struct.unpack(
                end + "IIQQQQ", raw[:40]
            )
        else:
            p_type, p_offset, p_vaddr, _paddr, p_filesz = struct.unpack(end + "IIIII", raw[:20])
        if p_type == PT_LOAD:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == PT_DYNAMIC:
            dynamic = (p_offset, p_filesz)
    if dynamic is None:
        raise ElfError("no dynamic section (a static binary?)")

    dyn_offset, dyn_size = dynamic
    if dyn_size > _MAX_DYNAMIC_BYTES:
        raise ElfError("dynamic section is implausibly large")
    fh.seek(dyn_offset)
    raw = fh.read(dyn_size)
    entry = end + ("qQ" if is64 else "iI")
    entry_size = struct.calcsize(entry)

    needed_offsets: list[int] = []
    strtab_addr = strsz = None
    soname_offset = rpath_offset = runpath_offset = None
    for pos in range(0, len(raw) - entry_size + 1, entry_size):
        tag, value = struct.unpack_from(entry, raw, pos)
        if tag == DT_NULL:
            break
        if tag == DT_NEEDED:
            needed_offsets.append(value)
        elif tag == DT_STRTAB:
            strtab_addr = value
        elif tag == DT_STRSZ:
            strsz = value
        elif tag == DT_SONAME:
            soname_offset = value
        elif tag == DT_RPATH:
            rpath_offset = value
        elif tag == DT_RUNPATH:
            runpath_offset = value
    if strtab_addr is None or strsz is None:
        raise ElfError("dynamic section has no string table")
    if strsz > _MAX_STRTAB_BYTES:
        raise ElfError("string table is implausibly large")

    strtab_offset = None
    for vaddr, offset, filesz in loads:
        if vaddr <= strtab_addr < vaddr + filesz:
            strtab_offset = offset + (strtab_addr - vaddr)
            break
    if strtab_offset is None:
        raise ElfError("string table is outside every loaded segment")
    fh.seek(strtab_offset)
    strtab = fh.read(strsz)

    def text(offset: int | None) -> str | None:
        if offset is None or offset >= len(strtab):
            return None
        stop = strtab.find(b"\0", offset)
        stop = len(strtab) if stop < 0 else stop
        return strtab[offset:stop].decode("utf-8", "replace")

    needed = tuple(name for name in (text(o) for o in needed_offsets) if name)
    run = text(runpath_offset) or text(rpath_offset) or ""
    return ElfDynamic(
        needed=needed,
        runpath=tuple(part for part in run.split(":") if part),
        soname=text(soname_offset),
        machine=machine,
    )
