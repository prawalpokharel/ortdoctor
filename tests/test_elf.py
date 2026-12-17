from __future__ import annotations

from pathlib import Path

import pytest

from conftest import NEEDED_CUDA12, make_elf
from ortdoctor.elf import EM_AARCH64, EM_X86_64, ElfError, read_dynamic


def test_reads_needed_runpath_and_soname(tmp_path):
    path = make_elf(
        tmp_path / "libonnxruntime_providers_cuda.so",
        NEEDED_CUDA12,
        runpath="$ORIGIN:/opt/extra",
        soname="libonnxruntime_providers_cuda.so",
    )
    dyn = read_dynamic(path)
    assert dyn.needed == NEEDED_CUDA12
    assert dyn.runpath == ("$ORIGIN", "/opt/extra")
    assert dyn.soname == "libonnxruntime_providers_cuda.so"
    assert dyn.machine == EM_X86_64
    assert dyn.search_dirs(Path("/site/onnxruntime/capi")) == [
        Path("/site/onnxruntime/capi"),
        Path("/opt/extra"),
    ]


@pytest.mark.parametrize(("bits", "endian"), [(64, "<"), (64, ">"), (32, "<"), (32, ">")])
def test_every_class_and_byte_order(tmp_path, bits, endian):
    path = make_elf(
        tmp_path / "lib.so",
        ("liba.so.1", "libb.so.2"),
        bits=bits,
        endian=endian,
        machine=EM_AARCH64,
    )
    dyn = read_dynamic(path)
    assert dyn.needed == ("liba.so.1", "libb.so.2")
    assert dyn.runpath == ()
    assert dyn.soname is None
    assert dyn.machine == EM_AARCH64


def test_no_dependencies(tmp_path):
    assert read_dynamic(make_elf(tmp_path / "lib.so")).needed == ()


def test_rejects_other_files(tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("not a library")
    with pytest.raises(ElfError, match="not an ELF file"):
        read_dynamic(text)
    with pytest.raises(ElfError, match="cannot read"):
        read_dynamic(tmp_path / "missing.so")


def test_rejects_truncated_file(tmp_path):
    good = make_elf(tmp_path / "lib.so", ("liba.so.1",))
    cut = tmp_path / "cut.so"
    cut.write_bytes(good.read_bytes()[:40])
    with pytest.raises(ElfError):
        read_dynamic(cut)


def test_rejects_file_without_dynamic_section(tmp_path):
    data = bytearray(make_elf(tmp_path / "lib.so", ("liba.so.1",)).read_bytes())
    data[64 + 56 : 64 + 56 + 4] = (6).to_bytes(4, "little")  # PT_DYNAMIC -> PT_PHDR
    static = tmp_path / "static.so"
    static.write_bytes(bytes(data))
    with pytest.raises(ElfError, match="no dynamic section"):
        read_dynamic(static)


def test_damaged_files_raise_elf_error_and_nothing_else(tmp_path):
    # Any byte of a damaged library can be wrong. A wrong offset once escaped as
    # "ValueError: cannot fit 'int' into an offset-sized integer".
    import random

    good = make_elf(tmp_path / "good.so", ("libcublasLt.so.13", "libcudart.so.13")).read_bytes()
    rng = random.Random(7)
    target = tmp_path / "damaged.so"
    rejected = 0
    for _ in range(4000):
        data = bytearray(good)
        for _ in range(rng.randint(1, 4)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        target.write_bytes(data)
        try:
            read_dynamic(target)
        except ElfError:
            rejected += 1
    assert rejected > 0


def test_an_offset_too_large_to_seek_to_is_an_elf_error(tmp_path):
    path = make_elf(tmp_path / "lib.so", ("libcudart.so.13",))
    data = bytearray(path.read_bytes())
    data[32:40] = b"\xff" * 8  # e_phoff of a 64-bit header: the program header table's offset
    path.write_bytes(data)
    with pytest.raises(ElfError, match="cannot read"):
        read_dynamic(path)
