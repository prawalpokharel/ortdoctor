"""Text that is hard on each log extractor.

``CASES`` maps an extractor to named inputs. Each input is a function of a
size in characters. Every one of them opens a phrase that an extractor looks
for and then withholds, repeats or stretches what the extractor reads next.
"""

from __future__ import annotations


def _fill(unit: str, size: int) -> str:
    return unit * (size // len(unit) + 1)


def _numbered(template: str, size: int) -> str:
    """``template`` with {i} counted up, so every item is a different one."""
    count = size // (len(template) + 4) + 1
    return "".join(template.format(i=i) for i in range(count))


CANNOT = ": cannot open shared object file"
GPU = "CUDA failure 1: x ; GPU=0 ; hostname=h "
GPU_REST = " ; GPU=0 ; hostname=h ; expr=y;"
VERSION = "version `x' not found (required by "
CASES = {
    "failed-to-load": {
        "mark only": lambda n: _fill("Failed to load library ", n),
        "no error part": lambda n: _fill("Failed to load library a with error: ", n),
        "one long word": lambda n: "Failed to load library " + "x" * n,
        "many on one line": lambda n: _fill(f"Failed to load library a with error: b{CANNOT} ", n),
        "different names": lambda n: _numbered(
            "Failed to load library a with error: lib{i}.so.1" + CANNOT + "\n", n
        ),
        "long detail, no name": lambda n: _fill(
            "Failed to load library a with error: " + f"x{CANNOT} " * 100 + "\n", n
        ),
    },
    "cannot-open": {
        "mark only": lambda n: _fill(CANNOT, n),
        "255 characters before each": lambda n: _fill("a" * 255 + CANNOT, n),
        "different names": lambda n: _numbered("lib{i}.so.1" + CANNOT + "\n", n),
        "numbered name": lambda n: _fill("a.so" + ".1" * 120 + CANNOT + " ", n),
        "name of .so parts": lambda n: _fill("a" + ".so.1" * 50 + "x" + CANNOT + " ", n),
        "digits then x": lambda n: _fill("a.so." + "1" * 245 + "x" + CANNOT + " ", n),
    },
    "not-found-or-loaded": {
        "mark only": lambda n: _fill("Library ", n),
        "one long name": lambda n: "Library " + "a.so" * (n // 4),
        "numbered name": lambda n: "Library a.so" + ".1" * (n // 2),
        "different names": lambda n: _numbered(
            "Library lib{i}.so is not found or cannot be loaded ", n
        ),
    },
    "require": {
        "mark only": lambda n: _fill("Require cuDNN ", n),
        "long number": lambda n: "Require cuDNN " + "9" * n,
        "half phrases": lambda n: _fill("Require cuDNN 9.* and CUDA ", n),
    },
    "not-available": {
        "mark only": lambda n: _fill("Specified provider '", n),
        "long name": lambda n: "Specified provider '" + "a" * n,
        "spaces after": lambda n: _fill(
            "Specified provider 'a' is not in available provider names." + " " * 3000, n
        ),
        "no closing quote": lambda n: _fill(
            "Specified provider 'a' is not in available provider names.Available providers: '"
            + "b," * 1200,
            n,
        ),
        "different providers": lambda n: _numbered(
            "Specified provider 'p{i}' is not in available provider names."
            "Available providers: 'a, b' ",
            n,
        ),
    },
    "loadlibrary": {
        "mark only": lambda n: _fill("LoadLibrary failed with error ", n),
        "long number": lambda n: "LoadLibrary failed with error " + "1" * n,
        "no closing quote": lambda n: _fill('LoadLibrary failed with error 126 "' + "x" * 600, n),
        "long path": lambda n: _fill(
            'LoadLibrary failed with error 126 "" when trying to load "' + "x" * 5000, n
        ),
        "different paths": lambda n: _numbered(
            'LoadLibrary failed with error 126 "" when trying to load "C:\\\\p{i}.dll" ', n
        ),
    },
    "undefined-symbol": {
        "mark only": lambda n: _fill(": undefined symbol: ", n),
        "short words": lambda n: _fill("a: undefined symbol: b ", n),
        "long words": lambda n: _fill("a" * 4096 + ": undefined symbol: " + "b" * 4096 + " ", n),
        "no spaces": lambda n: _fill("a: undefined symbol: b", n),
        "different symbols": lambda n: _numbered("lib.so: undefined symbol: s{i} ", n),
    },
    "gpu-failure": {
        "mark only": lambda n: _fill(" ; GPU=", n),
        "start only": lambda n: _fill("CUDA failure 1: ", n),
        "no expr until a run of z": lambda n: _fill(GPU, n // 2) + " ; expr=" + "z" * (n // 2),
        "expr without an end": lambda n: _fill(GPU + "; expr=y ", n),
        "long code": lambda n: "CUDA failure " + "1" * (n - 60) + ": x" + GPU_REST,
        "long message": lambda n: _fill("CUDA failure 1: " + "x " * 900, n) + GPU_REST,
        "different failures": lambda n: _numbered(
            "CUDA failure {i}: m ; GPU=0 ; hostname=h ; file=f ; line=1 ; expr=e{i}; ", n
        ),
        "different failures, own lines": lambda n: _numbered(
            "CUDA failure {i}: m ; GPU=0 ; hostname=h ; file=f ; line=1 ; expr=e{i};\n", n
        ),
    },
    "fell-back-to": {
        "mark only": lambda n: _fill("Falling back to [", n),
        "120 marks before a list": lambda n: _fill(
            "Falling back to [" * 120 + "'a'," * 510 + "] and retrying ", n
        ),
        "no closing bracket": lambda n: _fill("Falling back to [" + "'a'," * 2000, n),
        "open quote": lambda n: _fill("Falling back to ['" + "a" * 4000 + "] and retrying ", n),
        "different names": lambda n: _numbered("Falling back to ['P{i}'] and retrying ", n),
    },
    "version-not-found": {
        "mark only": lambda n: _fill("' not found (required by ", n),
        "no closing bracket": lambda n: _fill(VERSION, n),
        "long library": lambda n: _fill(VERSION + "y" * 5000, n),
        "different versions": lambda n: _numbered(
            "version `V{i}" + VERSION[len("version `x") :] + "lib.so) ", n
        ),
    },
    "plugin, attribute, provider": {
        "plugin mark only": lambda n: _fill("Failed to register bundled CUDA plugin EP from ", n),
        "plugin long path": lambda n: "Failed to register bundled CUDA plugin EP from " + "x" * n,
        "attribute long name": lambda n: "module 'onnxruntime' has no attribute '" + "a" * n,
        "create mark only": lambda n: _fill("Failed to create ", n),
        "create long name": lambda n: "Failed to create " + "ExecutionProvide" * (n // 16),
        "different providers": lambda n: _numbered("Failed to create P{i}ExecutionProvider ", n),
    },
    "colour codes and lines": {
        "escape only": lambda n: _fill("\x1b[", n),
        "long code": lambda n: "\x1b[" + "1;" * (n // 2),
        "many codes": lambda n: _fill("\x1b[0;93m", n),
        "empty lines": lambda n: "\n" * n,
        "windows lines": lambda n: "\r\n" * (n // 2),
    },
    "key lines": {
        "one phrase on every line": lambda n: _fill("Failed to create CUDAExecutionProvider.\n", n),
        "last pattern on every line": lambda n: _fill(
            "CUDA_PATH is set but CUDA wasnt able to be loaded\n", n
        ),
        "marks that quote nothing": lambda n: _fill(" ; GPU=\nFailed to create \n", n),
        "one long line of marks": lambda n: _fill(
            "Failed to create Specified provider ' ; GPU=", n
        ),
        "different phrases": lambda n: _numbered("Failed to create P{i}ExecutionProvider.\n", n),
    },
}
