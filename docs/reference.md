# Reference

## What ortdoctor checks, in order

1. Which ONNX Runtime distributions pip has registered, and whose files are really on disk.
   `onnxruntime` and `onnxruntime-gpu` install into the same folder, so it compares the
   SHA-256 of the extension module with each distribution's `RECORD`.
2. Which providers the build has, and which CUDA and cuDNN it was built for. This comes from
   the installed wheel: the dependency list of `libonnxruntime_providers_cuda.so` and the
   wheel's `build_and_package_info.py`.
3. A test session with the CUDA provider on a one-node model, in a child process, with
   everything ONNX Runtime prints captured and parsed.
4. Every library the provider needs: in `site-packages/nvidia/*/lib`, in the folders on
   `LD_LIBRARY_PATH`, in the loader cache (`ldconfig -p`) and in the usual system folders.
   On Linux it also asks the loader for each one, in a child process.
5. The driver version from `nvidia-smi`, against the minimum for the build's CUDA version.
6. The fixes that fit. Where a fix can be tried without changing anything (calling
   `preload_dlls()`, setting `LD_LIBRARY_PATH`), it is tried in a child process and the result
   is printed as "Tried here: ...".

`--no-session` leaves out step 3 and never imports ONNX Runtime. It still reads files, runs
`ldconfig -p` and `nvidia-smi`, and starts the examined interpreter to ask the loader for
each library.

## Problems it recognises

| Problem | What the fix says |
| --- | --- |
| CUDA libraries are not installed | The `pip install` line for the wheel's own extras, or the real `nvidia-*` package names when the extras cannot be installed. |
| CUDA libraries are installed by pip but the loader cannot see them | `preload_dlls()`, an `LD_LIBRARY_PATH` line, or an `ld.so.conf.d` entry plus `ldconfig`. In a container the `ldconfig` fix comes first. |
| CUDA libraries are in a system folder outside the loader cache | The same, with the real folders. |
| The build needs CUDA 13 and the machine has CUDA 12 libraries, or the reverse | The version pin for an ONNX Runtime built for the CUDA that is there. |
| cuDNN has the wrong major version | The package to install. |
| `onnxruntime` was installed over `onnxruntime-gpu` | Uninstall both and install the GPU wheel, or write the GPU files back last. |
| Both wheels are installed and the GPU files are on disk | A warning, because the next install can switch it silently. |
| One of two wheels was uninstalled and the other is left broken | The reinstall command. |
| A CPU-only wheel | Replace it with the GPU wheel, pinned to fit the driver or the installed PyTorch. |
| PyPI has no `onnxruntime-gpu` wheel for this Python, system or CPU | Why not, and what would have to change. No install or uninstall line. |
| No NVIDIA driver in the process, or `libcuda.so.1` missing | `docker run --gpus all`, or install the driver. |
| Driver older than the build's CUDA needs | The minimum driver, or an ONNX Runtime built for the older CUDA. |
| `nvidia-smi` is installed but hangs or cannot be started | That the driver is not answering, which is different from no driver. |
| GPU too old for CUDA 13 | An ONNX Runtime built for CUDA 12. |
| No CUDA device, or `CUDA_VISIBLE_DEVICES` hides it | What to unset or pass. |
| Windows `LoadLibrary failed with error 126` | Recognised in log text only. The advice for it is untested. |

The recorded demo ran these rows for real: libraries not installed, libraries the loader
cannot see, the three two-wheel rows, the CPU-only wheel, the Python with no GPU wheel and
the missing driver library. The `nvidia-smi` row was run in a container with scripts that
play a hung and a broken `nvidia-smi`. The other rows are covered only by tests on fake
trees and recorded log lines.

## Rules the printed fixes follow

- **Which pip.** A command says `python -m pip` only when `python` on `PATH` is the examined
  interpreter itself, and `python3 -m pip` only when `python3` is. That holds for `--python`
  too: `--python /usr/local/bin/python3` prints `python -m pip` where `python` on `PATH` is
  that same program. In every other case, such as a virtual environment that is not
  activated, the command names the interpreter by its full path. A virtual environment's
  `python` is a link to the base interpreter, so a short command there would change the
  base install.
- **Which wheels exist.** Before it prints a line that installs or reinstalls
  `onnxruntime-gpu` on the examined machine, ortdoctor looks up which releases have a wheel
  for its Python version, system, CPU and C library. The table is in
  `src/ortdoctor/facts.py` and is summarised below. Where no wheel exists it says why and
  prints no install or uninstall line, because uninstalling the CPU wheel would leave
  nothing. The same holds for an installed GPU wheel that PyPI does not have for this
  machine, such as one from another index. Where the wheels that exist are all built for one
  CUDA version, it prints no version pin for another. `explain` sees only a log, not the
  machine, so its install lines are not checked against the table.
- **The loader cache fix.** The `ld.so.conf.d` line puts folders on the library path of
  every program on the machine, root's programs included. ortdoctor checks every folder
  from `/` down to the ones it would add, and each file in them. For a link it also checks
  the folders on the way to the link's target. When one belongs to an account other than
  root, or can be written by its group or by everyone, the fix is listed last with a warning
  that names it. This is stricter than it has to be for a folder with the sticky bit, such
  as `/tmp`: other accounts cannot replace root's files there, and it gets the warning all
  the same.
- **nvidia-smi.** ortdoctor waits 60 seconds for `nvidia-smi`, then stops it together with
  the processes it started. One that hangs or cannot be started is reported as that, and the
  report does not say the driver is missing.

### The onnxruntime-gpu wheels on PyPI

Read from the file names of every release from 1.11.0 to 1.32.0 on 2026-12-09.

| Releases | Python | Linux x86-64 | Linux aarch64 | Default build |
| --- | --- | --- | --- | --- |
| 1.29 to 1.32 | 3.11 to 3.14 | glibc 2.28 or newer | glibc 2.34 or newer | CUDA 13 |
| 1.27 and 1.28 | 3.11 to 3.14 | glibc 2.27 or newer | none | CUDA 13 |
| 1.24 to 1.26 | 3.11 to 3.14 | glibc 2.27 or newer | none | CUDA 12 |
| 1.20 to 1.23 | 3.10 to 3.13 | glibc 2.27 or newer | none | CUDA 12 |
| 1.19 | 3.8 to 3.12 | glibc 2.27 or newer | none | CUDA 12 |
| 1.18 | 3.8 to 3.12 | glibc 2.27 or newer | none | CUDA 11 |
| 1.17 | 3.8 to 3.12 | glibc 2.28 or newer | none | CUDA 11 |
| 1.15 and 1.16 | 3.8 to 3.11 | glibc 2.17 or newer | none | CUDA 11 |
| 1.12 to 1.14 | 3.7 to 3.10 | glibc 2.17 or newer | none | CUDA 11 |
| 1.11 | 3.7 to 3.9 | glibc 2.17 or newer | none | CUDA 11 |

Every release also has Windows x86-64 wheels for the same Python versions. Free-threaded
Python has Linux wheels only: 3.13 from 1.20 and 3.14 from 1.24. There is no wheel for
Python 3.15, for musl systems such as Alpine, for other CPUs, for macOS or for interpreters
other than CPython.

Four cases of this were compared with `pip` itself, in containers on Linux aarch64. `pip`
finds no `onnxruntime-gpu` for Python 3.10, for Python 3.15, or for Python 3.12 on Alpine,
and it installs 1.32.0 for Python 3.12 on Debian. The x86-64 and Windows columns come from
the file list alone.

## What explain reads

`explain` reads UTF-8, and UTF-16 as Windows PowerShell 5.1 writes it with `>`. Bytes that
are not valid are replaced and do not stop it. It keeps at most 64 different names of each
kind from one log. Libraries from ONNX Runtime's own "Failed to load library" lines come
first, so other messages cannot push them out. With standard input closed it exits with 2.

## Where the version facts come from

ortdoctor reads what it can from the installed wheel. The rest is a small table in
`src/ortdoctor/facts.py`, with the source beside each entry:

- [CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
  in the ONNX Runtime documentation: which CUDA and cuDNN each version needs, PyPI builds
  using CUDA 13 from 1.27, and `preload_dlls()` from 1.21.
- [PyPI](https://pypi.org/project/onnxruntime-gpu/) metadata for `onnxruntime-gpu` releases up
  to 1.32 (the `cuda` and `cudnn` extras, and which platforms each release has wheels for),
  and the contents of the 1.24.4 and 1.30.0 wheels (the build info file and the provider
  library's dependency list).
- [NVIDIA CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html):
  minimum driver versions, and the GPUs that CUDA 13 no longer supports.

## What the tests and runs cover

`pytest` collects 369 tests. The three main cases each have tests for the diagnosis and the
exact fix text: a missing library, two wheels in one folder, and a build with no GPU
provider.

| Where | Result |
| --- | --- |
| macOS arm64, Python 3.12.11, `onnxruntime==1.30.0` installed | 366 passed, 3 skipped |
| The same, with `ORTDOCTOR_WHEEL_DIR` set | 369 passed |
| macOS arm64, Python 3.10.22, 3.11.18, 3.13.7 and 3.14.7, no ONNX Runtime | 363 passed, 6 skipped on each |
| Linux aarch64 container, Python 3.12.16, both ONNX Runtime wheels installed | 366 passed, 3 skipped, in each of 2 runs |
| Linux aarch64 container, Python 3.12.16, no ONNX Runtime | 363 passed, 6 skipped |

The parser tests give every log extractor 5 MiB of text made to be hard on it. Each of those
67 inputs has to be explained in under 4 seconds of CPU time.

Real runs:

- The Linux aarch64 container run in [demo.md](demo.md). Five printed fixes were run as
  printed: the extras install, the loader cache line, writing the GPU files back, the
  reinstall after a partial uninstall, and the two lines for the CPU-only virtual
  environment. After each one the next report no longer showed that problem. The other
  printed fixes were not run. The missing driver could not be fixed in a container without
  a GPU. The same run shows the loader cache warning for a folder that another account
  owns.
- A Python 3.10 container on Linux aarch64, also in [demo.md](demo.md): the report prints no
  install or uninstall line, and `pip` itself finds no `onnxruntime-gpu` there.
- macOS arm64 with `onnxruntime==1.30.0`. `ortdoctor` reports a build with no CUDA provider.
  `ortdoctor check tiny.onnx --require coreml` exits 0, `--require cuda` exits 1, and
  `assert_providers(session, "cuda")` raises.
- The x86-64 Linux wheels of `onnxruntime-gpu` 1.24.4 (CUDA 12) and 1.30.0 (CUDA 13), unpacked
  on the Mac and read as files: the provider library's dependency list, the build info, and
  the two-wheel conflict in both install orders. `tests/test_real_wheels.py` repeats this.
