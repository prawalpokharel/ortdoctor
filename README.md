# ortdoctor

When ONNX Runtime cannot load its CUDA provider, it does not raise an error. It logs a
message to standard error and runs the model on the CPU. `ortdoctor` finds the cause and
prints the fix as commands you can paste.

It has no dependencies. It examines the ONNX Runtime that is already installed, installs
nothing and makes no network calls.

This is version 0.1.0, a first version. It has not yet been run on a machine with an NVIDIA
GPU. [What is verified](#what-is-verified) has the details.

## Try it in one minute

You need Python 3.10 or newer. This step needs no GPU and no ONNX Runtime. The
sample log is in the repository:

```bash
git clone https://github.com/prawalpokharel/ortdoctor && cd ortdoctor
python3 -m venv .venv && . .venv/bin/activate
pip install ortdoctor
ortdoctor explain tests/fixtures/logs/ragflow-15687-libcublaslt12.txt
```

That file has two log lines a user posted in a public issue. The output starts:

```text
Problem: The loader could not find libcublasLt.so.12 (CUDA 12)
  The log names libcublasLt.so.12 as the library that could not be opened.
  libcublasLt.so.12 comes from the pip package nvidia-cublas-cu12.
  The loader could not find it. Either the package is not installed, or it is installed
  under site-packages/nvidia, where the loader does not look.
  The loader stops at the first library it cannot find, so the others this build needs
  may be missing as well.
  Run ortdoctor on the machine that printed this to get the real folders and to see
  which of the two cases it is.

  Fix, step 1: Install
    If the packages are not installed, install the set this build needs
        python -m pip install nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12 nvidia-curand-cu12 nvidia-cufft-cu12 nvidia-cuda-runtime-cu12 'nvidia-cudnn-cu12==9.*'
    From ONNX Runtime 1.21 on, pip install "onnxruntime-gpu[cuda,cudnn]" names the same
    set. In 1.27.0 the cuda extra names placeholder packages and cannot be installed.
```

Step 2 of the fix follows, with three ways to make the libraries visible to the loader.
`explain` also reads standard input: `python app.py 2>&1 | ortdoctor explain`.

## On the machine itself

```bash
ortdoctor
```

This part of a report was recorded in a Linux container with no GPU, after
`pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"`:

```text
Libraries
  libcublasLt.so.13  NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-cublas 13.11.0.59)
  libcublas.so.13    NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-cublas 13.11.0.59)
  libcurand.so.10    NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-curand 10.4.5.76)
  libcudart.so.13    NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-cuda-runtime 13.5.76)
  libcuda.so.1       NOT FOUND
  libnvrtc.so.13     NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-cuda-nvrtc 13.5.79, loaded on demand)
  libcufft.so.12     NOT VISIBLE  site-packages/nvidia/cu13/lib (pip package folder, nvidia-cufft 12.5.0.65, loaded on demand)
  libcudnn.so.9      NOT VISIBLE  site-packages/nvidia/cudnn/lib (pip package folder, nvidia-cudnn-cu13 9.29.0.40, loaded on demand)
Driver      nvidia-smi not found

Problem 1: The CUDA 13 libraries are installed, but the loader cannot see them
  The log names libcublasLt.so.13 as the library that could not be opened.
  Installed by pip under /usr/local/lib/python3.12/site-packages/nvidia:
  libcublasLt.so.13, libcublas.so.13, libcurand.so.10, libcudart.so.13, libnvrtc.so.13,
  libcufft.so.12, libcudnn.so.9.
  pip installs NVIDIA's libraries into site-packages/nvidia. The dynamic loader looks in
  LD_LIBRARY_PATH, in the ldconfig cache and in the system library folders. That folder
  is in none of them.

  Fix: Make the libraries visible to the loader
  Any one of these:
    a) As root, add the folders to the loader cache
           ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig
       This fixes every process on the machine with no code or environment change. In a
       Dockerfile, put RUN in front and place the line after the pip install step.
    b) In Python, call preload_dlls() once before the first InferenceSession
           import onnxruntime
           onnxruntime.preload_dlls()
       It loads them straight from site-packages/nvidia, so nothing else has to change.
       Tried here: the library error is gone. ONNX Runtime now stops at the next
       problem: Failed to load library
       /usr/local/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_providers_cuda.so
       with error: libcuda.so.1: cannot open shared object file: No such file or
       directory
    c) In the shell, set LD_LIBRARY_PATH before Python starts
           export LD_LIBRARY_PATH="$(ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib | paste -sd: -)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
       The loader reads it when the process starts. Changing os.environ inside Python is
       too late.
       Tried here: the library error is gone. ONNX Runtime now stops at the next
       problem: Failed to load library
       /usr/local/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_providers_cuda.so
       with error: libcuda.so.1: cannot open shared object file: No such file or
       directory
```

The "Tried here" notes are results. ortdoctor ran a session in a child process with each of
those two fixes. The container has no NVIDIA driver, so both stop at `libcuda.so.1`, which
the report lists as its second problem.

[docs/demo.md](https://github.com/prawalpokharel/ortdoctor/blob/main/docs/demo.md) has the rest of that recorded run: the libraries missing, the
CPU wheel installed over the GPU wheel, one of two wheels uninstalled, and a CPU-only wheel
in a virtual environment. [docs/reference.md](https://github.com/prawalpokharel/ortdoctor/blob/main/docs/reference.md) lists every check and every
problem ortdoctor recognises.

## Commands

| Command | What it does |
| --- | --- |
| `ortdoctor` | Examine this environment. |
| `ortdoctor check MODEL --require cuda` | Create a session for your model. Exit with status 1 unless it got the provider. |
| `ortdoctor explain [FILE]` | Explain log text from a file or standard input. |

- `--python EXE` examines another interpreter, such as the one in a virtual environment. The
  pip commands in the report then name that interpreter by its full path, unless it is the
  `python` or `python3` that is first on `PATH`.
- `--json` prints the facts and findings as JSON. Environment variables are left out.
- `--no-verify` skips trying the fixes.
- `--no-session` does not import ONNX Runtime or create a session.

Exit status: 0 when the provider is in use, 1 when it is not, 2 for a usage error. `explain`
exits with 1 when it recognises a problem in the text.

In CI, `--quiet` prints one line and creates the session once. Recorded in the same
container:

```text
$ ortdoctor check tiny.onnx --require cuda --quiet
FAILED: tiny.onnx: required CUDAExecutionProvider, session has CPUExecutionProvider
[exit status 1]

$ ortdoctor check tiny.onnx --require cpu
ok: tiny.onnx: required CPUExecutionProvider, session has CPUExecutionProvider
[exit status 0]
```

In Python, the same check for a session you already have:

```python
import onnxruntime as ort
from ortdoctor import assert_providers

session = ort.InferenceSession(
    "model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
assert_providers(session, "cuda")
```

In the container that code ends with:

```text
ortdoctor.api.ProviderMismatch: session is running on CPUExecutionProvider, but CUDAExecutionProvider was required. Run `ortdoctor` in this environment for the cause and the fix.
```

## What it runs and leaves behind

ortdoctor writes only temporary folders of its own. A full run starts up to four Python
processes in the examined environment: one creates the test session, one asks the loader
for each library, and two try the fixes. It also runs `ldconfig -p`, and `nvidia-smi` when
that is installed. `--no-verify` leaves out the two that try the fixes. `check --quiet`
starts one Python process, for the session. `--python EXE` starts that interpreter once
more, to ask it for its version and paths.

Importing ONNX Runtime has effects of its own. In the Linux container, `import onnxruntime`
(1.30.0) left three things behind: an empty `/tmp/mat-debug-<pid>.log`, a file `/tmp/.ses`
with a timestamp and a UUID, and the folder
`~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. Each process that imports ONNX Runtime
leaves its own log file, ortdoctor's included.

## What is verified

Checked on 2026-12-16.

- **Tests.** `pytest` collects 369 tests. They build fake `site-packages` trees, ELF
  files and loader-cache output, and they parse 14 log excerpts recorded from public issues.
  All pass on Python 3.10 to 3.14 on macOS and on Python 3.12 in the Linux container,
  apart from the tests that are skipped when ONNX Runtime or the real wheels are absent.
  `ruff check` is clean.
- **Real runs.** Two Linux aarch64 containers without a GPU: Python 3.12 with
  `onnxruntime-gpu==1.30.0` from PyPI (a CUDA 13 build), and Python 3.10, for which PyPI has
  no GPU wheel. Both runs are in [docs/demo.md](https://github.com/prawalpokharel/ortdoctor/blob/main/docs/demo.md). macOS arm64 with
  `onnxruntime==1.30.0`. The x86-64 Linux wheels of `onnxruntime-gpu` 1.24.4 (CUDA 12) and
  1.30.0 (CUDA 13), read as files.

Not verified:

- A machine with an NVIDIA GPU. No run has ended with the session on the CUDA provider, and
  ortdoctor has never read a real `nvidia-smi`. The tests give it typed-in output.
- Windows. ortdoctor has never been run there. It recognises Windows errors in pasted logs
  and says that its advice for them is untested.
- A live session on x86-64 Linux, and any live session with a CUDA 12 build.
- The separate package feed with CUDA 12 builds of ONNX Runtime 1.27 and later.
- conda installs of CUDA, TensorRT, and providers other than CUDA.

[docs/reference.md](https://github.com/prawalpokharel/ortdoctor/blob/main/docs/reference.md) says which problems were run for real and which are
covered by tests only.

## Development

```bash
python3 -m venv ~/.venvs/ortdoctor
~/.venvs/ortdoctor/bin/pip install -e ".[dev]"
~/.venvs/ortdoctor/bin/pytest
~/.venvs/ortdoctor/bin/ruff check .
```

Three tests need ONNX Runtime in the same environment and are skipped without it. Three
others check real wheels from PyPI and run when `ORTDOCTOR_WHEEL_DIR` points at a folder
that has them. `tests/test_real_wheels.py` lists the wheels.

## License

MIT. See `LICENSE`.
