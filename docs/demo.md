# The recorded demo

These outputs were recorded on 2026-12-16 in a `python:3.12-slim` Docker container: Linux
aarch64, glibc 2.41, Python 3.12.16, no GPU and no NVIDIA driver. Times in the log are UTC.
The script is
[`demo/linux-demo.sh`](../demo/linux-demo.sh) and its whole output is
[`demo/linux-arm64.log`](../demo/linux-arm64.log). Each step runs a command that ortdoctor
printed in the step before. The script tells pip to print nothing.

The last section is a second, short run in a `python:3.10-slim` container:
[`demo/py310-demo.sh`](../demo/py310-demo.sh) and
[`demo/linux-arm64-py310.log`](../demo/linux-arm64-py310.log).

## The libraries are missing

After `pip install onnxruntime-gpu==1.30.0` and nothing else, the report's first problem
starts like this:

```text
Problem 1: The CUDA 13 libraries this build needs are not installed
  The log names libcublasLt.so.13 as the library that could not be opened.
  No copy on this machine: libcublasLt.so.13, libcublas.so.13, libcurand.so.10,
  libcudart.so.13, libnvrtc.so.13, libcufft.so.12 and 1 more.

  Fix, step 1: Install the missing libraries
    Install the NVIDIA packages this wheel names in its own extras
        python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"
    That adds: nvidia-cuda-nvrtc~=13.0, nvidia-cuda-runtime~=13.0, nvidia-cufft~=12.0,
    nvidia-curand~=10.0, nvidia-cudnn-cu13~=9.0.
```

Step 2 of that fix is the list of three options shown in the next report.

## The libraries are installed and the session is still on the CPU

After running the command from step 1, `ortdoctor` prints:

```text
Python      /usr/local/bin/python3.12 (3.12.16, Linux aarch64, in a container)
Installed   onnxruntime-gpu 1.30.0
On disk     /usr/local/lib/python3.12/site-packages/onnxruntime
Providers   CUDAExecutionProvider, CPUExecutionProvider
Built for   CUDA 13 (the provider library links libcublasLt.so.13), cuDNN 9 (ONNX
            Runtime's log)
Model       a one-node test model (y = x + x)
Session     asked for CUDAExecutionProvider, got CPUExecutionProvider
            said: Failed to load library
            /usr/local/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime_providers_cuda.so
            with error: libcublasLt.so.13: cannot open shared object file: No such file
            or directory
            said: Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA
            13.*.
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

Problem 2: The NVIDIA driver library libcuda.so.1 is not visible
  libcuda.so.1 is part of the NVIDIA driver. No pip package provides it.
  nvidia-smi was not found here, so no NVIDIA driver is visible to this process.

  Fix
  Any one of these:
    a) In Docker, give the container the GPU
           docker run --gpus all <image> ...
       That needs the NVIDIA Container Toolkit on the host. It mounts the driver's
       libraries, libcuda.so.1 among them, into the container.
    b) On a host without a driver, install the NVIDIA driver for your GPU

Result: CUDAExecutionProvider is NOT in use (CPUExecutionProvider).
```

The loader cache serves every program on the machine, so fix a) is only safe where root
owns the folders. To show that, the script gives the `nvidia` folder to another account
for a moment. The same fix is then listed last, with a warning:

```text
$ useradd alice && chown alice /usr/local/lib/python3.12/site-packages/nvidia
[exit status 0]

$ ortdoctor --no-verify | sed -n "/As root, add/,/other options/p"
    c) As root, add the folders to the loader cache. Only on a machine that is yours
       alone
           ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig
       Warning: /usr/local/lib/python3.12/site-packages/nvidia belongs to the account
       alice, not to root. This line puts the folders on the library path of every
       program on the machine, root's programs included, so that account could choose
       the libraries they load. On a shared machine use one of the other options.
[exit status 0]

$ chown root /usr/local/lib/python3.12/site-packages/nvidia
[exit status 0]
```

With root as the owner again, fix a) from the report above and the library table of the
next run:

```text
$ ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig
[exit status 0]

$ ortdoctor
Libraries
  libcublasLt.so.13  ok           site-packages/nvidia/cu13/lib (loader cache)
  libcublas.so.13    ok           site-packages/nvidia/cu13/lib (loader cache)
  libcurand.so.10    ok           site-packages/nvidia/cu13/lib (loader cache)
  libcudart.so.13    ok           site-packages/nvidia/cu13/lib (loader cache)
  libcuda.so.1       NOT FOUND
  libnvrtc.so.13     ok           site-packages/nvidia/cu13/lib (loader cache, loaded on demand)
  libcufft.so.12     ok           site-packages/nvidia/cu13/lib (loader cache, loaded on demand)
  libcudnn.so.9      ok           site-packages/nvidia/cudnn/lib (loader cache, loaded on demand)
```

The only problem left in that run is the missing driver, which a container without a GPU
cannot fix.

## Two wheels in one folder

After `pip install onnxruntime==1.30.0` on top of the GPU wheel, pip reports no conflict.
`ortdoctor` prints:

```text
Python      /usr/local/bin/python3.12 (3.12.16, Linux aarch64, in a container)
Installed   onnxruntime 1.30.0, onnxruntime-gpu 1.30.0
On disk     /usr/local/lib/python3.12/site-packages/onnxruntime. SHA-256 of
            onnxruntime_pybind11_state.cpython-312-aarch64-linux-gnu.so matches the file
            list of onnxruntime 1.30.0
Providers   AzureExecutionProvider, CPUExecutionProvider
Model       a one-node test model (y = x + x)
Session     asked for CUDAExecutionProvider, got CPUExecutionProvider
            said: Specified provider 'CUDAExecutionProvider' is not in available
            provider names.Available providers: 'AzureExecutionProvider,
            CPUExecutionProvider'
Driver      nvidia-smi not found

Problem: The CPU wheel has overwritten the GPU wheel (onnxruntime 1.30.0 and
         onnxruntime-gpu 1.30.0)
  onnxruntime 1.30.0 and onnxruntime-gpu 1.30.0 are both installed into
  /usr/local/lib/python3.12/site-packages/onnxruntime.
  They are separate pip distributions that write the same files, and the last one
  installed wins.
  On disk now: SHA-256 of onnxruntime_pybind11_state.cpython-312-aarch64-linux-gnu.so
  matches the file list of onnxruntime 1.30.0.
  Providers in the build that loads: AzureExecutionProvider, CPUExecutionProvider.
  libonnxruntime_providers_cuda.so is still there from the GPU wheel, but the CPU build
  of the Python extension never loads it. No error is raised: at most ONNX Runtime warns
  that the provider is not available, and sessions are created on the CPU.

  Fix
  Any one of these:
    a) Remove both, then install the GPU wheel alone
           python -m pip uninstall -y onnxruntime onnxruntime-gpu
           python -m pip install onnxruntime-gpu==1.30.0
       Uninstalling only the CPU wheel is not enough: it deletes the shared files and
       leaves the GPU wheel broken.
    b) Or, when something else needs the CPU wheel to stay registered, write the GPU
       files over it as the last install step
           python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.30.0

Result: CUDAExecutionProvider is NOT in use (CPUExecutionProvider).
```

After fix b), the next run shows the GPU files on disk again. The problem becomes a warning
that both wheels still share one folder, because the next install of the CPU wheel would
switch every session back to the CPU.

Uninstalling only the CPU wheel at that point leaves this:

```text
Problem: The ONNX Runtime installation is incomplete
  onnxruntime-gpu 1.30.0 is registered, but its files are gone: onnxruntime/__init__.py,
  onnxruntime/capi/_pybind_state.py,
  onnxruntime/capi/onnxruntime_pybind11_state.cpython-312-aarch64-linux-gnu.so.
  Python reports: module 'onnxruntime' has no attribute 'InferenceSession'. An empty
  onnxruntime folder imports as a namespace package with nothing in it.
  This is what uninstalling one of two ONNX Runtime wheels leaves behind. Both wheels
  own the same files, so removing one deletes the files of the other.

  Fix
    Reinstall the wheel you want, so its files are written again
        python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.30.0

Result: CUDAExecutionProvider is NOT in use (no session).
```

## A CPU-only wheel in a virtual environment

A second environment, `/cpuenv`, has only `onnxruntime==1.30.0`. It is examined from
outside with `--python`, so the pip commands name its interpreter by full path:

```text
$ ortdoctor --python /cpuenv/bin/python
Python      /cpuenv/bin/python (3.12.16, Linux aarch64, in a container)
Installed   onnxruntime 1.30.0
On disk     /cpuenv/lib/python3.12/site-packages/onnxruntime
Providers   AzureExecutionProvider, CPUExecutionProvider
Model       a one-node test model (y = x + x)
Session     asked for CUDAExecutionProvider, got CPUExecutionProvider
            said: Specified provider 'CUDAExecutionProvider' is not in available
            provider names.Available providers: 'AzureExecutionProvider,
            CPUExecutionProvider'
Driver      nvidia-smi not found

Problem: This ONNX Runtime build has no CUDA provider
  Installed: onnxruntime 1.30.0. It has no CUDA provider.
  Providers in this build: AzureExecutionProvider, CPUExecutionProvider.
  Asking for CUDAExecutionProvider on such a build gives a warning at most, and the
  session is created on the CPU.
  nvidia-smi was not found here either. The GPU wheel also needs an NVIDIA driver that
  this process can see (in Docker: docker run --gpus all).

  Fix
    Replace it with the GPU wheel. Do not install the two side by side
        /cpuenv/bin/python -m pip uninstall -y onnxruntime
        /cpuenv/bin/python -m pip install onnxruntime-gpu
    For Python 3.12 on Linux aarch64, PyPI has onnxruntime-gpu wheels from 1.29 on
    (glibc 2.34 or newer). All of them are built for CUDA 13, which needs driver 580 or
    newer. There is no wheel built for CUDA 12.

Result: CUDAExecutionProvider is NOT in use (CPUExecutionProvider).
[exit status 1]
```

The two printed lines were then run as printed. The CPU wheel left `/cpuenv`, the GPU wheel
arrived there, and the first environment kept its own wheel:

```text
$ /cpuenv/bin/python -m pip uninstall -y onnxruntime
[exit status 0]

$ /cpuenv/bin/python -m pip install onnxruntime-gpu
[exit status 0]

$ ls /cpuenv/lib/python3.12/site-packages | grep -i "^onnxruntime.*dist-info"
onnxruntime_gpu-1.32.0.dist-info
[exit status 0]

$ ls /usr/local/lib/python3.12/site-packages | grep -i '^onnxruntime.*dist-info'
onnxruntime_gpu-1.30.0.dist-info
[exit status 0]

$ ortdoctor --python /cpuenv/bin/python --no-verify | head -4
Python      /cpuenv/bin/python (3.12.16, Linux aarch64, in a container)
Installed   onnxruntime-gpu 1.32.0
On disk     /cpuenv/lib/python3.12/site-packages/onnxruntime
Providers   CUDAExecutionProvider, CPUExecutionProvider
[exit status 0]
```

## A Python with no GPU wheel

Python 3.10 on Linux aarch64, with the CPU wheel installed. PyPI has no `onnxruntime-gpu`
wheel for it, so the report prints no command, and the CPU wheel stays in place:

```text
$ ortdoctor
Python      /usr/local/bin/python3.10 (3.10.22, Linux aarch64, in a container)
Installed   onnxruntime 1.23.2
On disk     /usr/local/lib/python3.10/site-packages/onnxruntime
Providers   AzureExecutionProvider, CPUExecutionProvider
Model       a one-node test model (y = x + x)
Session     asked for CUDAExecutionProvider, got CPUExecutionProvider
            said: Specified provider 'CUDAExecutionProvider' is not in available
            provider names.Available providers: 'AzureExecutionProvider,
            CPUExecutionProvider'
Driver      nvidia-smi not found

Problem: This ONNX Runtime build has no CUDA provider
  Installed: onnxruntime 1.23.2. It has no CUDA provider.
  Providers in this build: AzureExecutionProvider, CPUExecutionProvider.
  Asking for CUDAExecutionProvider on such a build gives a warning at most, and the
  session is created on the CPU.
  nvidia-smi was not found here either. The GPU wheel also needs an NVIDIA driver that
  this process can see (in Docker: docker run --gpus all).
  PyPI has no onnxruntime-gpu wheel for Python 3.10 on Linux aarch64. On Linux aarch64
  its wheels are for Python 3.11 to 3.14 (releases 1.29 to 1.32). A newer Python is
  needed. So there is no GPU wheel to put in its place here.
  Keep the installed wheel until that changes. Uninstalling it would leave this
  environment without ONNX Runtime.

Result: CUDAExecutionProvider is NOT in use (CPUExecutionProvider).
[exit status 1]

$ python -m pip install onnxruntime-gpu
ERROR: Could not find a version that satisfies the requirement onnxruntime-gpu (from versions: none)
ERROR: No matching distribution found for onnxruntime-gpu
[exit status 1]

$ python -c "import onnxruntime; print(onnxruntime.__version__)" 2>/dev/null
1.23.2
[exit status 0]
```

