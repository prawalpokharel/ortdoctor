#!/bin/sh
# The recorded demo. Each step runs a command that ortdoctor printed in the step before.
#
# Run it as root in a throwaway Linux container that has Python 3.12 and ortdoctor
# installed, and nothing else. It installs and removes ONNX Runtime wheels with pip and
# writes to /etc/ld.so.conf.d, so do not run it on a machine you care about. Step 2
# downloads about 1.7 GB of NVIDIA wheels.
#
#     sh demo/linux-demo.sh > demo.log 2>&1
#
# linux-arm64.log beside this file is the output of one such run. pip is told to print
# nothing, so the log has only the commands, their exit status and what ortdoctor printed.
# In step 5 the log has terminal colour codes, because ONNX Runtime colours its own lines.

export PIP_QUIET=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_PROGRESS_BAR=off

DEMO_DIR=$(mktemp -d)
cd "$DEMO_DIR" || exit 1
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")

run() { echo; echo "\$ $*"; "$@"; echo "[exit status $?]"; }
runsh() { echo; echo "\$ $1"; sh -c "$1"; echo "[exit status $?]"; }

python -c "from ortdoctor.model import tiny_model; open('tiny.onnx', 'wb').write(tiny_model())"
cat > app.py <<'EOF'
import onnxruntime as ort
from ortdoctor import assert_providers

session = ort.InferenceSession(
    "tiny.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
assert_providers(session, "cuda")
EOF

echo "### 1. onnxruntime-gpu alone, no CUDA libraries"
runsh 'python -m pip install onnxruntime-gpu==1.30.0'
run ortdoctor

echo
echo "### 2. install the libraries with the command from step 1"
runsh 'python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0"'
run ortdoctor

echo
echo "### 3. the same libraries when another account owns their folder"
runsh "useradd alice && chown alice $SITE/nvidia"
runsh 'ortdoctor --no-verify | sed -n "/As root, add/,/other options/p"'
runsh "chown root $SITE/nvidia"

echo
echo "### 4. apply the loader cache fix from step 2"
runsh "ls -d $SITE/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig"
run ortdoctor

echo
echo "### 5. the check command and the Python helper on the same machine"
run ortdoctor check tiny.onnx --require cuda --quiet
run ortdoctor check tiny.onnx --require cpu
run cat app.py
run python app.py

echo
echo "### 6. install the CPU wheel on top"
runsh 'python -m pip install onnxruntime==1.30.0'
run ortdoctor

echo
echo "### 7. write the GPU files back, as printed in step 6"
runsh 'python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.30.0'
run ortdoctor

echo
echo "### 8. uninstall only the CPU wheel"
runsh 'python -m pip uninstall -y onnxruntime'
run ortdoctor
runsh 'python -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.30.0'
run ortdoctor --no-verify

echo
echo "### 9. a CPU-only wheel in its own environment"
runsh 'python -m venv /cpuenv && /cpuenv/bin/python -m pip install onnxruntime==1.30.0'
run ortdoctor --python /cpuenv/bin/python
run ortdoctor --no-session

echo
echo "### 10. run the two lines step 9 printed: they change /cpuenv and nothing else"
runsh '/cpuenv/bin/python -m pip uninstall -y onnxruntime'
runsh '/cpuenv/bin/python -m pip install onnxruntime-gpu'
runsh 'ls /cpuenv/lib/python3.12/site-packages | grep -i "^onnxruntime.*dist-info"'
runsh "ls $SITE | grep -i '^onnxruntime.*dist-info'"
runsh 'ortdoctor --python /cpuenv/bin/python --no-verify | head -4'

echo
echo "### 11. JSON for scripts"
runsh 'ortdoctor --json --no-verify | python -c "import json, sys; d = json.load(sys.stdin); print(d[\"ok\"], [f[\"code\"] for f in d[\"findings\"]])"'

echo
echo "### done"
