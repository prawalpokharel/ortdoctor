#!/bin/sh
# A second, short recording: Python 3.10 on Linux aarch64, for which PyPI has no
# onnxruntime-gpu wheel.
#
# Run it as root in a throwaway python:3.10-slim container on an aarch64 machine, with
# ortdoctor installed and nothing else.
#
#     sh demo/py310-demo.sh > demo.log 2>&1
#
# linux-arm64-py310.log beside this file is the output of one such run.

export PIP_QUIET=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_PROGRESS_BAR=off

run() { echo; echo "\$ $*"; "$@"; echo "[exit status $?]"; }
runsh() { echo; echo "\$ $1"; sh -c "$1"; echo "[exit status $?]"; }

echo "### 1. the CPU wheel on Python 3.10"
runsh 'python -m pip install onnxruntime'
run ortdoctor

echo
echo "### 2. pip finds no GPU wheel here either, and the CPU wheel is still in place"
runsh 'python -m pip install onnxruntime-gpu'
runsh 'python -c "import onnxruntime; print(onnxruntime.__version__)" 2>/dev/null'

echo
echo "### done"
