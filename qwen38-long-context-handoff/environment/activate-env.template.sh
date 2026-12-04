#!/usr/bin/env bash
# Source this file after replacing QWEN38_REPO_ROOT and QWEN38_MODEL_ROOT if needed.
_qwen38_root="${QWEN38_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
_qwen38_model="${QWEN38_MODEL_ROOT:-/data/disk/models/Qwen3.8-27B}"

source "${_qwen38_root}/.venv-py312/bin/activate"
export MODEL_ROOT="${_qwen38_model}"
export PTOAS_ROOT="${_qwen38_root}/.ptoas-v0.65"
export PYPTO_SERVING_CACHE_DIR="${PYPTO_SERVING_CACHE_DIR:-${_qwen38_root}/artifacts/runtime-cache}"
export PYPTO_PROG_BUILD_DIR="${PYPTO_PROG_BUILD_DIR:-${PYPTO_SERVING_CACHE_DIR}/build}"
export PYPTO_CACHE_DIR="${PYPTO_CACHE_DIR:-${PYPTO_SERVING_CACHE_DIR}/jit}"
export PYPTO_CACHE=1
mkdir -p "${PYPTO_PROG_BUILD_DIR}" "${PYPTO_CACHE_DIR}"
unset _qwen38_root _qwen38_model
