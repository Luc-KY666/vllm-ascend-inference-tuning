#!/usr/bin/env bash
set -euo pipefail

if (($# < 7 || $# > 8)); then
  echo "usage: $0 CELL BATCH QUERY PREFIX LEVEL CAPTURE_ORDINAL|auto REPEAT [PHASE]" >&2
  exit 2
fi
cell="$1"
batch="$2"
query="$3"
prefix="$4"
level="$5"
ordinal="$6"
repeat="$7"
phase="${8:-prefill}"
if [[ "$phase" != "prefill" && "$phase" != "decode" ]]; then
  echo "PHASE must be prefill or decode" >&2
  exit 2
fi
for value_name in batch query prefix level repeat; do
  value="${!value_name}"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "$value_name must be a non-negative integer" >&2
    exit 2
  fi
done
pair="${PYPTO_PHYSICAL_PAIR:-0,1}"
max_batched_tokens="${PYPTO_PROFILE_MAX_BATCHED_TOKENS:-16384}"
chunk_threshold="${PYPTO_PROFILE_CHUNK_THRESHOLD:-8192}"
if [[ ! "$chunk_threshold" =~ ^[1-9][0-9]*$ ]]; then
  echo "PYPTO_PROFILE_CHUNK_THRESHOLD must be a positive integer" >&2
  exit 2
fi
if ((prefix == 0)); then
  expected_ordinal=1
elif ((prefix <= 32)); then
  expected_ordinal=2
else
  expected_ordinal=$((2 + (prefix - 32 + chunk_threshold - 1) / chunk_threshold))
fi
if [[ "$ordinal" == "auto" ]]; then
  ordinal="$expected_ordinal"
elif [[ ! "$ordinal" =~ ^[1-9][0-9]*$ ]] || ((ordinal != expected_ordinal)); then
  echo "CAPTURE_ORDINAL mismatch: got $ordinal, expected $expected_ordinal for prefix=$prefix chunk_threshold=$chunk_threshold" >&2
  exit 2
fi
IFS=',' read -r physical0 physical1 <<< "$pair"
if [[ ! "$physical0" =~ ^[0-9]+$ || ! "$physical1" =~ ^[0-9]+$ || "$physical0" == "$physical1" ]]; then
  echo "PYPTO_PHYSICAL_PAIR must contain two distinct physical IDs" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${PYPTO_SIMULATOR_REPO:-$(cd "$script_dir/../.." && pwd)}"
qwen="${QWEN38_REPO_ROOT:?QWEN38_REPO_ROOT must be set}"
workspace="${PYPTO_LONG_CONTEXT_WORKSPACE:-$script_dir}"
model_root="${QWEN38_MODEL_ROOT:?QWEN38_MODEL_ROOT must be set}"
output="$workspace/profiles/$cell/r$repeat"
[[ ! -e "$output/collection_run.json" ]] || {
  echo "refusing completed output: $output" >&2
  exit 2
}
[[ ! -e "$output" ]] || {
  echo "refusing existing output: $output" >&2
  exit 2
}
source "$qwen/activate-env.sh"
export PYPTO_MODEL_ADAPTER_PATH="$repo/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/qwen38_standalone_adapter.py"
export PYPTO_QWEN38_BATCH_SHAPE_IDENTITY=v2
export PYPTO_SIMULATOR_WORKSPACE_ROOT="${PYPTO_SIMULATOR_WORKSPACE_ROOT:-$(dirname "$workspace")}"
export PYPTO_SERVING_CACHE_DIR="$workspace/runtime-cache"
export PYPTO_CACHE_DIR="$workspace/runtime-cache/jit"
export PYPTO_CACHE=1
export PYPTO_PROG_BUILD_DIR="$output/build"
mkdir -p "$PYPTO_CACHE_DIR"
cd "$qwen/pypto-serving-qwen3.8-27B"
python "$repo/.agents/skills/pypto-simulator/pypto-profile/scripts/run_serving_profile.py" \
  --output "$output" \
  --physical-device "$physical0" \
  --physical-device "$physical1" \
  --empty-preflight-seconds 60 \
  --empty-preflight-timeout "${PYPTO_PROFILE_PREFLIGHT_TIMEOUT_SECONDS:-180}" \
  --level "$level" \
  --topology-contract "$workspace/contracts/topology-target-tp2.json" \
  --capture-dispatch "target=$ordinal" \
  -- \
  env \
    ASCEND_RT_VISIBLE_DEVICES="$pair" \
    TASK_PHYSICAL_DEVICES="$pair" \
    TASK_DEVICE=0,1 \
    MODEL_ROOT="$model_root" \
    TP=2 DP=1 EP=1 \
    MAX_MODEL_LEN=20000 \
    MAX_NUM_BATCHED_TOKENS="$max_batched_tokens" \
    MAX_NUM_SEQS=4 \
    NUM_SPECULATIVE_TOKENS=0 \
    PREFIX_CACHE=0 \
    LONG_PREFILL_TOKEN_THRESHOLD="$chunk_threshold" \
    SERVED_MODEL_NAME=qwen3.8-27B \
    python "$repo/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/run_qwen38_batch_shape_profile.py" \
      --output "$output/direct-run.json" \
      --model-root "$model_root" \
      --batch "$batch" \
      --query-tokens "$query" \
      --prefix-tokens "$prefix" \
      --phase "$phase" \
      --max-model-len 20000 \
      --max-num-batched-tokens "$max_batched_tokens" \
      --max-num-seqs 4 \
      --long-prefill-token-threshold "$chunk_threshold"

python "$repo/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/scripts/audit_profile_capture.py" \
  --run-dir "$output" \
  --batch "$batch" \
  --query-tokens "$query" \
  --prefix-tokens "$prefix" \
  --phase "$phase" \
  --expected-ordinal "$ordinal"
