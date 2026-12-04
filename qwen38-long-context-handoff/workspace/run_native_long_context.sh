#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
  echo "usage: $0 RUN_ID" >&2
  exit 2
fi
run_id="$1"
pair="${PYPTO_PHYSICAL_PAIR:-4,5}"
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
requests="${PYPTO_LONG_CONTEXT_REQUEST_FILE:-$workspace/traffic/long-context-b2-p16416-o2/requests-measure-r1.json}"
contract="${PYPTO_LONG_CONTEXT_CONTRACT:-$workspace/contracts/long-context-b2-p16416-o2-contract.json}"
output="$workspace/long-context/native/$run_id"
[[ -f "$qwen/activate-env.sh" ]] || { echo "missing activation script: $qwen/activate-env.sh" >&2; exit 2; }
[[ -f "$requests" ]] || { echo "missing request file: $requests" >&2; exit 2; }
[[ -f "$contract" ]] || { echo "missing workload contract: $contract" >&2; exit 2; }
[[ ! -e "$output" ]] || { echo "refusing existing output: $output" >&2; exit 2; }
source "$qwen/activate-env.sh"
export PYPTO_MODEL_ADAPTER_PATH="$repo/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/qwen38_standalone_adapter.py"
export PYPTO_QWEN38_BATCH_SHAPE_IDENTITY=v2
export PYPTO_SIMULATOR_WORKSPACE_ROOT="${PYPTO_SIMULATOR_WORKSPACE_ROOT:-$(dirname "$workspace")}"
export PYPTO_SERVING_CACHE_DIR="$workspace/runtime-cache"
export PYPTO_CACHE_DIR="$workspace/runtime-cache/jit"
export PYPTO_CACHE=1
mkdir -p "$PYPTO_CACHE_DIR" "$(dirname "$output")"
cd "$qwen/pypto-serving-qwen3.8-27B"
python "$repo/.agents/skills/pypto-simulator/pypto-profile/scripts/run_standalone_workload.py" \
  --output "$output" \
  --base-url http://127.0.0.1:18081 \
  --startup-timeout 1800 \
  --request-timeout 3600 \
  --physical-device "$physical0" \
  --physical-device "$physical1" \
  --empty-preflight-seconds 60 \
  --empty-preflight-timeout "${PYPTO_TRAFFIC_PREFLIGHT_TIMEOUT_SECONDS:-180}" \
  --step-timing "$output/step-timing.jsonl" \
  --step-timing-warmup-per-feature 0 \
  --admission-target 2 \
  --admission-stabilization-seconds 0.05 \
  --admission-repeat \
  --request-file "$requests" \
  --workload-contract "$contract" \
  --request-concurrency 2 \
  --require-exact-completion \
  -- \
  ./run.sh \
    --model-root "$model_root" \
    --devices "$pair" \
    --tp 2 --dp 1 --ep 1 \
    --max-model-len 20000 \
    --long-prefill-token-threshold 2048 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 4 \
    --num-speculative-tokens 0 \
    --prefix-cache 0 \
    --host 127.0.0.1 \
    --port 18081 \
    --served-model-name qwen3.8-27B
