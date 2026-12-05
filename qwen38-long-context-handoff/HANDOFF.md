# Qwen3.8-27B Long-Context Simulator Handoff

Updated: 2026-12-04

This document hands the long-context validation to an agent on another Ascend machine. It is intentionally self-contained. Do not infer acceptance from old logs or scheduler replay.

## 1. Objective

Validate task-level sleep and causal-timewarp simulation for Qwen3.8-27B TP2 on this exact request:

```text
batch/concurrency = 2
input_tokens per request = 16416
output_tokens per request = 2
prefill policy = 32 + 8 x 2048
decode steps = 1
total scheduler steps = 10
max_num_batched_tokens = 4096
long_prefill_token_threshold = 2048
max_rows = 4096
```

The scalar performance contract is fixed:

```text
(kernel_name, ordered_input_shapes) -> scalar duration
```

No caller, rank, program, task/site, Q/P/B, scheduler timing, graph deadline, native wall time, or E2E residual may enter the scalar duration identity.

Acceptance requires sleep and causal-timewarp TTFT, TPOT, and E2EL to each be within 5% of the adjacent native bracket. Report all three timewarp acceleration definitions:

1. workload-only wall acceleration;
2. cold-total wall acceleration;
3. virtual-horizon / replay-wall acceleration.

## 2. Non-Negotiable Execution Policy

All polling and all stages must run synchronously in the active API/foreground call. Do not start `nohup`, background monitors, watchers, continuation scripts, or automatic stage transitions.

The required order is:

```text
clean lease
-> native discovery
-> exact profile train/holdout captures
-> manifest export
-> scalar model fit and independent holdout
-> exact trajectory closure audit
-> strict memory profile
-> strict sleep/timewarp plans
-> native-A
-> sleep
-> causal timewarp
-> native-B
-> accuracy and acceleration analysis
```

A preflight-only timeout may be retried. Once an output contains a collection/workload record, a failed or contaminated attempt must be marked invalid and audited before another attempt. Never kill, reset, or take over an external NPU process.

Formal native, profile, and sleep evidence requires a continuous 60-second empty-device lease, one stable process per physical device during the run, clean topology, exact completion, and no contamination. Shared-NPU timewarp is allowed only with explicit no-wait attestation; it does not relax native/profile/sleep requirements.

## 3. Current State

Repository:

```text
remote: origin/main
generic simulator base commit: 3f2ea77a13db0593a5ce3f6fb41baca1294a2385
handoff bundle: qwen38-long-context-handoff/ on origin/main
```

Clone `origin/main`, not the generic base commit by itself: checking out only `3f2ea77` omits this handoff bundle.

The generic `.agents/skills/pypto-simulator` is committed and pushed at that commit. This handoff bundle now tracks the Qwen3.8 specialization, minimal workspace inputs, memory-profile template, serving patch, and environment bootstrap under:

```text
qwen38-long-context-handoff/
```

The original working copy was moved into `qwen38-long-context-handoff/skill/pypto-simulator-qwen38/`. The bundle intentionally omits the old unattended discovery/watcher entry points because this experiment is foreground-only.

Completed evidence on the old machine:

- pair `5,7`: Q2048 baseline x3 plus independent position-14368 holdout;
- pair `4,5`: Q2048 baseline x3 plus independent position-14368 holdout;
- pair57 model has 77 exact kernel shapes, zero low-confidence shapes, and no interpolation;
- pair57 independent holdout: 77/77 exact coverage, no missing shape, duration-weighted absolute relative error `0.464285%`;
- scheduler replay confirms `32 + 8 x 2048 + decode`, but remains `diagnostic_only`;
- generic tests: `164 passed, 3 subtests passed`;
- Qwen3.8 specialization tests: `29 passed`.

Not completed:

- no accepted full-trajectory model containing Q32, Q2048, and decode-at-P16416;
- no accepted long-context memory profile;
- no strict-ready full-trajectory sleep plan;
- no causal-timewarp long request;
- no adjacent native-A/sleep/timewarp/native-B bracket;
- no final TTFT/TPOT/E2EL error or acceleration result.

The old pair45/pair57 duration evidence must not be mixed with captures from a new physical pair. It is reference evidence only on another machine. Select one clean TP2 pair on the new machine and keep native discovery, all profile train/holdout captures, model fitting, memory evidence, sleep, timewarp, native-A, and native-B on that same pair.

The final pair `0,7` attempt on the old machine never started NPU work. NPU 0 became occupied by external PID `2378282`; there is no accepted pair07 artifact.

## 4. Source Modifications

### 4.1 Generic simulator repository

The generic simulator implementation is fully represented by commit `3f2ea77a13db0593a5ce3f6fb41baca1294a2385`. It changes 103 files under `.agents/skills/pypto-simulator/` and is the source of truth for the scalar kernel-shape model, profile/export tools, strict sleep plan, causal timewarp, traffic evidence, closure audits, tests, and acceleration analysis. Do not reconstruct those changes manually; cloning this repository includes the exact implementation. Inspect it with:

```bash
git show --stat 3f2ea77a13db0593a5ce3f6fb41baca1294a2385
git diff 6d5398ab44d1b0581ec8c68cf547d79b62c03fed..3f2ea77a -- .agents/skills/pypto-simulator
```

The model-specific implementation was added separately and is now stored in this bundle at `skill/pypto-simulator-qwen38/`. It contains the Qwen3.8 standalone adapter, B/Q/P shape-suite builders, scheduler replay, exact-memory builder, profile launcher, and 29 passing specialization tests.

### 4.2 Qwen3.8 serving source

The clean source base is commit `34add348af63e2b6288557b3d5c1f7ae6bc145af`. There are exactly two modified tracked source files, supplied as `patches/qwen38-serving-simulator.patch`:

1. `pypto-serving-qwen3.8-27B/serving/api.py`: when the public error is `Batch scheduler stopped`, append `engine.scheduler.error` to the HTTP 500 detail. This preserves the real scheduler exception for fail-closed diagnosis; it does not alter scheduling or model execution.
2. `pypto-serving-qwen3.8-27B/serving/runtime.py`: replace unordered `self.free_slots.pop()` with `min(self.free_slots)` followed by `remove`. This makes request-slot allocation deterministic, which is required for stable scheduler feature and memory identity.

The patch is 7 insertions and 2 deletions. Apply and verify it from the clean Qwen clone root:

```bash
git apply --check /path/to/vllm-ascend-inference-tuning/qwen38-long-context-handoff/patches/qwen38-serving-simulator.patch
git apply /path/to/vllm-ascend-inference-tuning/qwen38-long-context-handoff/patches/qwen38-serving-simulator.patch
git diff --check
git diff --stat
```

Expected `git diff --stat`:

```text
pypto-serving-qwen3.8-27B/serving/api.py     | 6 +++++-
pypto-serving-qwen3.8-27B/serving/runtime.py | 3 ++-
2 files changed, 7 insertions(+), 2 deletions(-)
```

No other Qwen serving source file was modified. `activate-env.sh`, generated artifacts, caches, venvs, and the `pypto-pinned/` checkout were external/untracked runtime assets, not additional serving-source edits.

### 4.3 PyPTO and Simpler source

There are no local PyPTO or Simpler source modifications. Reproduce them solely from these pins:

```text
PyPTO:   98752784548b777b2377a9084411c3716eb341d6
Simpler: c1f89ea431f5306f78c0e4ab9573c829756d7f1e
pto-isa: 418de18dde8fa33773dc5c384fdfe5506463b628
```

PyPTO submodules `3rdparty/libbacktrace` and `3rdparty/msgpack-c` must also remain at the commits listed below. A dirty PyPTO checkout is a different runtime identity and must not be used for this handoff.

### 4.4 Bundled runner changes

The bundled copies of `run_native_long_context.sh` and `run_profile_cell.sh` differ intentionally from the old workspace copies:

- repository, Qwen source, checkpoint, and workspace paths are configurable through environment variables;
- both resolve the bundled Qwen3.8 adapter without installing it into `.agents/skills`;
- the native runner now passes `--workload-contract` and fails early if the contract is absent;
- generated outputs remain refused when their destination already exists.

These changes are launch plumbing only. They do not change the model, scheduler dimensions, traffic request, capture level, or scalar duration identity.

## 5. Known Bugs and Traps

### 5.1 Incorrect jq boolean default

Do not use:

```bash
jq -r '.device_lease.contaminated // true' workload.json
```

In jq, `false // true` evaluates to `true`. This bug incorrectly invalidated two otherwise clean pair45 workloads. Because they now have `INVALIDATED.json`, do not resurrect them under the current evidence policy.

Use an explicit acceptance predicate:

```bash
jq -e '
  .evidence_eligible == true and
  .device_preflight.status == "empty" and
  .device_preflight.required_stability_seconds >= 60 and
  .device_lease.contaminated == false and
  .device_lease.lease_changed == false and
  (.device_lease.errors | length) == 0 and
  .metrics.requests.completed == 2 and
  .metrics.requests.errors == 0 and
  .metrics.requests.cancelled == 0
' workload.json
```

For profile captures use:

```bash
jq -e '
  .returncode == 0 and
  .child_returncode == 0 and
  .topology_audit.supported == true and
  .npu_monitor.device_preflight.status == "empty" and
  .npu_monitor.device_preflight.required_stability_seconds >= 60 and
  .npu_monitor.contaminated == false and
  .npu_monitor.lease_changed == false and
  (.npu_monitor.errors | length) == 0
' collection_run.json
```

### 5.2 Native workload contract binding

The historical workspace copy of `run_native_long_context.sh` did not pass `--workload-contract`. The runner shipped in this bundle is fixed and passes:

```bash
--workload-contract "$contract" \
```

Do not replace the bundled runner with the historical copy. The long request has its own contract, `workspace/contracts/long-context-b2-p16416-o2-contract.json`; it must never be bound to `uneven-traffic-contract-v2.json`, which describes only the separate B2/B4/B8 uneven suite. The three materialized long request files carry the long contract and manifest identities for discovery, native-A, and native-B. Without exact binding, `record_native_traffic_run.py` may produce a record, but `build_traffic_evidence.py` rejects the source workload.

### 5.3 Do not reuse prior orchestration snippets

The prior interactive foreground shell was exploratory and had three defects:

- the jq boolean bug above;
- a hard-coded pair57 model/control manifest, which violates same-pair evidence on a new pair;
- incomplete sleep/timewarp launch commands without the required child serving command.

Use the generic launchers' `--help`, existing accepted short-context bracket artifacts, and the contracts in this document. Do not copy the old one-shot shell from terminal history.

### 5.4 Q8192 is invalid for this configuration

Q8192 required `max_rows=16384` and failed memory admission. Do not retry it. The admitted long-context policy is exact Q2048 with `max_rows=4096`.

### 5.5 Scheduler replay is diagnostic only

The replay JSON is useful for enumerating the ten expected feature states. It is not native evidence, latency evidence, memory evidence, or acceptance evidence.

## 6. Files Required on the New Machine

### 6.1 Required source and model files

1. Clone this repository with `qwen38-long-context-handoff/` present. Commit `3f2ea77a13db0593a5ce3f6fb41baca1294a2385` must be an ancestor because it contains the generic simulator implementation.
2. Clone Qwen3.8 serving source and detach at the exact clean base:

   ```bash
   git clone <Qwen3.8-27B repository URL> Qwen3.8-27B
   git -C Qwen3.8-27B checkout --detach 34add348af63e2b6288557b3d5c1f7ae6bc145af
   ```

   Do not copy the old source tree. `environment/bootstrap_pypto_env.sh` applies the two-file patch from this bundle.
3. Provide the Qwen3.8-27B checkpoint. The old path was `/data/disk/models/Qwen3.8-27B/`, and the directory is approximately 56 GB. Set `QWEN38_MODEL_ROOT` when the new path differs.
4. PTOAS is not part of the PyPTO source tree; it is the binary assembler used by PyPTO after code generation. It does not need to be transferred manually. The bootstrap downloads the public v0.65 aarch64 release and verifies it before installation:

   ```text
   URL: https://github.com/hw-native-sys/PTOAS/releases/download/v0.65/ptoas-0.65-cp310-cp310-manylinux_2_34_aarch64.whl
   SHA256: aea205361edd3d4e916b2c1353112fbcf2d1588c62cdf905c9f30856d4ecb744
   ```

   The installed `ptoas` command must print `ptoas 0.65`.
5. PyPTO is cloned automatically by the bootstrap at commit `98752784548b777b2377a9084411c3716eb341d6` with recursive submodules:

   ```text
   runtime/Simpler:       c1f89ea431f5306f78c0e4ab9573c829756d7f1e
   runtime pto-isa pin:   418de18dde8fa33773dc5c384fdfe5506463b628
   3rdparty/libbacktrace: 6f8310e238fc3ce68f42f391cbe93fd156bb2c23
   3rdparty/msgpack-c:    919908742b4fdbc575e77fe1a8657e70c9573c44
   ```
6. Do not transfer `.venv-py312`, `.ptoas-v0.65`, PyPTO build directories, runtime caches, or editable-install metadata. Rebuild them from source and the wheel.
7. The other server uses the same Docker image, so no driver/CANN installation is expected. Still attest the runtime identity before NPU work and stop if it differs:

   ```text
   architecture: aarch64
   device: Ascend 910B3
   CANN: /usr/local/Ascend/cann-8.5.1
   driver package: 25.5.1
   firmware: 7.8.0.6.201
   ```

   A different identity requires full recapture and must not reuse old duration or memory evidence.

### 6.1.1 Sleep communication capability gate

The runtime identity above is necessary but not sufficient for sleep/timewarp. Qwen3.8 TP2 uses the pinned PyPTO a2a3 communication-window implementation. During communication-window setup it may allocate a physical VMM window and call:

```text
aclrtMemExportToShareableHandleV2
aclrtMemImportFromShareableHandleV2
```

These handles are exchanged between the rank child processes on the **same host**. This is not a supported cross-host serving path. The sleep virtual-memory interposer only virtualizes the profiled weight/KV allocation lifecycle through `rtMalloc`; it does not virtualize Fabric V2 physical-window allocation, shareable-handle export/import, or HCCL communication-window setup.

Before attempting sleep or causal timewarp on a new machine, run a clean native TP2 startup on the selected physical pair and inspect the runtime log. The machine is eligible only if communication-window setup succeeds, or the pinned runtime explicitly logs the expected fallback:

```text
Fabric V2 unsupported; using VMM IPC windows
```

A device-side failure at `aclrtMemExportToShareableHandleV2`/`rtMemExportToShareableHandleV2`, an unsupported return code that is not classified as `ACL_ERROR_RT_FEATURE_NOT_SUPPORT`, or a failure during Fabric/IPC window import is a hard capability failure. Do not bypass it by removing the export call, disabling the memory audit, reusing another machine's memory profile, or marking the sleep run accepted. First align the CANN/driver/firmware/runtime combination or use a PyPTO runtime that provides a validated VMM-IPC fallback. If neither path is supported, this machine cannot run formal sleep/timewarp for this workload.

The handoff does not include an accepted long-context memory profile or runnable strict sleep plan. Native discovery and the communication capability gate must pass before those artifacts can be generated.

### 6.2 Required minimal workspace files

All small inputs are tracked under this bundle:

```text
qwen38-long-context-handoff/
  skill/pypto-simulator-qwen38/
  workspace/contracts/topology-target-tp2.json
  workspace/contracts/uneven-traffic-contract-v2.json
  workspace/contracts/long-context-b2-p16416-o2-manifest.json
  workspace/contracts/long-context-b2-p16416-o2-contract.json
  workspace/discovery/long-context-b2-p16416-o2-exact-q2048-replay.json
  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r1.json
  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r2.json
  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r3.json
  workspace/run_native_long_context.sh
  workspace/run_profile_cell.sh
  memory-profile/qwen38-memory-profile-v2.json
  patches/qwen38-serving-simulator.patch
  environment/bootstrap_pypto_env.sh
  environment/activate-env.template.sh
```

The memory JSON is a schema/code-ABI template only. New strict memory totals must come from a clean native workload on the selected new-machine pair. For generated evidence, copy `workspace/` to a large external disk and point `PYPTO_LONG_CONTEXT_WORKSPACE` at that copy; do not write multi-GB profiles into the Git checkout.

Current payload SHA256 values:

```text
2ac3a67dab74ee7bad3d6ba0e9cd4262181a50da330a08381b50677cdc4a33dc  workspace/contracts/uneven-traffic-contract-v2.json
a62d7ee54084373c9aa8952485a25813d03c295ef51131f994884b6aae53db3c  workspace/contracts/topology-target-tp2.json
14e6b237c4d9d94a990c01e24774ac11b2186f74b3f257604241e8939d78c3ae  workspace/contracts/long-context-b2-p16416-o2-manifest.json
eb300a058f8a0a72d9697c62b9513e7236c795165d6a30eba1a78818bbee3e33  workspace/contracts/long-context-b2-p16416-o2-contract.json
2eca550140ccdf67dc4ff951cf45553fccbcd0ad9a1e731dc70df5abe074987c  workspace/discovery/long-context-b2-p16416-o2-exact-q2048-replay.json
c9599678bcdbe111001186e190a46c23d2bd14e6bde8321664456e7068b3e3ee  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r1.json
0718e9ff99fb35ffd2a405fe385c6fb4ce1c8c5e2a98618cbc087a5d1123dac5  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r2.json
f4fd2f96e70a143bcdd84014e03412039b9c3a36a1a15a133f7b07d8114d7575  workspace/traffic/long-context-b2-p16416-o2/requests-measure-r3.json
3640cd56340ecabdf5e5a11da24978fa3391712fa909a97ffd8a9e53ecc0ef29  workspace/run_native_long_context.sh
e449c9348e1ec31b45e24bbbdafac769cdfac5756c35346c5d5020e052f451b4  workspace/run_profile_cell.sh
92495231043f3aa19105a2ef20a52ed392400e49f307f08896c5a98524519308  memory-profile/qwen38-memory-profile-v2.json
ccbcc1a004f3ba0b22303bff7f709c1ae6d3c6a5663b41a22b3a87be156bc9a5  patches/qwen38-serving-simulator.patch
```

The two contract identities are intentionally distinct:

```text
long-context workload_contract_sha256: f012a9710a0b21634b110e5c5d65cf9ab75c0783aea6ebdb2b823d451aebc9ad
uneven B2/B4/B8 workload_contract_sha256: abf48fea96087c1736719441105990a78a16f94f42f1d0d69f205311d3019980
```

Each internal canonical identity differs from its contract file SHA256 and must match the corresponding materialized request file.

### 6.3 Optional historical evidence

Only copy these if the new agent needs to audit old pair57 results:

```text
manifests/pair57-q2048/
models/pair57-q2048-exact/
profiles/auto-q2048-20261202T191709Z-pair57-baseline/r1/
profiles/auto-q2048-20261202T191709Z-pair57-baseline/r2/
profiles/auto-q2048-20261202T191709Z-pair57-baseline/r3/
profiles/auto-q2048-20261202T191709Z-pair57-holdout/r1/
```

Raw accepted profiles are large. They are not required to run on a new pair and must not be included in the new pair's fit.

### 6.4 Do not transfer

Do not transfer these as runnable evidence:

```text
workspace/logs/native-discovery-*.log
workspace/preflight-attempts/
workspace/long-context/native/* with INVALIDATED.json
workspace/profiles/* with INVALIDATED.json, NOT_STARTED.json, or CANDIDATE_ONLY.json
workspace/runtime-cache/
old .pid files
old monitor/watcher state
merged Perfetto JSON
```

Do not copy the full 48 GB workspace unless preserving it as a read-only archive. Approximate old workspace composition:

```text
profiles: 47 GB
manifests: 1.4 GB
models: 344 KB
logs: 8.7 MB
long-context attempts: 18 MB
contracts + discovery + traffic: under 1 MB
```

## 7. Migration

No small experiment file requires a separate transfer anymore. Clone this Git repository to obtain the generic simulator and the complete `qwen38-long-context-handoff/` payload. Clone the Qwen source separately at its pinned commit. PyPTO, Simpler, pto-isa, Python, and PTOAS are fetched by the environment bootstrap.

The only non-Git input is the model checkpoint, approximately 56 GB. Make it available at a local path and set `QWEN38_MODEL_ROOT`. Do not copy old venvs, PyPTO build output, runtime caches, profile output, or physical-pair evidence.

## 8. Environment Setup on the New Machine

The Docker image is the same, so use its existing CANN/driver stack. From inside that image:

```bash
# 1. Clone the simulator repository containing this bundle.
git clone git@github.com:Luc-KY666/vllm-ascend-inference-tuning.git
export REPO="$PWD/vllm-ascend-inference-tuning"

# 2. Clone only clean Qwen serving source; do not copy the old working tree.
git clone https://github.com/co-agent-serving/Qwen3.8-27B.git
export QWEN38_REPO_ROOT="$PWD/Qwen3.8-27B"
git -C "$QWEN38_REPO_ROOT" checkout --detach \
  34add348af63e2b6288557b3d5c1f7ae6bc145af

# 3. Install the same uv version used to create the old environment.
curl -LsSf https://astral.sh/uv/0.13.9/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version  # must print: uv 0.13.9

# 4. Build Python 3.12, PyPTO, Simpler, pto-isa and PTOAS from pinned inputs.
"$REPO/qwen38-long-context-handoff/environment/bootstrap_pypto_env.sh" \
  "$QWEN38_REPO_ROOT"
```

The bootstrap performs all of the following:

- downloads CPython 3.12.16 through uv and creates `.venv-py312`;
- installs the Qwen requirements at their pinned versions;
- clones PyPTO commit `9875278` recursively;
- builds and editable-installs Simpler commit `c1f89e` and PyPTO from source;
- resolves pto-isa pin `418de18` through the Simpler build;
- downloads the public PTOAS v0.65 cp310 aarch64 wheel and verifies SHA256 before creating `.ptoas-v0.65` with the image's `/usr/bin/python3.10`;
- applies `patches/qwen38-serving-simulator.patch` to the clean Qwen clone;
- installs a path-independent `activate-env.sh` and checks package versions.

The Qwen environment intentionally keeps `numpy==1.26.4` from the serving requirements even though PyPTO package metadata advertises `numpy>=2.0`; PyPTO is therefore installed with `--no-deps`. This matches the working environment and prevents the installer from silently upgrading the serving ABI.

Expected package identity:

```text
Python 3.12.16
uv 0.13.9
torch 2.10.0
numpy 1.26.4
fastapi 0.136.3
pydantic 2.13.5
safetensors 0.8.0
transformers 5.14.1
uvicorn 0.53.0
pypto 0.1.0 editable from pypto-pinned
simpler 0.1.0 editable from pypto-pinned/runtime
PTOAS 0.65
```

Create the small Python 3.11 environment used only for generic offline tools and tests:

```bash
uv venv --python 3.11.14 "$REPO/.venv-simulator"
uv pip install --python "$REPO/.venv-simulator/bin/python" pytest==9.1.1
```

Place generated evidence outside the Git checkout:

```bash
export WS=/data/disk/$USER/pypto-simulator-workspaces/qwen38/uneven-long-v1
mkdir -p "$(dirname "$WS")"
cp -a "$REPO/qwen38-long-context-handoff/workspace" "$WS"

export PYPTO_SIMULATOR_REPO="$REPO"
export QWEN38_MODEL_ROOT=/path/to/Qwen3.8-27B-checkpoint
export PYPTO_LONG_CONTEXT_WORKSPACE="$WS"
export PYPTO_SIMULATOR_WORKSPACE_ROOT="$(dirname "$WS")"
source "$QWEN38_REPO_ROOT/activate-env.sh"
```

Before NPU work, run both test groups:

```bash
"$REPO/.venv-simulator/bin/python" -m pytest \
  "$REPO/.agents/skills/pypto-simulator/pypto-profile/tests" \
  "$REPO/.agents/skills/pypto-simulator/pypto-latency-model/tests" \
  "$REPO/.agents/skills/pypto-simulator/pypto-emulate/tests" \
  "$REPO/.agents/skills/pypto-simulator/pypto-timewarp/tests"

source "$QWEN38_REPO_ROOT/activate-env.sh"
python -m pytest \
  "$REPO/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/tests"
```

Record `npu-smi info`, driver/CANN versions, all git SHAs, checkpoint identity, PTOAS identity, package versions, and generated-source hashes in the new run status before capture. Confirm the Qwen clone has exactly the two expected patched source files and the PyPTO checkout is clean.

## 9. New-Machine Runbook

### 9.1 Select and freeze one physical pair

Inspect all devices. Do not assume logical IDs match the old machine. Pick a pair that can remain exclusively empty for at least 60 seconds and has sufficient HBM.

Set it once:

```bash
export PAIR=0,7  # example only
export PAIR_TAG=07
```

Do not switch pairs after the first accepted native discovery. If the pair is lost during a started capture, invalidate the attempt and wait for the same pair. If the entire series must move, restart native discovery and every train/holdout capture on the new pair.

### 9.2 Native discovery

The bundled native runner already includes the required `--workload-contract` argument:

```bash
WS="${PYPTO_LONG_CONTEXT_WORKSPACE:?PYPTO_LONG_CONTEXT_WORKSPACE must be set}"
RUN_ID="native-discovery-pair${PAIR_TAG}-$(date -u +%Y%m%dT%H%M%SZ)"
PYPTO_LONG_CONTEXT_REQUEST_FILE="$WS/traffic/long-context-b2-p16416-o2/requests-measure-r1.json" \
PYPTO_PHYSICAL_PAIR="$PAIR" \
PYPTO_TRAFFIC_PREFLIGHT_TIMEOUT_SECONDS=0 \
  "$WS/run_native_long_context.sh" "$RUN_ID"
```

`0` means wait in the foreground rather than time out. If the runner version rejects zero, use a long finite timeout inside an explicit foreground retry loop. Do not background it.

Audit `workload.json` with the explicit predicate from section 5.1. Also require:

```text
2 completed requests
16416 prompt tokens per request
2 output tokens per request
10 scheduler rows
prefill calls = 9
prefill tokens = 32832
max_prefill_chunk = 2048
max_actual_rows = 4096
max_allocated_rows = 4096
```

Treat this run as discovery and exact memory evidence, not native-A.

### 9.3 Reprofile every Q2048 position context on the selected pair

`qwen_paged_attention_aic/aiv` keeps one operator identity but has exact value-dependent latency points. The admitted trajectory therefore needs all eight Q2048 positions, not one P32 scalar reused at P14368. Use level 4, exact-only, and skip merged visualization:

```bash
export PYPTO_PHYSICAL_PAIR="$PAIR"
export PYPTO_PROFILE_MAX_BATCHED_TOKENS=4096
export PYPTO_PROFILE_CHUNK_THRESHOLD=2048
export PYPTO_PROFILE_PREFLIGHT_TIMEOUT_SECONDS=0
export PYPTO_PROFILE_SKIP_MERGED_SWIMLANE=1

for prefix in 32 2080 4128 6176 8224 10272 12320 14368; do
  CELL="pair${PAIR_TAG}-q2048-p${prefix}-train"
  for r in 1 2 3; do
    "$WS/run_profile_cell.sh" "$CELL" 2 2048 "$prefix" 4 auto "$r" prefill
    # Audit collection_run.json and profile_capture_audit.json immediately.
  done
  "$WS/run_profile_cell.sh" \
    "pair${PAIR_TAG}-q2048-p${prefix}-holdout" \
    2 2048 "$prefix" 4 auto 1 prefill
done
```

`run_profile_cell.sh` computes the target ordinal from prefix and chunk policy and rejects a mismatched explicit ordinal before NPU initialization. The post-run audit requires the unique captured target row to match ordinal, position, token count, phase, end position, and slot signature. P14368 is ordinal 9 under `32 + 7x2048` preconditioning. Historical artifacts labeled P14368 but capturing ordinal 2 are invalid.

### 9.4 Capture Q32 and decode exact shapes

Q32 intermediate prefill, target dispatch ordinal 1:

```bash
CELL="pair${PAIR_TAG}-q32-train"
for r in 1 2 3; do
  "$WS/run_profile_cell.sh" "$CELL" 2 32 0 4 auto "$r" prefill
done
```

Decode at P16416, target dispatch ordinal 10:

```bash
CELL="pair${PAIR_TAG}-decode-p16416-train"
for r in 1 2 3; do
  "$WS/run_profile_cell.sh" "$CELL" 2 1 16416 4 auto "$r" decode
done
```

For a truly independent full-trajectory holdout, capture one additional Q32 and one additional decode workload under separate holdout cell names and exclude both from fitting:

```bash
"$WS/run_profile_cell.sh" "pair${PAIR_TAG}-q32-holdout" 2 32 0 4 auto 1 prefill
"$WS/run_profile_cell.sh" "pair${PAIR_TAG}-decode-p16416-holdout" 2 1 16416 4 auto 1 decode
```

The generic contract requires at least three independent clean train workloads per fitted shape group. Repetitions within one dispatch are samples, not independent workloads.

### 9.5 Export manifests

For every accepted capture, select the exact captured `target` row from `standalone_dispatches.jsonl`. Use its `capture_dirs[0]` for rank0 and its `features` object. Export with:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-profile/scripts/export_runtime_profile.py" \
  --capture-dir "$CAPTURE_DIR" \
  --model-family qwen38 \
  --model-id qwen3.8-27B \
  --phase "$PHASE" \
  --program target \
  --workload-id "$UNIQUE_WORKLOAD_ID" \
  --features-json "$FEATURES_JSON" \
  --require-level4 \
  --separate-kernel-profile \
  --output "$MANIFEST_DIR"
```

Export train and holdout manifests separately. Preserve raw level-4 records, deps, name map, dispatch identity, collection record, topology audit, and source hashes. Merged Perfetto JSON is not required.

### 9.6 Fit and validate the scalar model

Fit only the selected pair's Q2048 position-context/Q32/decode train kernel profiles. Every exact context point needs three independent workloads; holdouts remain excluded:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-latency-model/scripts/fit_kernel_latency_models.py" \
  --manifest <three train manifests for every admitted Q2048 position> \
  --manifest <q32-train-r1/kernel_profile.json> \
  --manifest <q32-train-r2/kernel_profile.json> \
  --manifest <q32-train-r3/kernel_profile.json> \
  --manifest <decode-train-r1/kernel_profile.json> \
  --manifest <decode-train-r2/kernel_profile.json> \
  --manifest <decode-train-r3/kernel_profile.json> \
  --min-samples 3 \
  --min-workloads 3 \
  --require-environment-evidence \
  --output <pair-model/kernel_model_manifest.json>
```

Do not pass `--enable-collinear-shape-interpolation`. Validate all independent holdouts:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-latency-model/scripts/validate_kernel_profile_model.py" \
  --model <pair-model/kernel_model_manifest.json> \
  --profile <one holdout manifest for every admitted Q2048 position> \
  --profile <q32-holdout/kernel_profile.json> \
  --profile <decode-holdout/kernel_profile.json> \
  --output <pair-model/holdout-validation.json>
```

Require zero missing shapes and no extrapolation. Investigate any low-confidence group before plan construction.

### 9.7 Full trajectory closure

Before building a strict plan, prove all ten states are covered:

```text
step 1: B2/Q32/P0 prefill
steps 2-9: B2/Q2048 at positions 32..14368
step 10: B2/Q1 decode at P16416
```

Audit:

- exact kernel-name + ordered-input-shape operator lookup and exact adapter latency-context lookup for every modeled child;
- no interpolation or extrapolation;
- compiled child closure;
- TP collective classification and both-rank lifecycle;
- no opaque data+wait child;
- static reachability for inactive compiled children;
- exact control output ABI;
- memory/runtime identity match;
- no zero-duration modeled work.

`build_simulation_plan.py` accepts one control profile manifest. Do not simply point it at an old pair57 Q2048 manifest. Materialize a same-pair control manifest/feature variant set covering Q32, Q2048, and decode, or add a validated merge step using the generic manifest schema. This remains an engineering task at handoff and must fail closed if the plan cannot represent all three feature families.

### 9.8 Strict memory profile

Build from the accepted native discovery workload:

```bash
python "$REPO/qwen38-long-context-handoff/skill/pypto-simulator-qwen38/build_qwen38_memory_profile.py" \
  --base-profile <qwen38-memory-profile-v2.json> \
  --workload <native-discovery/workload.json> \
  --workload-id <native-discovery-id> \
  --output <pair-memory-profile.json>
```

Require `strict_ready=true`, TP2/DP1/EP1, max model length 20000, max batched tokens 4096, request concurrency 2, both logical ranks, clean lease, and exact native admission metrics.

### 9.9 Build strict sleep and causal-timewarp plans

Build sleep with exact model evidence:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-emulate/scripts/build_simulation_plan.py" \
  --profile-manifest <same-pair-full-trajectory-control-manifest.json> \
  --model-manifest <pair-model/kernel_model_manifest.json> \
  --output <sleep-plan-dir> \
  --backend a2a3 \
  --enable-feature-dispatch \
  --strict \
  --require-baseline-confidence
```

Build causal timewarp from the strict sleep plan:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-timewarp/scripts/build_timewarp_plan.py" \
  --sleep-plan <sleep-plan-dir/simulation_plan.json> \
  --output <timewarp-plan.json> \
  --aic-clusters 20
```

Do not provide native graph timing, step wall timing, graph deadlines, E2E residuals, or artificial padding to make the timewarp plan pass. The timewarp frontier must come only from modeled child durations and preserved causal control.

### 9.10 Formal adjacent bracket

Run synchronously on the same pair:

```text
native-A -> strict sleep -> causal timewarp -> native-B
```

Use identical request payloads, admission target/repeat, concurrency, scheduler config, topology, checkpoint, and runtime identity in every mode. Preserve contract-round provenance as follows:

```text
discovery: measure round 1
native-A, sleep, timewarp: measure round 2
native-B: measure round 3
```

The three materialized files have identical B2/P16416/O2 payloads and differ only in contract round metadata. Set `PYPTO_LONG_CONTEXT_REQUEST_FILE` explicitly for each mode. The sleep and timewarp launchers require a child serving/workload command after `--`; do not invoke the launcher alone.

Each mode must produce a `workload.json` with the same exact-completion checks. Sleep also needs strict audit and memory audit. Timewarp needs trace, snapshot, no-wait attestation, zero coverage misses, and zero deadline overruns.

After discovery, native-A, and native-B are available, record each native run and build traffic evidence from all three independent runs:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-profile/scripts/record_native_traffic_run.py" ...

python "$REPO/.agents/skills/pypto-simulator/pypto-profile/scripts/build_traffic_evidence.py" \
  --contract "$WS/contracts/long-context-b2-p16416-o2-contract.json" \
  --native-run <discovery/native-run.json> \
  --native-run <native-A/native-run.json> \
  --native-run <native-B/native-run.json> \
  --output <traffic-evidence.json>
```

The contract binding fix in section 5.2 is required for this to pass.

### 9.11 Accuracy and acceleration

For each request, take:

```text
TTFT = response.metrics.ttft_ms
TPOT = response.metrics.tpot_ms
E2EL = request.wall_duration_ms
```

Use the midpoint of adjacent native-A/native-B for each aggregate metric as the native reference unless the generic acceptance tool specifies a stricter bracket rule. Also report native drift. For mode `M`:

```text
relative_error(M, metric) = abs(M - native_reference) / native_reference
```

Require all six sleep/timewarp metric errors to be at most `0.05`. If not, diagnose in this order:

1. exact shape and feature-family mismatch;
2. missing/unmodeled child or collective misclassification;
3. wrong task dependency/critical path;
4. wrong scalar estimator or thermal/environment drift;
5. scheduler/control mismatch;
6. memory identity mismatch;
7. timewarp frontier/deadline overrun.

Never correct accuracy with native wall timing, graph deadlines, step timing, E2E residual fitting, or manual padding.

Compute timewarp acceleration with:

```bash
python "$REPO/.agents/skills/pypto-simulator/pypto-emulate/scripts/analyze_timewarp_acceleration.py" \
  --native-workload <native-A/workload.json> \
  --timewarp-workload <timewarp/workload.json> \
  --timewarp-trace <timewarp/trace.jsonl> \
  --output <timewarp-acceleration.json>
```

Wall time is post-run efficiency evidence only. It must not feed duration lookup or the virtual clock.

## 10. Evidence That Must Remain Rejected

Do not reuse any artifact associated with:

```text
RuntimeError: physical device lease was contaminated
timed out waiting for stable empty physical NPUs
graph/step wall timing cannot drive a causal timewarp plan
Q8192 memory admission failure
INVALIDATED.json
NOT_STARTED.json
CANDIDATE_ONLY.json
diagnostic_only scheduler replay as acceptance evidence
```

The two old pair45 native workloads that look clean internally but have `INVALIDATED.json` were invalidated by the jq bug. Keep them rejected to preserve the existing evidence policy; use them only to understand the bug.

## 11. Completion Criteria

The handoff is complete only when the new machine has all of the following for one fixed physical pair:

- clean native discovery and exact memory profile;
- Q2048, Q32, and decode train evidence with at least three independent workloads each;
- independent holdout evidence excluded from fit;
- exact-only merged scalar model with zero missing trajectory shapes;
- strict control/compiled-child/collective/memory closure;
- strict sleep plan and causal-timewarp plan;
- adjacent native-A/sleep/timewarp/native-B outputs;
- TTFT, TPOT, and E2EL errors all at or below 5%;
- workload-only, cold-total, and virtual-horizon/replay-wall acceleration;
- final status explicitly setting `formal_acceptance_complete=true` and `accuracy_computed=true`.

Until every item is present, do not report a final speedup.
