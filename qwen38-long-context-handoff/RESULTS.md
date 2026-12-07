# Qwen3.8-27B Validation Results

Updated: 2026-12-07

## Current Decision

Accelerated timewarp is not accepted. The fixed formal physical pair is `0,1`. The v13 `native_control_flow_tp_task_causal_replay` plan is diagnostic-only until a clean hardware run proves structure and TTFT/TPOT/E2EL accuracy.

No non-01 pair has completed a valid v13 workload measurement. Runs on other pairs have reached compilation or callable loading, but all were rejected before warmup because the device lease changed or the pair was occupied during preflight.

## Accepted Foundation

- Exact TP-conditioned RMS model: 191 shape groups, 150 conditioned points, 313 independent holdout points, zero missing shapes.
- Holdout duration-weighted absolute relative error: `0.1215%`.
- Strict sleep passed the fresh native bracket within the 3% gate.
- Existing causal runtime structure run passed with 10 completed steps, 20 graph events, 10 jumps, positive jumped time, zero deadline overruns, and zero pending work.
- Original accelerated timewarp remains rejected: TTFT `+5.216%`, TPOT `+6.716%`, E2EL `+5.220%` versus the fixed native bracket.

## v13 Plan

- Plan: `plans/pair01-timewarp-context-v13-tp-task-replay/simulation_plan.json`
- SHA256: `d9c3dada2b0262f45e3aee40c69748331773836d467f8e889e24241f5c4f815a`
- Strategy: `native_control_flow_tp_task_causal_replay`
- Graph variants: 21
- `model_fwd` variants: 10
- Paired `tp_wait` rendezvous per model variant: 128
- Paired `tp_reuse` gates per model variant: 128
- Acceptance eligibility: false pending hardware validation

## Diagnostic Runs

All entries below are excluded from model fitting and formal acceptance.

| Run | Pair | Result | Reason |
|---|---:|---|---|
| `timewarp-tp-task-replay-smoke-pair23-20261207T024500Z` | 2,3 | rejected | Materialization API required a pre-existing empty destination directory. |
| `timewarp-tp-task-replay-smoke-pair23-20261207T031500Z` | 2,3 | not started | External occupancy prevented 60 seconds of clean preflight. |
| `timewarp-tp-task-replay-smoke-pair67-20261207T034500Z` | 6,7 | rejected | Fresh-build data shared the runtime root; fixed materialization child directory collided. |
| `timewarp-tp-task-replay-cachehit-smoke-pair67-20261207T041500Z` | 6,7 | not started | External occupancy persisted through the 300 second preflight timeout. |
| `timewarp-tp-task-replay-smoke-pair23-20261207T034000Z` | 2,3 | not started | External jobs entered the pair during preflight. |
| `timewarp-tp-task-replay-diag-pair01-20261207T034540Z` | 0,1 | rejected | Seven artifacts compiled, then multiple child programs collided on one materialization directory. |
| `timewarp-tp-task-replay-diag-pair01-20261207T042338Z` | 0,1 | rejected | Startup completed artifact preparation, then external processes changed the lease to two processes per NPU. |
| `timewarp-tp-task-replay-diag-pair01-20261207T045633Z` | 0,1 | rejected | Same lease-change failure after startup preparation. |
| `timewarp-tp-task-replay-smoke-pair45-20261207T064735Z` | 4,5 | rejected | Compile and callable loading completed, then lease changed to two processes per NPU before measurement. Task-owned residual processes were terminated. |
| `timewarp-tp-task-replay-smoke-pair45-20261207T075233Z` | 4,5 | not started | External process occupied NPU4 during strict-memory precheck. |

The run directories contain the corresponding `INVALIDATED.json` or `NOT_STARTED.json` records. No workload timing from these runs is valid evidence.

## Cache Hardening

The repeated startup compilation was traced to the random simulator bootstrap directory being included in `PYTHONPATH`, which changed the PyPTO toolchain identity on every run. The launcher now supplies stable `PYPTO_CACHE_IDENTITY_PYTHONPATH` while retaining the temporary bootstrap path for actual execution. Artifact materialization now uses a unique empty child directory per artifact and preserves the replacement hook.

The cache identity change is unit-tested, but a successful post-change hardware cache-hit startup has not yet been observed. The next clean pair run may create the first post-change artifact set; subsequent runs can measure cache-hit startup time.

Reproducible source patches are split by repository root:

- Apply `patches/qwen38-causal-timewarp-runtime.patch` from `pypto-pinned/runtime` (SHA256 `906bf5af3aff51f487f3acd501c477c869201d675b00a8b182249d4d1a1e6328`).
- Apply `patches/qwen38-pypto-cache-hooks.patch` from `pypto-pinned` (SHA256 `33953760fa750ebf27a05888cb17f5c257ef2da96261f3e6124095c48c1a0d7c`).

The second patch contains the replacement hook support, content-sensitive `LD_PRELOAD` identity, stable simulator identity `PYTHONPATH`, explicit dirty-runtime revision, and their unit tests. These patches document implementation state; they do not claim a successful hardware cache hit.

## Verification

- Qwen adapter and timewarp tests: `54 passed`.
- Selected PyPTO toolchain identity tests: `4 passed`.
- Python compilation, JSON checks, and `git diff --check` passed for the changed main-repository files.
- One pre-existing environment-sensitive toolchain test remains failing when an activated `LD_LIBRARY_PATH` contains an empty entry and cwd changes; this is intentional identity behavior and is unrelated to the stable bootstrap-path fix.

## Next Actions

1. Wait for a naturally free pair and complete one post-fix v13 diagnostic through warmup and measurement.
2. Keep pair01 as the only formal accuracy pair.
3. Once pair01 has a clean 60 second lease, run v13 and compare TTFT, TPOT, and E2EL against the fixed native-A/native-B reference.
4. Do not update formal acceptance or acceleration values until all structure and accuracy gates pass.
