# Qwen3.8 Long-Context Simulator Handoff Bundle

This directory is the tracked handoff payload for continuing the Qwen3.8-27B TP2 long-context experiment on another machine.

Read [HANDOFF.md](HANDOFF.md) before running anything. This bundle is not a cross-host distributed serving package. Qwen3.8 TP2 and its communication windows require both rank child processes and both physical NPUs on one host. On a second server, repeat native discovery and the communication capability gate before building any sleep/timewarp evidence. In particular, the sleep virtual-memory hook covers profiled weight/KV allocation, but does not make CANN Fabric V2 shareable-handle export/import portable across driver, firmware, or process environments. A failure at `aclrtMemExportToShareableHandleV2` or `rtMemExportToShareableHandleV2` must be treated as a runtime capability failure, not as a missing request or model artifact.

The bundle contains:

```text
skill/pypto-simulator-qwen38/       Qwen3.8 specialization
workspace/                          minimal contracts, requests, replay, and runners
memory-profile/                     schema/code-ABI template only
patches/                            patch for a clean Qwen3.8 serving clone
environment/                        reproducible PyPTO environment bootstrap
```

It intentionally does not contain model weights, generated build caches, raw profiles, or old physical-pair evidence. PyPTO, Simpler, pto-isa, and PTOAS are fetched at pinned revisions by the bootstrap.

Quick start after cloning this repository:

```bash
REPO=$PWD
QWEN=/path/to/Qwen3.8-27B

"$REPO/qwen38-long-context-handoff/environment/bootstrap_pypto_env.sh" "$QWEN"

export PYPTO_SIMULATOR_REPO="$REPO"
export QWEN38_REPO_ROOT="$QWEN"
export QWEN38_MODEL_ROOT=/path/to/Qwen3.8-27B-checkpoint
export PYPTO_LONG_CONTEXT_WORKSPACE="$REPO/qwen38-long-context-handoff/workspace"
source "$QWEN/activate-env.sh"
```

The bundled runners accept these environment overrides and no longer depend on the old machine's absolute repository paths. `run_profile_cell.sh` accepts `auto` for the capture ordinal, derives it from prefix/chunk policy, and fail-closes after capture unless ordinal, position, token count, phase, end position, and slot signature all match. Generated evidence should normally use an external workspace on a disk with sufficient free space; copy `workspace/` there and set `PYPTO_LONG_CONTEXT_WORKSPACE` to the copy.
