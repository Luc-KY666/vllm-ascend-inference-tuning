# Qwen3.8 Long-Context Simulator Handoff Bundle

This directory is the tracked handoff payload for continuing the Qwen3.8-27B TP2 long-context experiment on another machine.

Read [HANDOFF.md](HANDOFF.md) before running anything. The bundle contains:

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

The bundled runners accept these environment overrides and no longer depend on the old machine's absolute repository paths. Generated evidence should normally use an external workspace on a disk with sufficient free space; copy `workspace/` there and set `PYPTO_LONG_CONTEXT_WORKSPACE` to the copy.
