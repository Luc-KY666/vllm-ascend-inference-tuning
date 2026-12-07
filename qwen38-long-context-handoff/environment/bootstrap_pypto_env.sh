#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 QWEN38_REPO_ROOT" >&2
  exit 2
}

(($# == 1)) || usage
qwen="$(realpath "$1")"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bundle="$(cd "$script_dir/.." && pwd)"
pypto="$qwen/pypto-pinned"
venv="$qwen/.venv-py312"
ptoas_venv="$qwen/.ptoas-v0.65"
python312="${PYTHON312:-3.12.16}"
python310="${PYTHON310:-/usr/bin/python3.10}"
uv_bin="${UV_BIN:-uv}"
pypto_commit=98752784548b777b2377a9084411c3716eb341d6
qwen_commit=34add348af63e2b6288557b3d5c1f7ae6bc145af
ptoas_sha=aea205361edd3d4e916b2c1353112fbcf2d1588c62cdf905c9f30856d4ecb744
ptoas_name=ptoas-0.65-cp310-cp310-manylinux_2_34_aarch64.whl
ptoas_url="https://github.com/hw-native-sys/PTOAS/releases/download/v0.65/$ptoas_name"
toolchain_cache="${PYPTO_TOOLCHAIN_CACHE:-$qwen/.toolchain-downloads}"
ptoas_wheel="$toolchain_cache/$ptoas_name"

command -v "$uv_bin" >/dev/null || {
  echo "uv 0.13.9 is required; install it with:" >&2
  echo "  curl -LsSf https://astral.sh/uv/0.13.9/install.sh | sh" >&2
  exit 2
}
[[ "$($uv_bin --version)" == "uv 0.13.9" ]] || {
  echo "expected uv 0.13.9, got: $($uv_bin --version)" >&2
  exit 2
}
[[ -x "$python310" ]] || { echo "$python310 is required for the cp310 PTOAS wheel" >&2; exit 2; }
[[ -d "$qwen/.git" ]] || { echo "not a Qwen3.8 source clone: $qwen" >&2; exit 2; }
[[ "$(git -C "$qwen" rev-parse HEAD)" == "$qwen_commit" ]] || {
  echo "Qwen source must be checked out at $qwen_commit" >&2
  exit 2
}
mkdir -p "$toolchain_cache"
if [[ ! -f "$ptoas_wheel" ]] || [[ "$(sha256sum "$ptoas_wheel" | awk '{print $1}')" != "$ptoas_sha" ]]; then
  rm -f "$ptoas_wheel"
  curl --fail --location --retry 3 --output "$ptoas_wheel" "$ptoas_url"
fi
[[ "$(sha256sum "$ptoas_wheel" | awk '{print $1}')" == "$ptoas_sha" ]] || {
  echo "PTOAS wheel SHA256 mismatch after download" >&2
  exit 2
}

if [[ ! -d "$pypto/.git" ]]; then
  git clone --recursive https://github.com/hw-native-sys/pypto.git "$pypto"
fi
git -C "$pypto" fetch --tags origin
git -C "$pypto" checkout --detach "$pypto_commit"
git -C "$pypto" submodule update --init --recursive
[[ -z "$(git -C "$pypto" status --short --ignore-submodules=dirty)" ]] || {
  echo "PyPTO checkout outside the runtime submodule is not clean after pinning" >&2
  exit 2
}

runtime_patch="$bundle/patches/qwen38-causal-timewarp-runtime.patch"
if git -C "$pypto/runtime" apply --reverse --check "$runtime_patch" >/dev/null 2>&1; then
  echo "causal timewarp runtime patch already applied"
else
  [[ -z "$(git -C "$pypto/runtime" status --short --ignore-submodules=none)" ]] || {
    echo "PyPTO runtime checkout has changes other than the causal timewarp patch" >&2
    exit 2
  }
  git -C "$pypto/runtime" apply --check "$runtime_patch"
  git -C "$pypto/runtime" apply "$runtime_patch"
fi

patch="$bundle/patches/qwen38-serving-simulator.patch"
if git -C "$qwen" apply --reverse --check "$patch" >/dev/null 2>&1; then
  echo "serving patch already applied"
else
  git -C "$qwen" apply --check "$patch"
  git -C "$qwen" apply "$patch"
fi

"$uv_bin" venv --clear --python "$python312" "$venv"
"$uv_bin" pip install --python "$venv/bin/python" \
  -r "$qwen/pypto-serving-qwen3.8-27B/requirements.txt" \
  cloudpickle==3.1.3 cmake==4.4.2 ninja==1.13.0 nanobind==2.15.0 \
  scikit-build-core==1.0.3 setuptools==84.2.1 pytest==9.1.1

# Simpler builds the a2a3 runtime and resolves the pto-isa commit pinned by its source.
"$uv_bin" pip install --python "$venv/bin/python" --no-build-isolation \
  -e "$pypto/runtime"
# The service intentionally pins numpy 1.26.4; avoid PyPTO metadata upgrading it to numpy 2.
"$uv_bin" pip install --python "$venv/bin/python" --no-build-isolation --no-deps \
  -e "$pypto"

"$uv_bin" venv --clear --python "$python310" "$ptoas_venv"
"$uv_bin" pip install --python "$ptoas_venv/bin/python" "$ptoas_wheel"
cp "$script_dir/activate-env.template.sh" "$qwen/activate-env.sh"

QWEN38_REPO_ROOT="$qwen" source "$qwen/activate-env.sh"
python - <<'PY'
import pypto
import simpler
from importlib.metadata import version

expected = {
    "torch": "2.10.0",
    "numpy": "1.26.4",
    "fastapi": "0.136.3",
    "pydantic": "2.13.5",
    "safetensors": "0.8.0",
    "transformers": "5.14.1",
    "uvicorn": "0.53.0",
    "pypto": "0.1.0",
    "simpler": "0.1.0",
}
for package, wanted in expected.items():
    actual = version(package)
    if actual != wanted:
        raise SystemExit(f"{package}: expected {wanted}, got {actual}")
print("Qwen/PyPTO Python environment: OK")
PY
"$PTOAS_ROOT/bin/ptoas" --version

echo "PyPTO HEAD: $(git -C "$pypto" rev-parse HEAD)"
echo "Simpler HEAD: $(git -C "$pypto/runtime" rev-parse HEAD)"
echo "pto-isa pin: $(tr -d '[:space:]' < "$pypto/runtime/pto_isa.pin")"
echo "Environment created. Source $qwen/activate-env.sh before serving."
