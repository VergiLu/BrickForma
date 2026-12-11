#!/usr/bin/env bash
set -Eeuo pipefail
BRICKMORE_BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$BRICKMORE_BUNDLE_ROOT/Scripts/environment.sh"
mode="${1:---offline}"
scope="${2:-all}"
case "$mode" in --offline|--online) ;; *) exit 2 ;; esac
case "$scope" in all|generation|score) ;; *) exit 2 ;; esac
mkdir -p Downloads/models Downloads/wheels
if [[ "$mode" == --online && "$scope" != score && ! -f Downloads/bricknet/original-inset.tar.xz && ! -f .runtime/bricknet_colliders.json ]]; then
  bash run.sh fetch colliders
fi
if [[ -f Downloads/bricknet/original-inset.tar.xz ]]; then
  "$BRICKMORE_LAUNCHER" -B Scripts/assets.py install-colliders
fi
if [[ "$scope" == all || "$scope" == generation ]]; then
  generator="${GEN_PYTHON:-$BRICKMORE_LAUNCHER}"
  if [[ "$mode" == --online ]]; then
    bash run.sh fetch generation-models
    if ! "$generator" -B -c 'import sys;sys.path.insert(0,"Scripts");import assets;sys.exit(0 if assets.llama_path() else 1)'; then
      bash run.sh fetch llama
    fi
    if ! "$generator" -B -c 'import sys;sys.path.insert(0,"Scripts");import assets;assets.enable_patch_wheels();import peft,gurobipy,accelerate,networkx;sys.exit(0 if peft.__version__=="0.18.0" else 1)'; then
      bash run.sh fetch generation-wheels
    fi
  fi
  if compgen -G 'Downloads/llama/*.tar.gz' >/dev/null && [[ -z "${LLAMA_SERVER:-}" ]]; then
    "$generator" -B Scripts/assets.py install-llama
  fi
  if compgen -G 'Downloads/generation_wheels/*.whl' >/dev/null; then
    "$generator" -B Scripts/assets.py install-wheels
  fi
fi
if [[ "$scope" == all || "$scope" == score ]]; then
  if ! "$BRICKMORE_LAUNCHER" -B Scripts/doctor.py; then
    if "$BRICKMORE_LAUNCHER" -B -c 'import json,sys;r=json.load(open(".runtime/environment.json"))["roles"];sys.exit(0 if not r["structure"] or not r["render"] else 1)'; then
      if [[ "$mode" == --online ]]; then bash run.sh fetch wheels; fi
      if compgen -G 'Downloads/wheels/*.whl' >/dev/null; then
        "$BRICKMORE_LAUNCHER" -B Scripts/verify_downloads.py Downloads/wheels
        cpu_base="$(command -v python3.12 || true)"
        cpu_base="${cpu_base:-$BRICKMORE_LAUNCHER}"
        "$cpu_base" -c 'import sys; assert sys.version_info[:2]==(3,12), "Offline CPU wheels require CPython 3.12"'
        if [[ ! -x .runtime/cpu/bin/python ]]; then "$cpu_base" -m venv .runtime/cpu; fi
        .runtime/cpu/bin/python -m pip install --no-index --find-links Downloads/wheels -r requirements-cpu.txt
      else
        echo 'CPU wheels absent. Run fetch wheels on a connected host and transfer Downloads/wheels.'
      fi
    fi
    if [[ "$mode" == --online ]]; then
      read -r -a missing <<< "$("$BRICKMORE_LAUNCHER" -B -c 'import json;d=json.load(open(".runtime/environment.json"));print(" ".join(m for m in ("vqa","pe","siglip2") if not d.get("models",{}).get(m,{}).get("ok")))')"
      if (( ${#missing[@]} )); then bash run.sh fetch models --metrics "${missing[@]}"; fi
    fi
  fi
fi
exec bash run.sh doctor "$scope"
