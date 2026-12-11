#!/usr/bin/env bash
set -Eeuo pipefail
BRICKMORE_BUNDLE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$BRICKMORE_BUNDLE_ROOT/Scripts/environment.sh"
GENERATOR="${GEN_PYTHON:-$BRICKMORE_LAUNCHER}"
case "${1:-}" in
  verify)
    sha256sum -c --quiet CHECKSUMS.sha256
    echo 'Bundle SHA-256 verification passed'
    ;;
  plan|status) exec "$BRICKMORE_LAUNCHER" -B Scripts/bundle.py "$@" ;;
  doctor)
    case "${2:-all}" in
      generation) shift 2; exec "$GENERATOR" -B Scripts/assets.py check "$@" ;;
      score) shift 2; exec "$BRICKMORE_LAUNCHER" -B Scripts/doctor.py "$@" ;;
      all)
        code=0
        "$GENERATOR" -B Scripts/assets.py check || code=2
        "$BRICKMORE_LAUNCHER" -B Scripts/doctor.py || code=2
        exit "$code"
        ;;
      *) echo 'Usage: bash run.sh doctor [all|generation|score]' >&2; exit 2 ;;
    esac
    ;;
  fetch)
    shift
    case "${1:-}" in
      generation-models) shift; exec "$BRICKMORE_LAUNCHER" -B Scripts/assets.py fetch-models "$@" ;;
      llama) shift; exec "$BRICKMORE_LAUNCHER" -B Scripts/assets.py fetch-llama "$@" ;;
      colliders) shift; exec "$BRICKMORE_LAUNCHER" -B Scripts/assets.py fetch-colliders "$@" ;;
      generation-wheels) shift; exec "$BRICKMORE_LAUNCHER" -B Scripts/assets.py fetch-wheels "$@" ;;
      models|wheels|pip-plan) exec "$BRICKMORE_LAUNCHER" -B Scripts/fetch.py "$@" ;;
      *) echo 'Use fetch generation-models, llama, colliders, generation-wheels, models, wheels or pip-plan' >&2; exit 2 ;;
    esac
    ;;
  generate) shift; exec "$GENERATOR" -B Scripts/generate.py "$@" ;;
  replay) exec "$GENERATOR" -B Scripts/generate.py --replay ;;
  score) shift; exec "$BRICKMORE_LAUNCHER" -B Scripts/score.py "$@" ;;
  export)
    scope="${2:-strict}"
    case "$scope" in strict|fresh|smoke) ;; *) exit 2 ;; esac
    archive="Brick_L1-L5_${scope}_results.tar.gz"
    tar -czf "$archive.tmp" -C Results "$scope"
    mv -- "$archive.tmp" "$archive"
    sha256sum "$archive" > "$archive.sha256"
    echo "EXPORTED $archive"
    ;;
  *)
    echo 'Usage: bash run.sh {verify|plan|status|doctor|fetch|replay|generate|score|export}' >&2
    exit 2
    ;;
esac
