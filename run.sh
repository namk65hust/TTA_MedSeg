#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: bash run.sh {train|prepare|propose} {transunet|unet} [python options]"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
stage=$1
arch=$2
shift 2
case "$stage/$arch" in
    train/transunet)   entry=train_transunet.py ;;
    train/unet)        entry=train_unet.py ;;
    prepare/transunet) entry=train_prep.py ;;
    prepare/unet)      entry=train_prep_unet.py ;;
    propose/transunet|propose/unet|adapt/transunet|adapt/unet) entry=evaluate.py; set -- --arch "$arch" "$@" ;;
    *) usage >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" "$(dirname "$0")/$entry" "$@"
