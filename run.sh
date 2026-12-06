#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo 'Usage: bash run.sh STAGE BACKBONE [options]'
    echo '  STAGE: train | prepare | prepare-detta | prepare-tasd | prepare-ptea'
    echo '         propose | tent | sar | shapemoment | tasd | detta | grata | ptea'
    echo '  BACKBONE: transunet | unet'
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
[[ $# -ge 2 ]] || { usage >&2; exit 2; }
stage=${1,,}
arch=$2
shift 2
[[ $arch == unet || $arch == transunet ]] || { usage >&2; exit 2; }
suffix=
[[ $arch == unet ]] && suffix=_unet
case "$stage" in
    train) entry=train_$arch.py ;;
    prepare) entry=train_prep$suffix.py ;;
    prepare-detta) entry=train_deynet$suffix.py ;;
    prepare-tasd) entry=train_shapedict_$arch.py ;;
    prepare-ptea) entry=train_energy_unet.py; set -- --arch "$arch" "$@" ;;
    adapt) entry=evaluate.py; set -- --arch "$arch" "$@" ;;
    propose|tent|sar|shapemoment|tasd|detta|grata|ptea)
        entry=evaluate.py; set -- --method "$stage" --arch "$arch" "$@" ;;
    *) usage >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" "$(dirname "$0")/$entry" "$@"
