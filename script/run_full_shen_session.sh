#!/bin/bash
cd /mnt/disk1/namnp/Exp-TransUNet
for cfg in "$@"; do set -- $cfg; bash script/run_ggda_full_shen.sh "$1" "$2" "$3"; done
echo "########## FULL_SHEN_SESSION_DONE ########## $(date)"
