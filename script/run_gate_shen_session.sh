#!/bin/bash
# Run a list of gate configs sequentially. Each arg: "U I C D S TAG".
cd /mnt/disk1/namnp/Exp-TransUNet
for cfg in "$@"; do
  set -- $cfg
  bash script/run_ggda_gate_shen.sh "$1" "$2" "$3" "$4" "$5" "$6"
done
echo "########## GATE_SHEN_SESSION_DONE ########## $(date)"
