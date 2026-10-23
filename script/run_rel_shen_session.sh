#!/bin/bash
# Run a list of reliability-param configs sequentially. Each arg: "ENT MINFG NAUG DESC GNMIN TAG".
cd /mnt/disk1/namnp/Exp-TransUNet
for cfg in "$@"; do
  set -- $cfg
  bash script/run_ggda_rel_shen.sh "$1" "$2" "$3" "$4" "$5" "$6"
done
echo "########## REL_SHEN_SESSION_DONE ########## $(date)"
