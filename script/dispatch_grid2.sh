#!/bin/bash
# Build 72 triples (fgw {0.7,0.3} x mask{0..10 step2} x cls{0..10 step2}),
# round-robin into 5 groups, dispatch to tmux namnp1..5.
cd /mnt/disk1/namnp/Exp-TransUNet
pairs=()
for FGW in 0.7 0.3; do
  for M in 0 2 4 6 8 10; do
    for C in 0 2 4 6 8 10; do
      pairs+=("$FGW,$M,$C")
    done
  done
done
echo "total triples: ${#pairs[@]}"
declare -a g1 g2 g3 g4 g5
for i in "${!pairs[@]}"; do
  case $((i % 5)) in
    0) g1+=("${pairs[$i]}");;
    1) g2+=("${pairs[$i]}");;
    2) g3+=("${pairs[$i]}");;
    3) g4+=("${pairs[$i]}");;
    4) g5+=("${pairs[$i]}");;
  esac
done
echo "group sizes: ${#g1[@]} ${#g2[@]} ${#g3[@]} ${#g4[@]} ${#g5[@]}"
tmux send-keys -t namnp1 "bash script/run_cxr_tent_grid2.sh ${g1[*]} 2>&1 | tee history/cxr_grid2_namnp1.log" Enter
tmux send-keys -t namnp2 "bash script/run_cxr_tent_grid2.sh ${g2[*]} 2>&1 | tee history/cxr_grid2_namnp2.log" Enter
tmux send-keys -t namnp3 "bash script/run_cxr_tent_grid2.sh ${g3[*]} 2>&1 | tee history/cxr_grid2_namnp3.log" Enter
tmux send-keys -t namnp4 "bash script/run_cxr_tent_grid2.sh ${g4[*]} 2>&1 | tee history/cxr_grid2_namnp4.log" Enter
tmux send-keys -t namnp5 "bash script/run_cxr_tent_grid2.sh ${g5[*]} 2>&1 | tee history/cxr_grid2_namnp5.log" Enter
echo "dispatched to namnp1..5"
