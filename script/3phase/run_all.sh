#!/usr/bin/env bash
# =============================================================================
# Convenience runner: Phase 2 (train best model) -> Phase 3 (tent TTA on PH2).
# Phase 1 is NOT run here (the stage-1 checkpoint already exists); run
# phase1_train.sh separately if you need to reproduce it.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Phase 2: train multi-task model (fg_ratio, cls_weight=0.5, seeCLS) ==="
bash "$HERE/phase2_train.sh"

echo "=== Phase 3: tent test-time adaptation on PH2 ==="
bash "$HERE/phase3_tent_tta.sh"

echo "=== Done. Phase-3 results: history/phase3_tent_fgratio_clsw0p5/tta_test_log.txt ==="
