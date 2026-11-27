#!/usr/bin/env bash
# Unified refinement (seed 0) across all four domains for one LLM, then 5-seed planning eval.
# Usage: run_unified_llm.sh <llm_tag: coder|gptoss> [start_prefix: v1|bank_general] [out_tag: uni1]
set -uo pipefail
LLM=$1
START_PRE=${2:-v1}
TAG=${3:-uni1}
cd "$(dirname "$0")/../.."
PY=/home/comp/baijiaxin/miniconda3/envs/lewm/bin/python
LF=artifacts/visualpatchworld/llm_family
BANK=$LF/bank/${LLM}_general.json
SOLVERS=$LF/bank/${LLM}_general_verified4.json
export PYTHONUTF8=1 PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

for ENV in tworoom reacher cube pusht; do
  ( START=$LF/${START_PRE}_${ENV}_${LLM}_s0
    OUT=$LF/${TAG}_${ENV}_${LLM}_s0
    if [ ! -f "$OUT/models/offline_multi_step.py" ]; then
      $PY -u scripts/visualpatchworld/refine_llm_family.py --run_dir "$START" --output_dir "$OUT" \
        --rounds 4 --num_revisions 3 --bank_file "$BANK" --solver_helpers "$SOLVERS" \
        --analyze --pusher_dynamics --pusher_helper --state_limits --seed 0 --structured_fit \
        --balance_modes --mode_feedback --select balanced --select_h 25 --cover_modes \
        --val_episodes 20 --fit_timeout 2400 > "$OUT.refine.log" 2>&1
    fi
    echo "[uni] refined $OUT rc=$?" ) &
done
wait

SETS=$(for ENV in tworoom reacher cube pusht; do echo -n "${TAG}_${ENV}_${LLM}_s0,"; done | sed 's/,$//')
$PY -u scripts/visualpatchworld/run_vpw_modes.py --sets "$SETS" --modes oracle_induced \
  --envs tworoom,reacher,cube,pusht --max_parallel 20 --workers 4
echo "[uni] $LLM ($TAG) all done"
