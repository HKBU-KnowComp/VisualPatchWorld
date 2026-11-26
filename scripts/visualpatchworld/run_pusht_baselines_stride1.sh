#!/usr/bin/env bash
# Re-induce the six PushT code baselines with each LLM on the per-step traces the
# PushT planner rolls out (stride 1), then plan with each over five seeds.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export DATA_DIR=/home/comp/baijiaxin/le-wm-code/artifacts/visualpatchworld/data_stride1
export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-/home/comp/baijiaxin/miniconda3/envs/lewm/bin/python}"
A=artifacts/visualpatchworld
REP=$A/reports/fair_wm_ranking_gt90
declare -A MODELS=([coder]=Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo [qwen35]=Qwen/Qwen3.5-397B-A17B [gptoss]=openai/gpt-oss-120b)
for llm in coder qwen35 gptoss; do
  B=$A/code_baselines_stride1_$llm
  O=$REP/stride1_${llm}_baselines
  mkdir -p $O
  for m in worldcoder gif_mcts poeworld pomdp_coder cwm_game tracepatch; do
    ( bash scripts/visualpatchworld/run_code_baselines_model.sh $m "${MODELS[$llm]}" $B pusht
      if ls $B/$m/pusht/generated_models/*.py >/dev/null 2>&1; then
        for s in 42 43 44 45 46; do
          [ -f $O/${m}_pusht_n50_seed${s}.json ] && continue
          $PY scripts/visualpatchworld/run_fair_baseline_replan_gt90.py --methods $m --envs pusht --seed $s \
              --baseline_root $B --output_dir $O --episode_workers 4 > $O/${m}_pusht_seed${s}.log 2>&1
        done
      fi
      echo "[baselines-s1] $llm/$m done" ) &
  done
done
wait
echo "[baselines-s1] all done"
