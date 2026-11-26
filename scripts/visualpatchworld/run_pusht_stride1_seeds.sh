#!/usr/bin/env bash
# PushT families on the per-step traces the planner uses (stride 1, 40 training and
# 10 held-out episodes), for proposal seeds 1 and 2 and for RGB tool traces.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/comp/baijiaxin/miniconda3/envs/lewm/bin/python}
FAM=artifacts/visualpatchworld/llm_family
S1=/home/comp/baijiaxin/le-wm-code/artifacts/visualpatchworld/data_stride1
TOOL=artifacts/visualpatchworld/data_tool_stride1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD"
COMMON="--env pusht --model Qwen/Qwen3.5-397B-A17B --no_active --max_train_episodes 40 --max_val_episodes 10"

for seed in 1 2; do
  ( name=v1s1_pusht_qwen35_s$seed
    [[ -f $FAM/$name/family.json ]] || $PY -W ignore scripts/visualpatchworld/induce_llm_family.py $COMMON \
        --seed $seed --output_dir $FAM/$name \
        --train_file $S1/pusht_oracle_traj_train.jsonl --val_file $S1/pusht_oracle_traj_val.jsonl \
        > $FAM/$name.induce.log 2>&1
    echo "[stride1] induced $name rc=$?" ) &
done
( [[ -f $TOOL/pusht_tool_traj_train.jsonl ]] || $PY -W ignore scripts/visualpatchworld/export_tool_traces.py --env pusht \
      --data_dir $S1 --out_dir $TOOL --max_episodes train=40,val=10
  name=tooltrace1_pusht_qwen35_s0
  [[ -f $FAM/$name/family.json ]] || $PY -W ignore scripts/visualpatchworld/induce_llm_family.py $COMMON \
      --seed 0 --output_dir $FAM/$name \
      --train_file $TOOL/pusht_tool_traj_train.jsonl --val_file $TOOL/pusht_tool_traj_val.jsonl \
      > $FAM/$name.induce.log 2>&1
  echo "[stride1] induced $name rc=$?" ) &
wait
RUNS="v1s1_pusht_qwen35_s1 v1s1_pusht_qwen35_s2 tooltrace1_pusht_qwen35_s0"
$PY scripts/visualpatchworld/queue_llm_family_evals.py --runs $RUNS \
    --seeds 42,43,44,45,46 --max_parallel 15 --selections offline_multi_step
$PY scripts/visualpatchworld/run_vpw_modes.py --sets tooltrace1_pusht_qwen35_s0 --modes tool_induced --envs pusht \
    --max_parallel 15 --workers 4
echo "[stride1] done"
