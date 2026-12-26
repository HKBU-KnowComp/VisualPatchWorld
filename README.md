# VisualPatchWorld

**VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models**

VisualPatchWorld (VPW) turns visual observations into scene graphs, prompts a code LLM
once for a family of qualitatively different parametric transition programs (with an
optional self-written mechanism bank), fits constants numerically on offline traces,
selects by held-out multi-step rollout error, and optionally runs structural revision
with physics-tested LLM solvers and trace analysis. Every world model is evaluated
inside shared frozen CEM / shooting planners across the four LeWM continuous-control
domains (**Two-room**, **Reacher**, **Cube**, **PushT**).

**Authors / lab:** Jiaxin Bai (HKBU), Jiaxuan Xiong (HKBU), Mingqi Gao (Tsinghua University), Yifei Chen (Independent Researcher) — [HKBU KnowComp](https://github.com/HKBU-KnowComp)

## Repository layout

```text
patchworld/                 # vendored PatchWorld induction toolkit (MIT)
src/visualpatchworld/       # VPW perception, induction adapters, planning eval
scripts/visualpatchworld/   # paper + pipeline entrypoints
scripts/aggregate_*_ci.py   # multi-seed CI aggregation
artifacts/visualpatchworld/
  reports/                  # paper JSON reports (fair GT>=90 matrix, CIs, ablations)
  models/                   # Oracle+Induced models (convenience copies)
  lewm_*_program_results/   # induced models used by eval script defaults
  code_baselines/           # programmatic baseline models for the fair matrix
```

PatchWorld is vendored from [`marcos0318/PatchWorld`](https://github.com/marcos0318/PatchWorld)
under `patchworld/` (see `patchworld/LICENSE`). AgentGym RQ3 servers from the
original PatchWorld toolkit are **not** required for VPW paper experiments.

## Install

Python **3.10+** recommended.

```bash
git clone https://github.com/HKBU-KnowComp/VisualPatchWorld.git
cd VisualPatchWorld
python -m venv .venv
source .venv/bin/activate
pip install -e .
# Optional: LLM backends used by induction
pip install -e ".[llm]"
```

### LeWM environments and datasets

Planning evaluation needs LeWM / `stable-worldmodel` datasets and MuJoCo:

```bash
pip install "stable-worldmodel[env]"
# Reacher / dm_control compatibility
pip install 'mujoco==3.8.1'
export STABLEWM_HOME="${STABLEWM_HOME:-$HOME/.stable-wm}"
export MUJOCO_GL=egl
```

Download LeWM datasets and checkpoints from the
[LeWM Hugging Face collection](https://huggingface.co/collections/quentinll/lewm)
into `$STABLEWM_HOME` (layout expected by `stable-worldmodel`). Upstream LeWM code:
[`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm).

### LLM API keys (induction / code baselines only)

Set one of these in the environment (do **not** commit keys):

```bash
export DEEPINFRA_API_KEY=...          # or OPENAI_API_KEY for OpenAI-compatible APIs
export PATCHWORLD_LLM_API_KEY="${DEEPINFRA_API_KEY}"
```

Released JSON reports and induced `.py` models do **not** require an API key to inspect.

## Paper results (five evaluation seeds 42–46, 250 episodes/domain)

Every code world model plugs into the same frozen planner and shared start states
(50 starts × 5 seeds = 250 episodes per domain; 3-run rows average three LLM runs =
750 episodes per domain).

**Fair comparison on the LeWM suite** (Table 3 & Appendix Table 7, `Qwen3.5-397B-A17B`):

| Method | Fit / Plan | Two-room | Reacher | Cube | PushT | Avg. |
|---|---|---:|---:|---:|---:|---:|
| LeWM *(own latent planner)* | RGB / RGB | 87.0 | 86.0 | 74.0 | **96.0** | 85.8 |
| DINO-WM *(own latent planner)* | RGB / RGB | **100.0** | 79.0 | **86.0** | 74.0 | 84.8 |
| PLDM *(own latent planner)* | RGB / RGB | 97.0 | 78.0 | 65.0 | 78.0 | 79.5 |
| Null program (floor) | state / state | 5.2 | 16.4 | 69.2 | 0.0 | 22.7 |
| Best code world model baseline (of 18) | state / state | 96.0 | 49.6 | 80.8 | 23.2 | 62.4 |
| VPW (single call, run 0) | state / state | 94.0 | 83.6 | 82.4 | 0.0 | 65.0 |
| VPW (single call, run 0) | state / RGB | 94.4 | 83.6 | 82.0 | 3.6 | 65.9 |
| **VPW + struct. rev. (run 0)** | **RGB / RGB** | **94.8** | **100.0** | **80.0** | **75.6** | **87.6** |
| **VPW + struct. rev. (run 0)** | **state / RGB** | **94.8** | **100.0** | **80.8** | **84.0** | **89.9** |
| **VPW + struct. rev. (run 0)** | **state / state** | **94.4** | **100.0** | **80.8** | **89.6** | **91.2** |
| **VPW + struct. rev. (3-run mean)** | **state / RGB** | **94.5** | **99.5** | **80.5** | **88.7** | **90.8** |
| **VPW + struct. rev. (3-run mean)** | **state / state** | **94.5** | **98.9** | **81.5** | **92.3** | **91.8** |
| True simulator (ceiling) | state / state | 100.0 | 100.0 | 88.0 | 96.8 | 96.2 |

**Stage 1 calibrated RGB perception** (`VPW_PERCEPTION_MODE=v2`, audited on 1,000 unseen evaluation frames in `artifacts/visualpatchworld/perception/perception_v2_audit.json`):
- **Reacher**: pure-CV orange fingertip / yellow link-masked inverse kinematics (0 neural parameters, 2.0 ms/frame) — fingertip RMSE `0.0006 m`, elbow RMSE `0.015 rad`, branch flips `0.0%`.
- **Cube**: 0.35M-parameter 5-layer spatial-softmax CNN trained on 50 disjoint offline episodes (`artifacts/visualpatchworld/perception/cube_posenet_ep50.pt`, 7.0 ms single-thread CPU) — 3D effector / block RMSE `0.024 / 0.024 m`, 0 failures.
- **Two-room & PushT**: color segmentation + PCA orientation (`0.19 m` / `1.8 px`, object P/R `1.00`).

### Where reports and models live

- `artifacts/visualpatchworld/reports/fair_wm_ranking_gt90/vpw_modes/` — 5-seed state, uncalibrated RGB, calibrated RGB (`tool_v2_induced`), and end-to-end RGB-fit reports
- `artifacts/visualpatchworld/perception/` — calibrated Cube PoseNet weights (`cube_posenet_ep50.pt`) and 1,000-frame unseen audit (`perception_v2_audit.json`)
- `artifacts/visualpatchworld/reports/gt90_sweep/` — true simulator planner caches
- `src/visualpatchworld/llm_family/` — hypothesis-family induction, mechanism bank, verified solvers, trace analysis, and structural revision
- `src/visualpatchworld/visual_tools.py` — Stage 1 uncalibrated and calibrated (`VPW_PERCEPTION_MODE=v2`) RGB extractors

## Reproduce live RGB & end-to-end RGB fitting

```bash
cd VisualPatchWorld
export PYTHONPATH="src:.:${PYTHONPATH:-}"
export STABLEWM_HOME="${STABLEWM_HOME:-$HOME/.stable-wm}"
export MUJOCO_GL=egl

# 1. Optional: train the 0.35M Cube pose network from scratch (50 disjoint offline episodes)
python scripts/visualpatchworld/train_cube_visual_extractor.py

# 2. Evaluate an induced model under calibrated live RGB replanning (5 seeds)
python scripts/visualpatchworld/run_vpw_modes.py \
  --envs tworoom,reacher,cube,pusht --modes tool_v2_induced \
  --seeds 42,43,44,45,46 --num_eval 50

# 3. End-to-end RGB trace refitting (zero simulator state in fitting/geometry ID)
python scripts/visualpatchworld/refit_rgb_traces.py
python scripts/visualpatchworld/export_pusht_rgb_sysid_and_refit.py
```

## Pipeline overview

VPW has four stages:

1. **Visual abstraction** — oracle scene graph from simulator state, calibrated CV/pose-net tool extractor from live RGB (`VPW_PERCEPTION_MODE=v2`), or VLM extractor.
2. **Trace export** — offline state–action transitions `(s_t, a_t, s_{t+δ})`.
3. **Induction & structural revision** — propose $K=6$ parametric transition hypotheses (with optional 24-entry self-written mechanism bank), fit constants by trust-region least squares, select by 5-step held-out rollout error, and optionally run structural revision with physics-tested LLM solvers, trace analysis, and mode-aware feedback.
4. **Planning** — frozen CEM / shooting MPC planner querying the induced Python program.

## Citation

If you use this code or results, please cite:

```bibtex
@misc{bai2026visualpatchworld,
      title={VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models},
      author={Jiaxin Bai and Jiaxuan Xiong and Mingqi Gao and Yifei Chen},
      year={2026},
      eprint={2607.25236},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2607.25236},
}
```

Paper: [https://arxiv.org/abs/2607.25236](https://arxiv.org/abs/2607.25236)

## License

MIT License — see [`LICENSE`](LICENSE). Vendored PatchWorld retains its MIT license
under [`patchworld/LICENSE`](patchworld/LICENSE).
