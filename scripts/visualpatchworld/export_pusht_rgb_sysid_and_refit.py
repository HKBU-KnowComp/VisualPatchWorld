#!/usr/bin/env python
"""Parallel RGB tool-trace export for PushT stride-1 (160 train eps) + noise-aware RGB refit."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from visualpatchworld.hdf5 import require_h5py  # noqa: E402
from visualpatchworld.llm_family import sysid  # noqa: E402
from visualpatchworld.llm_family.fit import fit_candidate  # noqa: E402
from visualpatchworld.llm_family.modes import covering_episodes  # noqa: E402
from visualpatchworld.llm_family.propose import compile_candidate  # noqa: E402
from visualpatchworld.llm_family.render import render_model  # noqa: E402
from visualpatchworld.llm_family.traces import (  # noqa: E402
    load_episodes,
    schema_summary,
    state_keys,
    state_scales,
)
from visualpatchworld.pusht import graph_from_vlm_payload  # noqa: E402
from visualpatchworld.schema import render_graph_text  # noqa: E402
from visualpatchworld.visual_tools import PushTHeuristicSceneGraphExtractor  # noqa: E402


def _extract_episode(args: Tuple[str, str, int]) -> Tuple[int, str, int]:
    ds_path, line, ep_idx = args
    from PIL import Image

    h5py = require_h5py()
    ext = PushTHeuristicSceneGraphExtractor()
    rec = json.loads(line)
    cache: Dict[int, str] = {}
    last_payload = None
    failures = 0
    tmp = Path(tempfile.mkdtemp(prefix=f"pusht_rgb_{ep_idx}_", dir="/dev/shm"))
    try:
        with h5py.File(ds_path, "r") as h5:
            pix = h5["pixels"]

            def tool_text(raw: int, step: int, meta: Dict[str, Any]) -> str:
                nonlocal last_payload, failures
                if raw in cache:
                    return cache[raw]
                frame = np.asarray(pix[raw], dtype=np.uint8)
                p = tmp / f"{raw}.png"
                Image.fromarray(frame).save(p)
                try:
                    payload = ext.extract(p)
                except Exception:
                    failures += 1
                    if last_payload is None:
                        raise
                    payload = last_payload
                finally:
                    p.unlink(missing_ok=True)
                last_payload = payload
                txt = render_graph_text(
                    graph_from_vlm_payload(payload, step=step, metadata=meta, source="tool")
                )
                cache[raw] = txt
                return txt

            for i, tr in enumerate(rec["transitions"]):
                m = tr["metadata"]
                meta = {k: m[k] for k in ("episode_index", "raw_index", "next_raw_index") if k in m}
                tr["observation"] = tool_text(int(m["raw_index"]), i, meta)
                tr["next_observation"] = tool_text(int(m["next_raw_index"]), i + 1, meta)
                for k in ("observation_graph", "next_observation_graph"):
                    m.pop(k, None)
            rec["metadata"]["source"] = "tool"
    finally:
        for f in tmp.glob("*"):
            f.unlink(missing_ok=True)
        tmp.rmdir()
    return ep_idx, json.dumps(rec), failures


def export_split(src_jsonl: Path, dst_jsonl: Path, workers: int = 32) -> Tuple[int, int]:
    lines = src_jsonl.read_text(encoding="utf-8").splitlines()
    ds_path = json.loads(lines[0])["metadata"]["dataset"]
    tasks = [(ds_path, ln, i) for i, ln in enumerate(lines)]
    results: List[Tuple[int, str, int]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_episode, tasks, chunksize=2):
            results.append(res)
    results.sort(key=lambda r: r[0])
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with dst_jsonl.open("w", encoding="utf-8") as fout:
        for _, line, _ in results:
            fout.write(line + "\n")
    total_fail = sum(r[2] for r in results)
    return len(results), total_fail


def populate_causal_velocity(episodes, dt: float = 0.1) -> None:
    for ep in episodes:
        trs = ep.transitions
        for i, tr in enumerate(trs):
            if i == 0:
                tr.state["agent.vx"] = 0.0
                tr.state["agent.vy"] = 0.0
            else:
                prev = trs[i - 1]
                tr.state["agent.vx"] = (tr.state["agent.x"] - prev.state["agent.x"]) / dt
                tr.state["agent.vy"] = (tr.state["agent.y"] - prev.state["agent.y"]) / dt
            tr.next_state["agent.vx"] = (tr.next_state["agent.x"] - tr.state["agent.x"]) / dt
            tr.next_state["agent.vy"] = (tr.next_state["agent.y"] - tr.state["agent.y"]) / dt


def identify_pusht_from_rgb(episodes, move_tol: float = 2.0) -> Dict[str, Any]:
    from scipy.optimize import least_squares

    C, F = sysid.body_frame_points(episodes, "agent", "block", move_tol=move_tol)
    r = np.linalg.norm(C, axis=1)
    med = float(np.median(r))
    mad_r = float(np.median(np.abs(r - med))) + 1e-6
    C = C[r <= med + 2.5 * 1.4826 * mad_r]

    lo, hi = np.percentile(C, 0.5, axis=0) - 5.0, np.percentile(C, 99.5, axis=0) + 5.0
    rng = np.random.default_rng(0)
    Fs = F[rng.choice(len(F), min(len(F), 6000), replace=False)]
    Cs = C[rng.choice(len(C), min(len(C), 6000), replace=False)]

    def fit_k_bounded(k: int, restarts: int = 16) -> np.ndarray:
        b_lo = np.array([lo[0] - 10.0, lo[0] - 10.0, lo[1] - 10.0, lo[1] - 10.0] * k)
        b_hi = np.array([hi[0] + 10.0, hi[0] + 10.0, hi[1] + 10.0, hi[1] + 10.0] * k)

        def res(x):
            boxes = x.reshape(k, 4)
            rc = sysid.box_sdf(Cs, boxes)
            rf = np.minimum(sysid.box_sdf(Fs, boxes), 0.0) * 4.0
            return np.concatenate([rc, rf])

        best = None
        for _ in range(restarts):
            x0 = []
            for _ in range(k):
                a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
                x0 += [min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])]
            sol = least_squares(res, np.asarray(x0), bounds=(b_lo, b_hi), loss="soft_l1", f_scale=2.0, max_nfev=400)
            if best is None or sol.cost < best[1]:
                best = (sol.x.reshape(k, 4), float(sol.cost))
        boxes = best[0]
        return np.stack(
            [
                np.minimum(boxes[:, 0], boxes[:, 1]),
                np.maximum(boxes[:, 0], boxes[:, 1]),
                np.minimum(boxes[:, 2], boxes[:, 3]),
                np.maximum(boxes[:, 2], boxes[:, 3]),
            ],
            axis=1,
        )

    best_boxes, best_mad, best_k = None, 1e9, 1
    for k in (1, 2, 3):
        boxes = fit_k_bounded(k, restarts=16)
        mad = float(np.median(np.abs(sysid.box_sdf(C, boxes))))
        pen = float(np.mean(sysid.box_sdf(F, boxes) < -1.0))
        print(f"[pusht-rgb-sysid] K={k} mad={mad:.2f} pen={pen:.3f}", flush=True)
        if best_boxes is None or mad < best_mad * (1.0 - 0.15):
            best_boxes, best_mad, best_k = boxes, mad, k
    boxes_ext = sysid.extend_touching_faces(best_boxes)
    contact_shape = {
        "type": "union_of_boxes_in_body_frame",
        "identified_from": "RGB tool traces (noise-aware contact analysis)",
        "pusher": "agent",
        "body": "block",
        "boxes_u_min_u_max_v_min_v_max": [[round(float(v), 1) for v in b] for b in boxes_ext],
        "note": "boxes are the body shape grown by the pusher radius: the pusher CENTRE touches the body when it reaches a box boundary",
        "pose_convention": "a body-frame point (u, v) is at world (block.x + u*cos(block.angle) - v*sin(block.angle), block.y + u*sin(block.angle) + v*cos(block.angle))",
    }
    print(f"[pusht-rgb-sysid] selected K={best_k} boxes={contact_shape['boxes_u_min_u_max_v_min_v_max']}", flush=True)

    # Identify PD pusher dynamics strictly from RGB free-space transitions (using move_tol)

    free, cont = [], []
    for ep in episodes:
        for i, t in enumerate(ep.transitions):
            if i == 0:
                continue  # skip step 0 where causal velocity is initialized to 0
            (cont if sysid._moved(t.state, t.next_state, "block", move_tol) else free).append(t)
    free = [free[i] for i in rng.permutation(len(free))[:4000]]
    cont = [cont[i] for i in rng.permutation(len(cont))[:1000]]
    tr, te = free[: len(free) * 4 // 5], free[len(free) * 4 // 5 :]
    sx = np.std([t.next_state["agent.x"] - t.state["agent.x"] for t in free]) + 1e-9

    # Fit position-only PD servo (since single-frame RGB has finite-difference velocity noise)
    def pd_roll(x, v, a, c, substeps=10):
        tx = x + c["action_scale"] * a
        dt = 0.01
        for _ in range(substeps):
            v += (c["kp"] * (tx - x) - c["kv"] * v) * dt
            x += v * dt
        return x, v

    def resid(xvec, ts):
        c = {"action_scale": xvec[0], "kp": xvec[1], "kv": xvec[2]}
        out = []
        for t in ts:
            for ax, idx in (("x", 0), ("y", 1)):
                a = max(-1.0, min(1.0, t.action[idx]))
                px, _ = pd_roll(t.state[f"agent.{ax}"], t.state[f"agent.v{ax}"], a, c)
                out.append((px - t.next_state[f"agent.{ax}"]) / sx)
        return np.asarray(out)

    sol = least_squares(
        lambda x: resid(x, tr),
        np.array([100.0, 100.0, 20.0]),
        bounds=([1.0, 1.0, 0.1], [500.0, 1000.0, 200.0]),
        max_nfev=300,
    )
    consts = {
        "action_scale": round(float(sol.x[0]), 5),
        "kp": round(float(sol.x[1]), 5),
        "kv": round(float(sol.x[2]), 5),
        "dt": 0.01,
    }
    te_err = float(np.sqrt(np.mean(resid(sol.x, te) ** 2)))
    co_err = float(np.sqrt(np.mean(resid(sol.x, cont) ** 2)))
    print(f"[pusht-rgb-sysid] PD servo: consts={consts} free_pos_nrmse={te_err:.4f} cont_pos_nrmse={co_err:.4f}", flush=True)
    pusher_free = {
        "pusher": "agent",
        "identified_from": f"{len(free)} RGB transitions where block did not move",
        "model": "pd_position_servo",
        "substeps": 10,
        "constants": consts,
        "heldout_free_nrmse": round(te_err, 4),
        "contact_transition_nrmse": round(co_err, 4),
    }
    return {"contact_shape": contact_shape, "pusher_free_dynamics": pusher_free, "state_limits": {}}


def main() -> None:
    t0 = time.time()
    src_dir = ROOT.parent / "le-wm-code/artifacts/visualpatchworld/data_stride1_sysid"
    out_data = ROOT / "artifacts/visualpatchworld/data_tool_stride1_sysid"
    tr_dst = out_data / "pusht_tool_traj_train.jsonl"
    va_dst = out_data / "pusht_tool_traj_val.jsonl"

    if not tr_dst.is_file():
        n_tr, f_tr = export_split(src_dir / "pusht_oracle_traj_train.jsonl", tr_dst, workers=32)
        print(f"[pusht-rgb] exported train: {n_tr} eps, {f_tr} failures ({time.time() - t0:.1f}s)", flush=True)
    if not va_dst.is_file():
        n_va, f_va = export_split(src_dir / "pusht_oracle_traj_val.jsonl", va_dst, workers=16)
        print(f"[pusht-rgb] exported val: {n_va} eps, {f_va} failures ({time.time() - t0:.1f}s)", flush=True)

    pool_tr = load_episodes(tr_dst)
    pool_va = load_episodes(va_dst)
    populate_causal_velocity(pool_tr, dt=0.1)
    populate_causal_velocity(pool_va, dt=0.1)

    derived = identify_pusht_from_rgb(pool_tr, move_tol=2.0)
    for ep in list(pool_tr) + list(pool_va):
        for tr in ep.transitions:
            tr.meta.update(derived)

    keys = state_keys(pool_tr)
    scales = state_scales(pool_tr, keys)
    train = covering_episodes(pool_tr, keys, scales, 40)
    val = covering_episodes(pool_va, keys, scales, min(20, len(pool_va)))
    schema = schema_summary(train)

    src_model = ROOT / "artifacts/visualpatchworld/llm_family/uni1b_pusht_qwen35_s0/models/offline_multi_step.py"
    ns = {}
    exec(compile(src_model.read_text(encoding="utf-8"), str(src_model), "exec"), ns)
    cand = compile_candidate(ns["CANDIDATE_SOURCE"])

    fr = fit_candidate(
        cand,
        train,
        val,
        keys,
        scales,
        objective="multi_step",
        rollout_k=5,
        restarts=3,
        max_nfev=250,
        seed=0,
        structured=True,
        balance_modes=True,
    )
    print(
        f"[pusht-rgb] fitted {cand.name}: val1={fr.val_one_step:.4f} val5={fr.val_rollout:.4f} "
        f"params={json.dumps(fr.params)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    out_dir = ROOT / "artifacts/visualpatchworld/llm_family/rgb_fit_uni1b_pusht_qwen35_s0"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    code = render_model(
        cand,
        fr.params,
        env="pusht",
        action_dim=schema["action_dim"],
        state_keys=keys,
        objective="multi_step",
        static_meta=derived,
    )
    (out_dir / "models/offline_multi_step.py").write_text(code, encoding="utf-8")
    (out_dir / "rgb_refit_summary.json").write_text(
        json.dumps(
            {
                "env": "pusht",
                "val_one_step_nrmse": fr.val_one_step,
                "val_rollout_nrmse": fr.val_rollout,
                "params": fr.params,
                "static_meta": derived,
                "elapsed_s": time.time() - t0,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"[pusht-rgb] done -> {out_dir / 'models/offline_multi_step.py'}", flush=True)


if __name__ == "__main__":
    main()
