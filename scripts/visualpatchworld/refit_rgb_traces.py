#!/usr/bin/env python
"""Refit a pinned VPW symbolic world model program on RGB tool-extracted traces.

Runs trace-driven identification (contact shape, free-space pusher dynamics,
state limits) and structured least-squares parameter fitting strictly on
tool-extracted (RGB) training/validation traces, with zero simulator access
and zero oracle state traces.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True, choices=["tworoom", "reacher", "cube", "pusht"])
    p.add_argument("--source_model", required=True, help="existing offline_multi_step.py to refit")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_train_episodes", type=int, default=40)
    p.add_argument("--max_val_episodes", type=int, default=20)
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--max_nfev", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    ns = {}
    exec(compile(Path(args.source_model).read_text(encoding="utf-8"), args.source_model, "exec"), ns)
    cand_src = ns["CANDIDATE_SOURCE"]
    cand = compile_candidate(cand_src)

    pool_tr = load_episodes(Path(args.train_file))
    pool_va = load_episodes(Path(args.val_file))
    print(f"[rgb-refit] env={args.env} loaded tool traces: train={len(pool_tr)} eps, val={len(pool_va)} eps", flush=True)

    # Single-frame RGB extractors emit vx=vy=0; populate finite-difference pusher
    # velocity strictly from consecutive RGB-extracted positions in the same episode.
    if args.env == "pusht":
        dt_step = 0.1
        for ep in list(pool_tr) + list(pool_va):
            trs = ep.transitions
            if not trs:
                continue
            has_vel = any(abs(tr.state.get("agent.vx", 0.0)) > 1e-6 or abs(tr.state.get("agent.vy", 0.0)) > 1e-6 for tr in trs)
            if not has_vel:
                for i, tr in enumerate(trs):
                    if i == 0:
                        vx0 = (tr.next_state["agent.x"] - tr.state["agent.x"]) / dt_step
                        vy0 = (tr.next_state["agent.y"] - tr.state["agent.y"]) / dt_step
                        tr.state["agent.vx"] = vx0
                        tr.state["agent.vy"] = vy0
                    else:
                        prev = trs[i - 1]
                        tr.state["agent.vx"] = (tr.state["agent.x"] - prev.state["agent.x"]) / dt_step
                        tr.state["agent.vy"] = (tr.state["agent.y"] - prev.state["agent.y"]) / dt_step
                    tr.next_state["agent.vx"] = (tr.next_state["agent.x"] - tr.state["agent.x"]) / dt_step
                    tr.next_state["agent.vy"] = (tr.next_state["agent.y"] - tr.state["agent.y"]) / dt_step

    derived = sysid.analyze_interactions(
        pool_tr,
        log=lambda m: print(f"[rgb-refit][sysid] {m}", flush=True),
        pusher_dynamics=(args.env == "pusht"),
    )
    limits = sysid.identify_state_limits(pool_tr)
    print(f"[rgb-refit] identified limits: {json.dumps(limits)}", flush=True)

    for ep in list(pool_tr) + list(pool_va):
        for tr in ep.transitions:
            tr.meta.update(derived)
            tr.meta["state_limits"] = limits

    keys = state_keys(pool_tr)
    scales = state_scales(pool_tr, keys)
    if args.env == "pusht":
        train = covering_episodes(pool_tr, keys, scales, min(args.max_train_episodes, len(pool_tr)))
        val = covering_episodes(pool_va, keys, scales, min(args.max_val_episodes, len(pool_va)))
    else:
        train = pool_tr[: args.max_train_episodes]
        val = pool_va[: args.max_val_episodes]

    schema = schema_summary(train)
    metas = [tr.meta for ep in train for tr in ep.transitions]
    static_meta = {k: v for k, v in (metas[0] if metas else {}).items() if all(m.get(k) == v for m in metas)}

    fr = fit_candidate(
        cand,
        train,
        val,
        keys,
        scales,
        objective="multi_step",
        rollout_k=5,
        restarts=args.restarts,
        max_nfev=args.max_nfev,
        seed=args.seed,
        structured=True,
        balance_modes=(args.env == "pusht"),
    )
    print(
        f"[rgb-refit] env={args.env} name={cand.name} val1={fr.val_one_step:.4f} "
        f"val5={fr.val_rollout:.4f} params={json.dumps(fr.params)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    code = render_model(
        cand,
        fr.params,
        env=args.env,
        action_dim=schema["action_dim"],
        state_keys=keys,
        objective="multi_step",
        static_meta=static_meta,
    )
    model_path = out_dir / "models" / "offline_multi_step.py"
    model_path.write_text(code, encoding="utf-8")
    (out_dir / "rgb_refit_summary.json").write_text(
        json.dumps(
            {
                "env": args.env,
                "source_model": args.source_model,
                "train_file": args.train_file,
                "val_file": args.val_file,
                "name": cand.name,
                "val_one_step_nrmse": fr.val_one_step,
                "val_rollout_nrmse": fr.val_rollout,
                "params": fr.params,
                "static_meta": static_meta,
                "elapsed_s": time.time() - t0,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"[rgb-refit] wrote {model_path}", flush=True)


if __name__ == "__main__":
    main()
