#!/usr/bin/env python
"""Train a lightweight SpatialSoftmax ResNet-18 3D pose extractor for Cube RGB renders.

Strictly trains only on offline dataset episodes disjoint from validation episodes
(51..56) and all evaluation episodes (seeds 42..46). Predicts 6D object coordinates:
(effector_x, effector_y, effector_z, block_x, block_y, block_z) from a single 224x224 RGB frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from visualpatchworld.general_planning_eval import select_lewm_eval_starts  # noqa: E402
from visualpatchworld.hdf5 import require_h5py, resolve_dataset_path  # noqa: E402
from visualpatchworld.lewm_env_specs import get_env_spec  # noqa: E402


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, width, dtype=np.float32),
            np.linspace(-1.0, 1.0, height, dtype=np.float32),
        )
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1)))
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1)))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        attn = F.softmax(feat.reshape(b, c, h * w), dim=-1)
        ex = torch.sum(attn * self.pos_x, dim=-1)
        ey = torch.sum(attn * self.pos_y, dim=-1)
        return torch.cat([ex, ey], dim=-1)


class CubePoseNet(nn.Module):
    """Lightweight CNN with SpatialSoftmax predicting 3D effector & block coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 224 -> 112 -> 56 -> 28 -> 14
        self.spatial_softmax = SpatialSoftmax(14, 14)
        self.head = nn.Sequential(
            nn.Linear(64 * 2 + 64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        kp = self.spatial_softmax(feat)
        gap = feat.mean(dim=(2, 3))
        return self.head(torch.cat([kp, gap], dim=-1))


def collect_excluded_episodes(h5, spec) -> Set[int]:
    excluded: Set[int] = set(range(51, 57))  # val split episodes
    for seed in (42, 43, 44, 45, 46):
        starts = select_lewm_eval_starts(
            h5, num_eval=50, goal_offset_steps=spec.goal_offset_steps, seed=seed
        )
        for s in starts:
            excluded.add(int(s.episode_index))
    return excluded


def load_frames_for_episodes(
    h5, episodes: List[int], stride: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    offsets = np.asarray(h5["ep_offset"], dtype=np.int64)
    lengths = np.asarray(h5["ep_len"], dtype=np.int64)
    pix = h5["pixels"]
    eff = h5["proprio_effector_pos"]
    blk = h5["privileged_block_0_pos"]
    img_chunks: List[np.ndarray] = []
    tgt_chunks: List[np.ndarray] = []
    for ep in episodes:
        off, ln = int(offsets[ep]), int(lengths[ep])
        ep_imgs = np.asarray(pix[off : off + ln], dtype=np.uint8)[::stride]
        ep_eff = np.asarray(eff[off : off + ln], dtype=np.float32)[::stride]
        ep_blk = np.asarray(blk[off : off + ln], dtype=np.float32)[::stride]
        img_chunks.append(ep_imgs)
        tgt_chunks.append(np.concatenate([ep_eff, ep_blk], axis=1))
    return np.concatenate(img_chunks, axis=0), np.concatenate(tgt_chunks, axis=0)


def eval_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    err = preds - targets
    eff_xyz = np.linalg.norm(err[:, :3], axis=1)
    blk_xyz = np.linalg.norm(err[:, 3:], axis=1)
    return {
        "eff_xyz_rmse": float(np.sqrt(np.mean(eff_xyz ** 2))),
        "eff_xyz_p90": float(np.percentile(eff_xyz, 90)),
        "eff_z_rmse": float(np.sqrt(np.mean(err[:, 2] ** 2))),
        "blk_xyz_rmse": float(np.sqrt(np.mean(blk_xyz ** 2))),
        "blk_xyz_p90": float(np.percentile(blk_xyz, 90)),
        "blk_z_rmse": float(np.sqrt(np.mean(err[:, 5] ** 2))),
        "all_xyz_rmse": float(np.sqrt(0.5 * (np.mean(eff_xyz ** 2) + np.mean(blk_xyz ** 2)))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num_train_eps", type=int, default=100)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out",
        default=str(ROOT / "artifacts/visualpatchworld/perception/cube_posenet_ep100.pt"),
    )
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = get_env_spec("cube")
    h5py = require_h5py()
    ds_path = resolve_dataset_path(spec.dataset, None)
    t0 = time.time()

    with h5py.File(ds_path, "r") as h5:
        excluded = collect_excluded_episodes(h5, spec)
        train_eps: List[int] = []
        ep = 0
        while len(train_eps) < args.num_train_eps:
            if ep not in excluded:
                train_eps.append(ep)
            ep += 1
        val_eps = list(range(51, 57))
        # Also sample 20 held-out eval episodes to measure true generalization
        eval_sample_eps = sorted(e for e in excluded if e >= 100)[:20]

        print(
            f"[cube-vis] train_eps={len(train_eps)} (max={max(train_eps)}, overlap_excluded=0), "
            f"val_eps={val_eps}, eval_check_eps={len(eval_sample_eps)}",
            flush=True,
        )
        tr_imgs, tr_y = load_frames_for_episodes(h5, train_eps, stride=args.stride)
        va_imgs, va_y = load_frames_for_episodes(h5, val_eps, stride=2)
        ev_imgs, ev_y = load_frames_for_episodes(h5, eval_sample_eps, stride=4)

    print(
        f"[cube-vis] loaded train={len(tr_imgs)}, val={len(va_imgs)}, eval_check={len(ev_imgs)} "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    y_mean = tr_y.mean(axis=0)
    y_std = tr_y.std(axis=0) + 1e-6

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CubePoseNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tr_x = torch.from_numpy(tr_imgs).permute(0, 3, 1, 2)  # keep uint8 on CPU to save RAM
    tr_yn = torch.from_numpy((tr_y - y_mean) / y_std)
    va_x = torch.from_numpy(va_imgs).permute(0, 3, 1, 2)
    ev_x = torch.from_numpy(ev_imgs).permute(0, 3, 1, 2)

    loader = DataLoader(
        TensorDataset(tr_x, tr_yn),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=4,
        pin_memory=True,
    )

    def predict(x_u8: torch.Tensor) -> np.ndarray:
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(x_u8), 256):
                xb = x_u8[i : i + 256].to(device, non_blocking=True).float().div_(255.0)
                outs.append(model(xb).cpu().numpy())
        return np.concatenate(outs, axis=0) * y_std + y_mean

    best_val = 1e9
    best_state = None
    best_metrics: Dict[str, Dict[str, float]] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True).float().div_(255.0)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.smooth_l1_loss(pred, yb, beta=0.1)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(xb)
            count += len(xb)
        sched.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            va_m = eval_metrics(predict(va_x), va_y)
            ev_m = eval_metrics(predict(ev_x), ev_y)
            print(
                f"[cube-vis] ep={epoch:02d}/{args.epochs} loss={loss_sum/count:.5f} "
                f"val_eff={va_m['eff_xyz_rmse']:.4f}(z={va_m['eff_z_rmse']:.4f}) "
                f"val_blk={va_m['blk_xyz_rmse']:.4f}(z={va_m['blk_z_rmse']:.4f}) | "
                f"eval_eff={ev_m['eff_xyz_rmse']:.4f}(z={ev_m['eff_z_rmse']:.4f}) "
                f"eval_blk={ev_m['blk_xyz_rmse']:.4f}(z={ev_m['blk_z_rmse']:.4f})",
                flush=True,
            )
            if va_m["all_xyz_rmse"] < best_val:
                best_val = va_m["all_xyz_rmse"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"val": va_m, "eval_check": ev_m}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": best_state,
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "num_train_eps": len(train_eps),
        "num_train_frames": len(tr_imgs),
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "metrics": best_metrics,
        "arch": "CubePoseNet_SpatialSoftmax",
    }
    torch.save(ckpt, out_path)
    (out_path.with_suffix(".json")).write_text(
        json.dumps(
            {k: v for k, v in ckpt.items() if k != "state_dict"}, indent=2, sort_keys=True
        ),
        encoding="utf-8",
    )
    print(f"[cube-vis] saved {out_path} ({time.time() - t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
