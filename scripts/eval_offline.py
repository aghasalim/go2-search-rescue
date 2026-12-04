#!/usr/bin/env python3
"""Offline check of a fine-tuned SmolVLA on held-out episodes: action error against simple baselines.

    python scripts/eval_offline.py <checkpoint>/pretrained_model <dataset_root> --episodes 20,21,22

For every --stride-th frame: fresh action chunk (policy.reset), compare its first action with the label.
Baselines: always stop (0, 0, 0) and always the training mean. Also: turn direction accuracy
(sign of wz when the dog really turns) and latency per chunk.
"""
import argparse
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def report(name, err):
    mae = np.abs(err).mean(0)
    return f"{name:<14} MAE vx {mae[0]:.3f} m/s  vy {mae[1]:.3f} m/s  wz {mae[2]:.3f} rad/s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("root")
    ap.add_argument("--repo-id", default="go2/scan_v1")
    ap.add_argument("--episodes", default="20,21,22")
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()

    eps = [int(x) for x in a.episodes.split(",")]
    ds = LeRobotDataset(a.repo_id, root=a.root, episodes=eps, video_backend="pyav")
    p = SmolVLAPolicy.from_pretrained(a.ckpt).to("cuda")
    p.train(False)                                  # inference mode (no dropout)
    pre, post = make_pre_post_processors(p.config, pretrained_path=a.ckpt)
    keys = [k for k in p.config.input_features if k in ds.features]   # camera2/3 of the base model are absent

    pred, true, lat = [], [], []
    for i in range(0, len(ds), a.stride):
        item = ds[i]
        x = pre({**{k: item[k] for k in keys}, "task": item["task"]})
        p.reset()                                   # fresh chunk for every frame
        torch.cuda.synchronize(); t = time.perf_counter()
        with torch.inference_mode():
            act = p.select_action(x)
        torch.cuda.synchronize(); lat.append(time.perf_counter() - t)
        pred.append(post(act).float().cpu().numpy().reshape(-1)[:3])
        true.append(item["action"].numpy()[:3])
    pred, true = np.array(pred), np.array(true)
    mean = np.array(LeRobotDataset(a.repo_id, root=a.root, video_backend="pyav").meta.stats["action"]["mean"])[:3]

    turning = np.abs(true[:, 2]) > 0.2
    lat = np.sort(lat[3:]) * 1000
    print(f"episodes {eps}, {len(true)} frames (every {a.stride}th)")
    print(report("model", pred - true))
    print(report("always stop", -true))
    print(report("always mean", mean - true))
    print(f"turn direction right: {np.mean(np.sign(pred[turning, 2]) == np.sign(true[turning, 2])):.0%} "
          f"of {turning.sum()} turning frames")
    print(f"latency per chunk: median {np.median(lat):.1f} ms, p90 {lat[int(len(lat) * 0.9)]:.1f} ms")


if __name__ == "__main__":
    main()
