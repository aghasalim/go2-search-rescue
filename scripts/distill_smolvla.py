#!/usr/bin/env python3
"""Distill the fine-tuned SmolVLA (teacher) into a student with the first N of its 16 VLM and expert layers.

    python scripts/distill_smolvla.py <teacher>/pretrained_model go2_data/datasets/go2_scan_v1 \
        outputs/smolvla_scan_v1_student8 --layers 8 --steps 3000

The student starts as a copy of the teacher with the last layers removed. The VLM stays frozen (as in the
teacher's fine-tuning): its first N layers give exactly the teacher's keys and values, so only the N action-expert
layers and the projections learn to make up for the missing ones. Every step the student is trained with the
flow-matching loss on the teacher's own action chunk (weight --alpha) and on the recorded label (1 - alpha).
--alpha 0 trains on labels only (the same small model without a teacher); --steps 0 saves the cut model untrained.
--init continues training an earlier student (e.g. more steps for the 2-layer one).
The output folder loads like any LeRobot checkpoint, so scripts/optimize_bench.py measures it.
"""
import argparse
import copy
import json
import math
import os
import shutil
import time

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def shrink(policy, n):
    """Keep the first n VLM and expert layers. The pattern of self/cross-attention layers stays the same."""
    vwe = policy.model.vlm_with_expert
    text = vwe.get_vlm_model().text_model
    assert n <= len(text.layers) and len(text.layers) == len(vwe.lm_expert.layers)
    text.layers = text.layers[:n]
    vwe.lm_expert.layers = vwe.lm_expert.layers[:n]
    vwe.num_vlm_layers = vwe.num_expert_layers = n
    policy.config.num_vlm_layers = policy.config.num_expert_layers = n
    policy.config.load_vlm_weights = False      # all weights come from model.safetensors when loading
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher")
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--repo-id", default="go2/scan_v1")
    ap.add_argument("--episodes", default=",".join(map(str, range(20))))
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--init", help="continue from this student checkpoint instead of cutting the teacher")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of the teacher target (1 - alpha: label)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--zero-state", action="store_true",
                    help="train without the previous command (it learned to copy it and got stuck turning)")
    a = ap.parse_args()
    torch.manual_seed(0)

    teacher = SmolVLAPolicy.from_pretrained(a.teacher).to("cuda").float()
    student = shrink(copy.deepcopy(teacher), a.layers)  # copies the teacher's trainable flags (VLM frozen)
    if a.init:                                          # same structure, the student's trained weights
        init = SmolVLAPolicy.from_pretrained(a.init).to("cuda").float()
        assert init.config.num_expert_layers == a.layers, (init.config.num_expert_layers, a.layers)
        student.load_state_dict(init.state_dict())
        del init
    teacher.requires_grad_(False)
    teacher.train(False)
    pre, _ = make_pre_post_processors(teacher.config, pretrained_path=a.teacher)
    adim = teacher.config.action_feature.shape[0]
    params = [p for p in student.parameters() if p.requires_grad]
    print(f"teacher {sum(p.numel() for p in teacher.parameters()) / 1e6:.0f}M, "
          f"student {sum(p.numel() for p in student.parameters()) / 1e6:.0f}M "
          f"({sum(p.numel() for p in params) / 1e6:.0f}M trained)", flush=True)

    if a.steps:
        fps = LeRobotDatasetMetadata(a.repo_id, root=a.root).fps
        ds = LeRobotDataset(a.repo_id, root=a.root, episodes=[int(x) for x in a.episodes.split(",")],
                            delta_timestamps={"action": [i / fps for i in range(teacher.config.chunk_size)]},
                            video_backend="pyav")
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                         drop_last=True, pin_memory=True, persistent_workers=a.workers > 0)
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=1e-10)
        warm = min(100, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.1 + 0.45 * (1 + math.cos(math.pi * (s - warm) / (a.steps - warm))))
        print(f"{len(ds)} frames, {a.steps} steps x {a.batch} = {a.steps * a.batch / len(ds):.1f} epochs", flush=True)
        student.train()
        step, t0, run = 0, time.time(), {"teacher": 0.0, "label": 0.0}
        while step < a.steps:
            for raw in dl:
                if a.zero_state:
                    raw["observation.state"] = torch.zeros_like(raw["observation.state"])
                batch = pre(raw)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = 0.0
                    if a.alpha > 0:
                        with torch.no_grad():
                            target = teacher.predict_action_chunk(batch)[..., :adim].float()
                        teacher.reset()
                        lt, _ = student.forward({**batch, "action": target,
                                                 "action_is_pad": torch.zeros_like(batch["action_is_pad"])})
                        loss = loss + a.alpha * lt
                        run["teacher"] += lt.item()
                    if a.alpha < 1:
                        ly, _ = student.forward(batch)
                        loss = loss + (1 - a.alpha) * ly
                        run["label"] += ly.item()
                student.train()                         # predict_action_chunk never touches the student
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                opt.step()
                sched.step()
                step += 1
                if step % 50 == 0 or step == a.steps:
                    print(json.dumps({"step": step, "loss_teacher": round(run["teacher"] / 50, 4),
                                      "loss_label": round(run["label"] / 50, 4), "lr": sched.get_last_lr()[0],
                                      "s_per_step": round((time.time() - t0) / step, 2)}), flush=True)
                    run = {"teacher": 0.0, "label": 0.0}
                if step == a.steps:
                    break

    student.train(False)
    student.save_pretrained(a.out)
    for f in os.listdir(a.teacher):                     # processors, normalizer stats, tokenizer
        src = os.path.join(a.teacher, f)
        if f in ("model.safetensors", "config.json", "train_config.json"):
            continue
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(a.out, f))
    json.dump(vars(a), open(os.path.join(a.out, "distill_config.json"), "w"), indent=1)

    # check: the saved student loads back with the same structure and the same weights. LeRobot keeps part of the
    # expert in bf16 when it loads SmolVLA (the teacher too), so those match after rounding to bf16.
    back = SmolVLAPolicy.from_pretrained(a.out).to("cuda").float()
    s, b = student.state_dict(), back.state_dict()
    assert s.keys() == b.keys(), set(s) ^ set(b)
    bad = [k for k in s if not (torch.equal(s[k], b[k]) or torch.equal(s[k].bfloat16(), b[k].bfloat16()))]
    assert not bad, bad[:5]
    print(f"saved {a.out}, reload ok ({len(s)} tensors)", flush=True)


if __name__ == "__main__":
    main()
