#!/usr/bin/env python3
"""Optimize the fine-tuned SmolVLA step by step and compare every step with the fp32 baseline.

    python scripts/optimize_bench.py <checkpoint>/pretrained_model <dataset_root> --episodes 20,21,22 \
        --out results/smolvla/optimization_steps_server_gpu.json

Every variant sees the same held-out frames (decoded and preprocessed once, so video decoding does not
compete for the CPU) and the same flow-matching noise per frame, so a difference comes from the change only.
Per variant: action error against the label, difference to the baseline's own output, turn direction,
latency of one action chunk (median, p90), extra GPU memory while running, size of the stored weights.
Variants that need a missing package or fail are reported with the error instead of numbers.
With <dataset_root> = synthetic (random images, zero state) only speed, memory, size and the difference
to the baseline output are measured: for a model whose test data is elsewhere.
--device mps runs the same steps on an Apple GPU (the laptop that drives the dog); steps that need CUDA report an error.
"""
import argparse
import contextlib
import copy
import json
import platform
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def linears(m):
    return [x for x in m.modules() if isinstance(x, torch.nn.Linear)]


def weight_mb(m, linear_bytes=None):
    """Stored weight size; linear_bytes overrides the bytes per Linear weight (int8 = 1, int4 = 0.5)."""
    lin = {id(l.weight) for l in linears(m)}
    total = 0.0
    for p in list(m.parameters()) + list(m.buffers()):
        per = linear_bytes if (linear_bytes and id(p) in lin) else p.element_size()
        total += p.numel() * per
    return total / 1e6


@torch.no_grad()
def fake_quant(m, bits, group=None):
    """Symmetric weight-only quantization of every Linear (per output channel, or per group of inputs).
    Weights are rounded to the integer grid and stored back as floats: shows the accuracy cost only."""
    q = 2 ** (bits - 1) - 1
    for l in linears(m):
        w = l.weight.data
        W = w.reshape(-1, group) if group and w.shape[1] % group == 0 else w
        s = W.abs().amax(1, keepdim=True).clamp(min=1e-8) / q
        l.weight.data = ((W / s).round().clamp(-q, q) * s).reshape(w.shape)
    return m


@torch.no_grad()
def magnitude_prune(m, frac):
    """Unstructured pruning: zero the smallest `frac` of the weights in every Linear."""
    for l in linears(m):
        w = l.weight.data
        k = int(w.numel() * frac)
        if k:
            w[w.abs() <= w.abs().flatten().kthvalue(k).values] = 0
    return m


@torch.no_grad()
def prune_2_4(m):
    """Semi-structured 2:4 pruning: in every group of 4 inputs keep the 2 largest weights."""
    for l in linears(m):
        w = l.weight.data
        if w.shape[1] % 4 == 0:
            g = w.view(-1, 4)
            g.scatter_(1, g.abs().topk(2, dim=1, largest=False).indices, 0)
    return m


def torchao_int8(m):
    """Real int8 weight-only kernels (torchao); the int8 weights are stored, activations stay bf16."""
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    quantize_(m, Int8WeightOnlyConfig())
    return m


def compiled(m, mode):
    m.model.sample_actions = torch.compile(m.model.sample_actions, mode=mode)
    return m


def sync(dev):
    (torch.cuda if dev == "cuda" else torch.mps).synchronize() if dev != "cpu" else None


def run(p, data, noises, post, steps, dtype, dev="cuda"):
    p.config.num_steps = steps
    p.model.config.num_steps = steps
    ctx = (lambda: torch.autocast(dev, dtype=dtype)) if dtype else contextlib.nullcontext
    cuda = dev == "cuda"                              # peak memory is only counted on CUDA
    sync(dev)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated() if cuda else 0
    pred, lat = [], []
    for (x, _), n in zip(data, noises):
        p.reset()
        sync(dev)
        t = time.perf_counter()
        with torch.inference_mode(), ctx():
            a = p.predict_action_chunk(dict(x), noise=n)
        sync(dev)
        lat.append(time.perf_counter() - t)
        pred.append(post(a[:, 0].float()).float().cpu().numpy().reshape(-1))
    lat = np.sort(lat[3:]) * 1000                      # first 3 = warm-up (and compilation)
    extra = (torch.cuda.max_memory_allocated() - before) / 1e9 if cuda else None
    return np.array(pred), float(np.median(lat)), float(lat[int(len(lat) * 0.9)]), extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("root")
    ap.add_argument("--repo-id", default="go2/scan_v1")
    ap.add_argument("--episodes", default="20,21,22")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--task", default="find the person lying on the floor", help="prompt for synthetic inputs")
    ap.add_argument("--only", default="", help="comma list of variant names to run (default: all)")
    ap.add_argument("--out", default="optimize.json")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--layers", type=int, default=0, help="cut to the first N VLM and expert layers before the steps: the "
                    "speed and size of an N-layer student (distill_smolvla.py); untrained, so its actions mean nothing")
    ap.add_argument("--half", default="bf16", choices=["bf16", "fp16"], help="dtype of the 'bf16' steps (mps: fp16)")
    a = ap.parse_args()

    eps = [int(x) for x in a.episodes.split(",")]
    dev = a.device
    base = SmolVLAPolicy.from_pretrained(a.ckpt).to(dev).float()
    if a.layers:
        from distill_smolvla import shrink
        base = shrink(base, a.layers)
    base.train(False)
    pre, post = make_pre_post_processors(base.config, pretrained_path=a.ckpt,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
    data = []
    if a.root == "synthetic":
        # config.input_features can still list the base model's inputs (3 cameras, 6-D state);
        # the normalizer stats hold what the model was really trained on
        stats = next((st.stats for st in getattr(pre, "steps", []) if getattr(st, "stats", None)), {})
        feats = {k: (list(stats[k]["mean"].shape) if "state" in k else f.shape)
                 for k, f in base.config.input_features.items() if not stats or k in stats}
        for _ in range(60):
            b = {k: torch.rand(*shape) if "image" in k else torch.zeros(*shape) for k, shape in feats.items()}
            data.append((pre({**b, "task": a.task}), None))
        true = None
    else:
        ds = LeRobotDataset(a.repo_id, root=a.root, episodes=eps, video_backend="pyav")
        keys = [k for k in base.config.input_features if k in ds.features]  # camera2/3 of the base model are absent
        for i in range(0, len(ds), a.stride):
            it = ds[i]
            data.append((pre({**{k: it[k] for k in keys}, "task": it["task"]}), it["action"].numpy()[:3]))
        true = np.array([y for _, y in data])
    g = torch.Generator(device=dev).manual_seed(0)
    noises = [torch.randn(1, base.config.chunk_size, base.config.max_action_dim, device=dev, generator=g)
              for _ in data]
    bf16 = torch.bfloat16 if a.half == "bf16" else torch.float16   # the rows keep their bf16 names

    # name, transform of a fresh fp32 copy, autocast dtype (bf16 weights need it too: inputs stay fp32),
    # flow steps, bytes per Linear weight (None = as stored)
    variants = [
        ("fp32 baseline", lambda m: m, None, 10, None),
        ("bf16 autocast", lambda m: m, bf16, 10, None),
        ("fp16 autocast", lambda m: m, torch.float16, 10, None),
        ("bf16 weights", lambda m: m.to(bf16), bf16, 10, None),
        ("bf16 + 5 flow steps", lambda m: m, bf16, 5, None),
        ("bf16 + 3 flow steps", lambda m: m, bf16, 3, None),
        ("bf16 + 1 flow step", lambda m: m, bf16, 1, None),
        ("fp32 + 3 flow steps", lambda m: m, None, 3, None),            # where autocast is slower (Apple GPU)
        ("bf16 weights + 3 flow steps", lambda m: m.to(bf16), bf16, 3, None),
        ("int8 weights (accuracy)", lambda m: fake_quant(m, 8), bf16, 10, 1),
        ("int4 weights g128 (accuracy)", lambda m: fake_quant(m, 4, 128), bf16, 10, 0.5),
        ("int8 weights torchao", lambda m: torchao_int8(m.to(bf16)), bf16, 10, 1),
        ("prune 30% unstructured", lambda m: magnitude_prune(m, 0.3), bf16, 10, None),
        ("prune 50% unstructured", lambda m: magnitude_prune(m, 0.5), bf16, 10, None),
        ("prune 2:4", prune_2_4, bf16, 10, None),
        ("bf16 + compile", lambda m: compiled(m, "default"), bf16, 10, None),
        ("bf16 + 3 steps + compile", lambda m: compiled(m, "default"), bf16, 3, None),
        ("bf16 + 3 steps + CUDA graphs", lambda m: compiled(m, "reduce-overhead"), bf16, 3, None),
        ("int8 torchao + 3 steps", lambda m: torchao_int8(m.to(bf16)), bf16, 3, 1),
    ]
    only = set(filter(None, a.only.split(",")))
    rows, ref = [], None
    for name, tf, dtype, steps, lin_bytes in variants:
        if only and name not in only and name != "fp32 baseline":
            continue
        row = {"variant": name, "flow_steps": steps}
        try:
            m = tf(copy.deepcopy(base))
            row["weights_MB"] = round(weight_mb(m, lin_bytes), 1)
            pred, med, p90, extra = run(m, data, noises, post, steps, dtype, dev)
            del m
            if ref is None:
                ref = pred
            row["diff_to_baseline"] = round(float(np.abs(pred - ref).mean()), 4)   # all action dims
            if true is not None:
                pred, turning = pred[:, :3], np.abs(true[:, 2]) > 0.2
                mae = np.abs(pred - true).mean(0)
                row.update({
                    "mae_vx": round(float(mae[0]), 3), "mae_vy": round(float(mae[1]), 3),
                    "mae_wz": round(float(mae[2]), 3),
                    "turn_dir": round(float(np.mean(np.sign(pred[turning, 2]) == np.sign(true[turning, 2]))), 3)})
            row.update({
                "latency_ms_median": round(med, 1), "latency_ms_p90": round(p90, 1),
                "chunks_per_s": round(1000 / med, 1), "extra_gpu_GB": None if extra is None else round(extra, 2)})
        except Exception as e:                          # missing package, unsupported op: report and go on
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        (torch.cuda if dev == "cuda" else torch.mps).empty_cache() if dev != "cpu" else None
        rows.append(row)
        print(json.dumps(row), flush=True)

    meta = {"checkpoint": a.ckpt, "frames": len(data), "torch": torch.__version__, "half": a.half, "layers": a.layers or 16,
            "gpu": torch.cuda.get_device_name() if dev == "cuda" else f"{dev} ({platform.processor()} {platform.machine()})"}
    if true is not None:
        meta.update({"episodes": eps, "turning_frames": int((np.abs(true[:, 2]) > 0.2).sum()),
                     "always_stop_mae": [round(float(x), 3) for x in np.abs(true).mean(0)]})
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(meta))


def _self_check():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 4))
    w = m[0].weight.data.clone()
    fake_quant(m, 8)
    assert (m[0].weight - w).abs().max() <= w.abs().max() / 127 / 2 + 1e-6
    m[0].weight.data = w.clone()
    prune_2_4(m)
    assert (m[0].weight.view(-1, 4) != 0).sum(1).le(2).all()
    m[0].weight.data = w.clone()
    magnitude_prune(m, 0.5)
    assert (m[0].weight == 0).sum() == 16


if __name__ == "__main__":
    _self_check()
    main()
