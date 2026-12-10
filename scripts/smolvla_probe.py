"""Zero-shot SmolVLA baseline: load time, size, I/O shapes, latency of one full action chunk.

    LD_LIBRARY_PATH=/opt/conda/lib python scripts/smolvla_probe.py   # on the Kubeflow notebook
Dummy observations, fp32, batch 1. Output: results/smolvla/pretrained_smolvla_speed.txt
"""
import time, torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
mid = "lerobot/smolvla_base"
t = time.time(); p = SmolVLAPolicy.from_pretrained(mid).to("cuda").eval()
print("load_s", round(time.time() - t, 1))
print("params_M", round(sum(x.numel() for x in p.parameters()) / 1e6, 1))
for k, f in p.config.input_features.items(): print("in ", k, f.type, f.shape)
for k, f in p.config.output_features.items(): print("out", k, f.type, f.shape)
print("chunk", p.config.chunk_size, "n_action_steps", p.config.n_action_steps)
pre, post = make_pre_post_processors(p.config, pretrained_path=mid)
def obs():
    b = {k: (torch.rand(*f.shape) if "image" in k else torch.zeros(*f.shape)) for k, f in p.config.input_features.items()}
    b["task"] = "find the person lying on the floor"
    return b
torch.cuda.reset_peak_memory_stats()
lat = []
for i in range(23):
    p.reset()                      # force a full new action chunk every time
    x = pre(obs())
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.inference_mode(): a = p.select_action(x)
    torch.cuda.synchronize(); lat.append(time.perf_counter() - t)
a = post(a)
print("action", tuple(a.shape))
lat = sorted(lat[3:])              # drop 3 warm-up runs
print("latency_ms median", round(lat[len(lat)//2]*1000, 1), "p90", round(lat[int(len(lat)*0.9)]*1000, 1), "min", round(lat[0]*1000, 1))
print("peak_gpu_GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
