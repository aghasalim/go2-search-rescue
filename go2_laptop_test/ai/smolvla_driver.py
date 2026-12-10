#!/usr/bin/env python3
"""Optional: SmolVLA (Salim's fine-tuned smolvla_go2_scan_v1) suggests the search moves of the AI pilot. Laptop only.

Runs natively on the Mac (Apple GPU; Docker on a Mac has none). It never drives the dog: it reads the raw camera from
controller/server.py (GET /frame.jpg) and sends its move to POST /ai/vla. The pilot in the controller uses that move only
while it is searching (no order, no lying person in view) and this search has had no LiDAR map at all (with one, its own
map search wins: SmolVLA remembers nothing, so it cannot finish a room; /autonomy says so in "vla", and the model then
idles, so it does not slow down the map and the detector on this laptop), passes it through its obstacle rule, and the
controller sends it only while the AI is in charge, so STOP, Pause AI and the sticks work as without SmolVLA. Stopping
this script = the pilot searches by itself again (turn, walk, repeat). SmolVLA was trained to stop 1 m in front of a
person: when its move stays zero for 3 s, the pilot turns and walks on by itself before taking SmolVLA's moves again.
  python3.12 -m venv ai/.venv && ai/.venv/bin/pip install "lerobot[smolvla]"
  gh release download scan_v1-model -R AldazRafa/go2-search-rescue -p smolvla_go2_scan_v1.zip -D ~ && unzip ~/smolvla_go2_scan_v1.zip -d ~
  ai/.venv/bin/python ai/smolvla_driver.py ~/smolvla_go2_scan_v1
Model loading and inference are Salim's scripts/vla_foxglove.py (main branch). Not run here yet: no lerobot on this Mac.
"""
import argparse
import io
import json
import os
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image

W, H = 448, 252     # same as Salim's scripts/mcap_to_lerobot.py (training input)
TASK = "find the person lying on the floor and stop one meter in front of them"


def load(model, replan, steps):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    p = SmolVLAPolicy.from_pretrained(model).to(dev)
    p.train(False)
    p.config.n_action_steps = replan     # replan often instead of 50 steps open loop
    p.config.num_steps = steps           # flow-matching steps: fewer is faster
    pre, post = make_pre_post_processors(p.config, pretrained_path=model,
                                         preprocessor_overrides={"device_processor": {"device": dev}})
    p.reset()
    return p, pre, post, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--token", default=None, help="default: the kit's .access_word")
    ap.add_argument("--rate", type=float, default=10.0)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    a = ap.parse_args()
    word = Path(__file__).resolve().parents[1] / ".access_word"
    token = a.token if a.token is not None else (word.read_text().strip() if word.exists() else "")
    q = f"?t={quote(token)}" if token else ""
    get = lambda p: urlopen(f"{a.server}{p}{q}", timeout=2).read()

    t = time.monotonic()
    policy, pre, post, dev = load(os.path.expanduser(a.model), a.replan, a.steps)
    print(f"SmolVLA on {dev} in {time.monotonic() - t:.0f} s; suggesting search moves to {a.server}", flush=True)
    prev, n = (0.0, 0.0, 0.0), 0
    while True:
        t0 = time.monotonic()
        try:
            auto = json.loads(get("/autonomy"))
            if auto["mode"] != "auto" or auto["decision"] != "SEARCH" or not auto.get("vla", True):   # only a map-less search uses it
                policy.reset()
                prev = (0.0, 0.0, 0.0)
                time.sleep(0.2)
                continue
            img = Image.open(io.BytesIO(get("/frame.jpg"))).convert("RGB").resize((W, H))
            x = pre({"observation.images.camera1": torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0,
                     "observation.state": torch.tensor(prev, dtype=torch.float32), "task": TASK})
            with torch.inference_mode():
                act = post(policy.select_action(x)).float().cpu().numpy().reshape(-1)[:3]
            prev = tuple(float(v) for v in act)
            body = json.dumps(dict(zip(("vx", "vy", "wz"), prev))).encode()
            urlopen(Request(f"{a.server}/ai/vla{q}", data=body, headers={"Content-Type": "application/json"}), timeout=2)
            n += 1
            if n % 10 == 0:
                print(f"suggest vx {prev[0]:+.2f} vy {prev[1]:+.2f} wz {prev[2]:+.2f} "
                      f"({(time.monotonic() - t0) * 1000:.0f} ms)", flush=True)
        except OSError as e:   # controller restarting, no camera frame yet: the pilot searches by itself meanwhile
            print(f"waiting for the controller: {e}", flush=True)
            time.sleep(1.0)
        time.sleep(max(0.0, 1.0 / a.rate - (time.monotonic() - t0)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("stopped (the pilot searches by itself again)")
