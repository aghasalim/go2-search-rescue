#!/usr/bin/env python3
"""Record posture-labelled frames from the Go2 camera (read only: nothing is sent to the robot).

The person in front of the dog follows a timed script (announced through the laptop speaker):
every segment is one posture, so each saved frame is labelled by the folder it lands in.
  python scripts/record_posture.py                      # lying, sitting, standing, other: 60 s each
  python scripts/record_posture.py --seconds 30 --rounds 2
  python scripts/record_posture.py --keys    # you switch the label: l lying, s sitting, t standing, o other, p pause, q quit (+ Enter)
Frames go to posture_data/<time>/<posture>/<n>.jpg at full camera resolution.
"""
import argparse
import asyncio
import os
import subprocess
import sys
import time

import websockets
from PIL import Image

import vla_foxglove as vf

vf.W = vf.H = None          # keep the camera's own resolution
POSTURES = {
    "lying": "Lie down on the floor. Change position and distance now and then.",
    "sitting": "Sit, on a chair or on the floor. Change position and distance now and then.",
    "standing": "Stand. Walk slowly around in front of the dog.",
    "other": "Kneel, crouch or crawl.",
}


def say(text):
    print(text, flush=True)
    subprocess.Popen(["say", text])


async def by_keys(bot, out, fps):
    keys = {"l": "lying", "s": "sitting", "t": "standing", "o": "other"}
    state = {"pose": None, "quit": False}
    loop = asyncio.get_running_loop()

    def on_line():
        k = sys.stdin.readline().strip().lower()[:1]
        if k == "q":
            state["quit"] = True
        elif k in keys or k == "p":
            state["pose"] = keys.get(k)
            print(f">> {state['pose'] or 'paused'}", flush=True)
    loop.add_reader(sys.stdin, on_line)
    print("Paused. Type l lying, s sitting, t standing, o other, p pause, q quit, then Enter.", flush=True)
    counts, last_t = {}, 0.0
    while not state["quit"]:
        await asyncio.sleep(1 / fps)
        pose = state["pose"]
        if pose is None or bot.frame is None or bot.frame_t == last_t:
            continue
        last_t = bot.frame_t
        os.makedirs(os.path.join(out, pose), exist_ok=True)
        k = counts.get(pose, 0)
        Image.fromarray(bot.frame).save(os.path.join(out, pose, f"k_{k:04d}.jpg"), quality=92)
        counts[pose] = k + 1
        if counts[pose] % 10 == 0:
            print(f"   {pose}: {counts[pose]}", flush=True)
    loop.remove_reader(sys.stdin)
    print("saved", counts, os.path.abspath(out))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--out", default="posture_data")
    ap.add_argument("--keys", action="store_true", help="label by typing a key + Enter instead of the timed script")
    a = ap.parse_args()
    out = os.path.join(a.out, time.strftime("%m%d_%H%M%S"))
    async with websockets.connect(f"ws://{a.robot}:8765", subprotocols=["foxglove.sdk.v1"],
                                  max_size=None) as ws:
        bot = vf.Robot(ws, a.ns)
        await bot.setup(drive=False)
        rx = asyncio.create_task(bot.receive())
        if a.keys:
            await by_keys(bot, out, a.fps)
            rx.cancel()
            return
        say("Recording starts in 10 seconds.")
        await asyncio.sleep(10)
        n = 0
        for r in range(a.rounds):
            for pose, how in POSTURES.items():
                os.makedirs(os.path.join(out, pose), exist_ok=True)
                say(f"{pose}. {how}")
                await asyncio.sleep(3)                # time to get into the posture
                end, last_t, k = time.monotonic() + a.seconds, 0.0, 0
                while time.monotonic() < end:
                    await asyncio.sleep(1 / a.fps)
                    if bot.frame is None or bot.frame_t == last_t:
                        continue                      # no new frame since the last save
                    last_t = bot.frame_t
                    Image.fromarray(bot.frame).save(os.path.join(out, pose, f"r{r}_{k:04d}.jpg"), quality=92)
                    k += 1
                n += k
                print(f"  {pose}: {k} frames", flush=True)
        say(f"Done. {n} frames saved.")
        print(os.path.abspath(out))
        rx.cancel()


if __name__ == "__main__":
    asyncio.run(main())
