#!/usr/bin/env python3
"""Record posture-labelled frames from the Go2 camera (read only: nothing is sent to the robot).

The person in front of the dog follows a timed script (announced through the laptop speaker):
every segment is one posture, so each saved frame is labelled by the folder it lands in.
  python scripts/record_posture.py                      # lying, sitting, standing, other: 60 s each
  python scripts/record_posture.py --seconds 30 --rounds 2
Frames go to posture_data/<time>/<posture>/<n>.jpg at full camera resolution.
"""
import argparse
import asyncio
import os
import subprocess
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


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="10.32.1.59")
    ap.add_argument("--ns", default="/go2_01")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--out", default="posture_data")
    a = ap.parse_args()
    out = os.path.join(a.out, time.strftime("%m%d_%H%M%S"))
    async with websockets.connect(f"ws://{a.robot}:8765", subprotocols=["foxglove.sdk.v1"],
                                  max_size=None) as ws:
        bot = vf.Robot(ws, a.ns)
        await bot.setup(drive=False)
        rx = asyncio.create_task(bot.receive())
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
