# SmolVLA fine-tune v1: 23 team recordings, actions from LiDAR scan matching

**Date:** 4 December 2026 · **Hardware:** Kubeflow, H200 MIG 1g.18gb (18 GB), 2.4 CPU cores · **Software:** LeRobot 0.7, PyTorch 2.12 + CUDA 13

## Data

- 23 bags recorded on 4 December (`ep_1204_135357` … `ep_1204_143421`), 10,522 frames at 10 Hz, one camera (448 x 252).
- The bags have **no `cmd_vel`** (the dog was driven from the lecturers' dashboard). The action is therefore the motion the dog really made: `(vx, vy, wz)` from 2-D ICP between consecutive LiDAR scans (`scripts/mcap_to_lerobot.py --actions-from-scan`).
- Check of these labels: the scan yaw rate against the IMU gyro z gives a correlation of **0.86 to 0.94** per episode (all 23).
- One task text for every episode: "find the person lying on the floor and stop one meter in front of them".
- Train: episodes 0–19. Held out: episodes 20–22 (`ep_1204_143218`, `ep_1204_143332`, `ep_1204_143421`).

## Training

```bash
lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=go2/scan_v1 \
  --dataset.root=go2_data/datasets/go2_scan_v1 --dataset.episodes='[0,1,...,19]' --dataset.video_backend=pyav \
  --policy.push_to_hub=false --policy.device=cuda --policy.dtype=bfloat16 --num_workers=2 \
  --batch_size=32 --steps=10000 --save_freq=2500 --log_freq=100 \
  --output_dir=outputs/smolvla_go2_scan_v1 --job_name=smolvla_go2_scan_v1
```

100M of 450M parameters trained (SmolVLA default: vision encoder frozen). 10,000 steps in 1 h 29 min (1.9 step/s).

| Step | 100 | 1K | 2K | 4K | 6K | 8K | 10K |
|---|---|---|---|---|---|---|---|
| Loss | 1.776 | 1.008 | 0.881 | 0.653 | 0.502 | 0.462 | 0.452 |

## Offline test on the held-out episodes

`scripts/eval_offline.py`, checkpoint 10,000, every 5th frame (184 frames), a fresh action chunk per frame, first action compared with the label.

| Mean absolute error | vx (m/s) | vy (m/s) | wz (rad/s) |
|---|---|---|---|
| **Fine-tuned SmolVLA** | **0.145** | 0.073 | **0.253** |
| Always stop (0, 0, 0) | 0.383 | 0.065 | 0.416 |
| Always the training mean | 0.330 | 0.065 | 0.416 |

- Turn direction (sign of wz) right in **96%** of the 74 frames where the dog really turns (|wz| > 0.2 rad/s).
- Latency per 50-step chunk in this test: 300 ms median, 364 ms p90 (bf16, batch 1, includes pre-processing). The zero-shot probe measured 135 ms; not yet checked why this run is slower.

## Limits (read before quoting these numbers)

- Labels are the dog's measured motion, not the operator's command. The model learns "how the dog moved here", including dashboard behaviour (e.g. its own obstacle avoidance).
- Held-out episodes come from the same room, the same day and the same operator, so this is not a generalisation test.
- vy is not learned (the dog hardly walks sideways; the model is a bit worse than "always stop").
- Offline only: no closed-loop run on the robot yet.
- The checkpoint (`outputs/smolvla_go2_scan_v1/checkpoints/010000`) lives on the Kubeflow volume, which expires on 18 December 23:59.
