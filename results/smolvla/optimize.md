# SmolVLA optimization steps vs the fp32 baseline (5 December 2026)

Measurements for deliverable 3. Script: [`scripts/optimize_bench.py`](../../scripts/optimize_bench.py),
raw numbers: [`optimize_scan_v1.json`](optimize_scan_v1.json), [`optimize_v0_89_synthetic.json`](optimize_v0_89_synthetic.json).

**Hardware:** Kubeflow `go2-vla-gpu`, NVIDIA H200 MIG 1g.18gb slice (time-sliced, about 70 TFLOPS fp16), 2.4 CPU cores,
torch 2.12 + CUDA 13, LeRobot 0.7, torchao 0.18, batch 1. Latency = one full action chunk (`predict_action_chunk`),
median and p90 over the frames after 3 warm-up runs. Every step starts again from the fp32 baseline, and every step
sees the same frames and the same flow-matching noise.

## 1. `smolvla_go2_scan_v1` on held-out recordings (accuracy and speed)

Model from [`finetune_scan_v1.md`](finetune_scan_v1.md). Held-out episodes 20-22, every 5th frame: 184 frames, 74 turning.
Labels are the LiDAR-measured motion. Always stop gives MAE vx 0.383, wz 0.416. "Diff. to baseline" = mean absolute
difference between this step's action and the baseline's action on the same frame.

| Step | Flow steps | Weights (MB) | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Diff. to baseline | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|---|---|---|
| fp32 baseline | 10 | 1800 | 0.150 | 0.239 | 96% | 0.000 | 161.9 / 165.5 | 6.2 |
| bf16 autocast | 10 | 1800 | 0.150 | 0.239 | 96% | 0.002 | 139.4 / 143.5 | 7.2 |
| fp16 autocast | 10 | 1800 | 0.150 | 0.239 | 96% | 0.000 | 138.8 / 144.3 | 7.2 |
| bf16 weights | 10 | 900 | 0.150 | 0.240 | 96% | 0.002 | 126.2 / 129.6 | 7.9 |
| bf16 + 5 flow steps | 5 | 1800 | 0.145 | 0.231 | 97% | 0.015 | 81.0 / 86.6 | 12.3 |
| bf16 + 3 flow steps | 3 | 1800 | 0.141 | 0.226 | 99% | 0.032 | 57.7 / 59.6 | 17.3 |
| bf16 + 1 flow step | 1 | 1800 | 0.143 | 0.253 | 95% | 0.102 | 34.3 / 34.7 | 29.1 |
| int8 weights (accuracy) | 10 | 597 | 0.150 | 0.239 | 96% | 0.004 | 139.6 / 144.0 | 7.2 |
| int4 weights g128 (accuracy) | 10 | 396 | 0.170 | 0.256 | 93% | 0.052 | 140.6 / 145.4 | 7.1 |
| int8 weights torchao | 10 | 499 | 0.150 | 0.238 | 96% | 0.004 | 174.3 / 180.8 | 5.7 |
| prune 30% unstructured | 10 | 1800 | 0.145 | 0.235 | 99% | 0.075 | 141.5 / 148.3 | 7.1 |
| prune 50% unstructured | 10 | 1800 | 0.320 | 0.594 | 45% | 0.310 | 140.5 / 147.6 | 7.1 |
| prune 2:4 | 10 | 1800 | 0.298 | 0.556 | 55% | 0.298 | 141.8 / 148.7 | 7.1 |
| bf16 + compile | 10 | 1800 | 0.150 | 0.239 | 96% | 0.001 | 47.1 / 48.1 | 21.2 |
| bf16 + 3 steps + compile | 3 | 1800 | 0.141 | 0.226 | 99% | 0.032 | 23.9 / 24.3 | 41.8 |
| bf16 + 3 steps + CUDA graphs | 3 | 1800 | 0.141 | 0.225 | 99% | 0.032 | 21.1 / 21.2 | 47.4 |
| int8 torchao + 3 steps | 3 | 499 | 0.141 | 0.225 | 99% | 0.033 | 77.3 / 78.5 | 12.9 |

## 2. `smolvla_v0_89` (the model on the robot): speed only

Pawel's search policy (branch `models`). Its test data (simulated rooms) is not on Kubeflow, so this run uses 60
random camera images and a zero state with the model's real input shapes (2 cameras, 9-value state).
That measures speed, memory and size; "Diff. to baseline" is on the 10-value action output and does **not** say whether
the chosen search action changes. That needs Pawel's test set:
`python scripts/optimize_bench.py <smolvla_v0_89> <his LeRobot dataset>` (the accuracy columns are written for our 3-D
velocity actions, so they need adapting for the discrete action).

| Step | Flow steps | Weights (MB) | Diff. to baseline | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|
| fp32 baseline | 10 | 1800 | 0.000 | 218.4 / 224.6 | 4.6 |
| bf16 autocast | 10 | 1800 | 0.001 | 149.8 / 156.7 | 6.7 |
| fp16 autocast | 10 | 1800 | 0.000 | 149.9 / 161.2 | 6.7 |
| bf16 weights | 10 | 900 | 0.001 | 134.5 / 139.6 | 7.4 |
| bf16 + 5 flow steps | 5 | 1800 | 0.013 | 90.9 / 93.9 | 11.0 |
| bf16 + 3 flow steps | 3 | 1800 | 0.045 | 66.7 / 67.8 | 15.0 |
| bf16 + 1 flow step | 1 | 1800 | 0.176 | 43.5 / 45.3 | 23.0 |
| int8 weights (accuracy) | 10 | 597 | 0.004 | 150.2 / 157.4 | 6.7 |
| int4 weights g128 (accuracy) | 10 | 396 | 0.068 | 150.3 / 157.8 | 6.7 |
| int8 weights torchao | 10 | 499 | 0.001 | 191.7 / 199.6 | 5.2 |
| prune 30% unstructured | 10 | 1800 | 0.110 | 150.6 / 160.4 | 6.6 |
| prune 50% unstructured | 10 | 1800 | 0.139 | 150.0 / 153.8 | 6.7 |
| prune 2:4 | 10 | 1800 | 0.132 | 150.2 / 157.7 | 6.7 |
| bf16 + compile | 10 | 1800 | 0.000 | 53.3 / 54.0 | 18.8 |
| bf16 + 3 steps + compile | 3 | 1800 | 0.045 | 30.7 / 30.9 | 32.6 |
| bf16 + 3 steps + CUDA graphs | 3 | 1800 | 0.046 | 28.2 / 28.8 | 35.4 |
| int8 torchao + 3 steps | 3 | 499 | 0.045 | 94.5 / 97.6 | 10.6 |

## What the numbers show

- **Precision:** bf16 or fp16 changes the actions by less than 0.002 and saves only 14-38% of the time: at batch 1 the GPU waits
  on kernel launches, not on arithmetic. Storing the weights in bf16 halves them (1800 → 900 MB).
- **Fewer flow-matching steps** (10 → 3): 2.4× faster than bf16 with 10 steps on scan_v1, error and turn direction not worse on these 184 frames.
  1 step is fastest but the difference to the baseline grows to 0.10 (scan_v1) and 0.18 (v0_89).
- **torch.compile** (needs a C compiler in the container: `mamba install -c conda-forge gcc gxx`, which is lost when the
  notebook restarts): about 3× faster with identical actions. With 3 flow steps and CUDA graphs: **21 ms per chunk
  (7.7× the baseline) for scan_v1, 28 ms (7.7×) for v0_89**.
- **int8 weights:** no accuracy loss (MAE unchanged), weights 1800 → 500-600 MB. torchao's int8 kernels are **slower**
  than bf16 here (174 vs 126 ms): useful for memory on a small device, not for speed on this GPU.
- **int4 weights (group 128):** 400 MB, MAE vx 0.150 → 0.170 and turn direction 96% → 93%.
- **Pruning:** 30% unstructured costs nothing measurable; 50% unstructured and 2:4 break the policy (turn direction
  45-55%, close to guessing). Zeros are not skipped by dense GPU kernels, so pruning without sparse kernels or
  retraining gives no speed.
- **Video decoding** competes for the 2.4 CPU cores: the same fp32 model took 300 ms per chunk in `eval_offline.py`
  (decoding frames in between) and 162 ms here (frames decoded beforehand).

## Not done

- Knowledge distillation (for example a student with fewer VLM layers trained on the teacher's actions).
- ONNX / TensorRT export (TensorRT is not installed on Kubeflow).
- Accuracy of the steps on v0_89 (needs its simulated test set).
- Time on the robot loop: these are model-only numbers on the server, not end-to-end.
