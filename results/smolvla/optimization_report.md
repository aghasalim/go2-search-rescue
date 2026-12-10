# SmolVLA optimization steps vs the fp32 baseline (5 December 2026)

Measurements for deliverable 3. Script: [`scripts/optimize_bench.py`](../../scripts/optimize_bench.py),
raw numbers: [`optimization_steps_server_gpu.json`](optimization_steps_server_gpu.json), [`optimization_steps_server_gpu_robot_model.json`](optimization_steps_server_gpu_robot_model.json).

**Hardware:** Kubeflow `go2-vla-gpu`, NVIDIA H200 MIG 1g.18gb slice (time-sliced, about 70 TFLOPS fp16), 2.4 CPU cores,
torch 2.12 + CUDA 13, LeRobot 0.7, torchao 0.18, batch 1. Latency = one full action chunk (`predict_action_chunk`),
median and p90 over the frames after 3 warm-up runs. Every step starts again from the fp32 baseline, and every step
sees the same frames and the same flow-matching noise.

## Names used in this report

Models:

| Name | What it is |
|---|---|
| `smolvla_base` | SmolVLA as published by LeRobot, not trained on our data (450M parameters, 16 layers). |
| `smolvla_go2_scan_v1` | Our fine-tune of `smolvla_base` on the 23 team recordings. "scan" = the action labels come from LiDAR scan matching, "v1" = first version. This is the **baseline** (fp32) of every table and the **teacher** of the students. |
| `smolvla_v0_89` | The model on the robot; only its speed is measured (section 2). |
| student, 8 / 4 / 2 layers | `smolvla_go2_scan_v1` with only its first 8, 4 or 2 layers, trained again: to copy the teacher (distillation) or on the recorded labels only. |
| `explore_student2` | The 2-layer student, retrained to explore from the map image. The 2 = 2 layers. |
| `explore_student3` | Also 2 layers. The 3 = third training run: same student without the previous command as input. |

Files in this folder:

| File | What is in it |
|---|---|
| `optimization_report.md` | This report. |
| `finetune_report.md` | How `smolvla_go2_scan_v1` was trained. |
| `pretrained_smolvla_speed.txt` | Speed of `smolvla_base` before any training. |
| `optimization_steps_server_gpu.json` | Every optimization step on the Kubeflow GPU, baseline model (section 1). |
| `optimization_steps_server_gpu_robot_model.json` | The same steps for `smolvla_v0_89` (section 2). |
| `distillation_8_layers.json` | The 8-layer students (section 3). |
| `distillation_4_and_2_layers.json` | The 4-layer and 2-layer students (section 3). |
| `tensorrt_full_model.json`, `tensorrt_full_model_int8.json` | TensorRT engines of the 16-layer model (section 4). |
| `tensorrt_small_model_4_layers.json`, `tensorrt_small_model_2_layers.json` | TensorRT engines of the students (section 4). |
| `tensorrt_person_detector.json` | TensorRT engine of the YOLO person detector (section 4). |
| `optimization_steps_mac_m4.json` | Every optimization step on the MacBook M4 (section 6). |
| `mac_m4_full_model_16_layers.json`, `mac_m4_small_model_2_layers.json` | 16-layer model and 2-layer student on the MacBook M4 (section 6). |

## Summary: from the baseline to the deployed model

Each row keeps the steps above it; every row is compared with the fp32 baseline on the same 184 held-out frames
(`smolvla_go2_scan_v1`, episodes 20-22, same flow-matching noise). Numbers come from the sections below.

| # | Step (cumulative) | Model size (MB) | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Latency median (ms) | Chunks/s | Speed-up vs baseline |
|---|---|---|---|---|---|---|---|---|
| 0 | fp32 baseline, 10 flow steps, PyTorch | 1800 | 0.150 | 0.239 | 96% | 161.9 | 6.2 | 1.0× |
| 1 | + bf16 weights (quantization) | 900 | 0.150 | 0.240 | 96% | 126.2 | 7.9 | 1.3× |
| 2 | + 3 flow-matching steps instead of 10 | 1800 ² | 0.141 | 0.226 | 99% | 57.7 | 17.3 | 2.8× |
| 3 | + CUDA graphs (compiled) | 1800 ² | 0.141 | 0.225 | 99% | 21.1 | 47.4 | 7.7× |
| 4 | + TensorRT bf16 engine instead of PyTorch | 893 | 0.141 | 0.225 | 99% | 11.9 | 84.0 | 13.6× |
| 5 | + distillation to 2 of 16 layers, TensorRT bf16 | 442 | 0.144 ¹ | 0.245 | 95% | 5.9 | 169.5 | 27.4× |

¹ The 2-layer engine gives the same actions as the 2-layer student in PyTorch to 0.0014 (section 4), so its vx error is
the student's (section 3).
² Rows 2 and 3 were measured with bf16 autocast (fp32 weights cast on the fly); the TensorRT engines store bf16 weights.
With about 2 ms of preprocessing, step 5 is a full policy step in about 8 ms on the
H200 MIG 1g.18gb slice (about 70 TFLOPS fp16, under the project's 100 TFLOPS limit for external compute).

**On the laptop that drives the dog (Apple M4, section 6):** fp32 baseline 272 ms per chunk (3.7/s) → 3 flow steps
163 ms (6.2/s) → 2-layer student with fp16 weights 101 ms (9.9/s, 453 MB): 2.7× faster. TensorRT and CUDA graphs do
not exist there, and half precision alone gives no speed.

**Tried and dropped** (each against the same baseline):

| Step | Result | Why it was dropped |
|---|---|---|
| int8 weights, torchao | same accuracy, 499 MB, 174.3 ms | slower than bf16 on this GPU (126.2 ms) |
| int4 weights, group 128 | 396 MB, MAE vx 0.170, turn 93% | accuracy loss, no speed gain (140.6 ms) |
| int8 TensorRT engine (weights and activations) | 554 MB, MAE wz 0.351, turn 90%, 14.0 ms | slower and less accurate than the bf16 engine |
| 30% unstructured pruning | MAE vx 0.145, turn 99%, 141.5 ms | no speed gain: dense kernels do not skip zeros |
| 50% unstructured / 2:4 pruning | turn direction 45-55% | breaks the policy without retraining |
| 1 flow step | 34.3 ms, difference to baseline 0.102, MAE wz 0.253 | 3 steps are as accurate as 10; 1 step is not |

## 1. `smolvla_go2_scan_v1` on held-out recordings (accuracy and speed)

Model from [`finetune_report.md`](finetune_report.md). Held-out episodes 20-22, every 5th frame: 184 frames, 74 turning.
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

## 3. Distillation of `smolvla_go2_scan_v1` (6 December 2026)

Script: [`scripts/distill_smolvla.py`](../../scripts/distill_smolvla.py), raw numbers: [`distillation_8_layers.json`](distillation_8_layers.json).
Student = the fine-tuned model with only the first 8 of its 16 VLM layers and 8 of its 16 action-expert layers
(450M → 322M parameters). The VLM stays frozen, as in the original fine-tuning, so its first 8 layers give exactly the
teacher's values; only the 8 expert layers and the projections (51M parameters) are trained. 3000 steps, batch 16,
lr 1e-4 with cosine decay, episodes 0-19 (the teacher's training episodes). Three students:

- **cut**: layers removed, no training.
- **distilled**: every step 50% flow-matching loss on the teacher's own action chunk (teacher in bf16, 10 flow steps) and
  50% on the recorded label. 0.77 s per step, 39 min.
- **labels only**: the same student trained on the recorded labels alone (no teacher). 0.27 s per step, 14 min.

Same 184 held-out frames and noise as section 1; all four models measured again in the same session.

| Model | Step | Weights fp32 (MB) | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|---|---|
| teacher (16 layers) | fp32 baseline | 1800 | 0.150 | 0.239 | 96% | 161.2 / 164.6 | 6.2 |
| teacher (16 layers) | bf16 + 3 steps + CUDA graphs | 1800 | 0.141 | 0.225 | 99% | 20.7 / 20.9 | 48.2 |
| cut (8 layers) | fp32 baseline | 1289 | 0.218 | 0.301 | 96% | 110.4 / 112.4 | 9.1 |
| cut (8 layers) | bf16 + 3 steps + CUDA graphs | 1289 | 0.229 | 0.335 | 97% | 14.5 / 14.6 | 68.7 |
| distilled (8 layers) | fp32 baseline | 1289 | 0.148 | 0.254 | 95% | 109.6 / 110.9 | 9.1 |
| distilled (8 layers) | bf16 + 3 steps + CUDA graphs | 1289 | 0.135 | 0.229 | 95% | 14.5 / 14.6 | 68.8 |
| labels only (8 layers) | fp32 baseline | 1289 | 0.146 | 0.259 | 96% | 109.5 / 111.9 | 9.1 |
| labels only (8 layers) | bf16 + 3 steps + CUDA graphs | 1289 | 0.129 | 0.238 | 96% | 14.5 / 14.6 | 69.2 |

The bf16 + 3 flow steps rows (without CUDA graphs) are in the JSON: 57.2 ms for the teacher, 34.8-35.0 ms for the students.
In bf16 the student weights are 645 MB (teacher 900 MB).

**Smaller students (7 December 2026).** Same recipe with 4 and 2 layers (258M and 226M parameters), raw numbers:
[`distillation_4_and_2_layers.json`](distillation_4_and_2_layers.json). Training took 0.78 s per step for the 4-layer distilled
student (it shared the GPU with a TensorRT build), 0.31 s for 4 layers on labels only and 0.69 s for 2 layers distilled.
Same 184 frames and noise; the latencies were measured with nothing else on the GPU.

| Model | Step | Weights fp32 (MB) | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|---|---|
| distilled (4 layers) | fp32 baseline | 1034 | 0.155 | 0.268 | 95% | 83.8 / 84.5 | 11.9 |
| distilled (4 layers) | bf16 + 3 steps + CUDA graphs | 1034 | 0.142 | 0.245 | 93% | 11.4 / 11.5 | 87.3 |
| labels only (4 layers) | fp32 baseline | 1034 | 0.158 | 0.278 | 96% | 85.1 / 90.3 | 11.8 |
| labels only (4 layers) | bf16 + 3 steps + CUDA graphs | 1034 | 0.139 | 0.246 | 96% | 11.5 / 11.5 | 87.3 |
| distilled (2 layers) | fp32 baseline | 906 | 0.163 | 0.274 | 96% | 70.9 / 71.6 | 14.1 |
| distilled (2 layers) | bf16 + 3 steps + CUDA graphs | 906 | 0.144 | 0.246 | 95% | 9.9 / 10.0 | 100.5 |

## 4. ONNX and TensorRT (7 December 2026)

Script: [`scripts/export_trt.py`](../../scripts/export_trt.py), raw numbers: [`tensorrt_full_model.json`](tensorrt_full_model.json),
[`tensorrt_person_detector.json`](tensorrt_person_detector.json). TensorRT 11.5.0.63 (`pip install tensorrt-cu13`), torch 2.12, same GPU slice.
An engine is built for one GPU and TensorRT version: these `.plan` files do not run on another device, they have to be
built again there from the ONNX file.

### SmolVLA (`smolvla_go2_scan_v1`, 3 flow steps)

The exported graph is `sample_actions` at batch 1: image encoder, VLM, action expert and the 3 flow-matching steps,
inputs already resized and tokenized. Same 184 held-out frames and noise as section 1. Exported with the new
`torch.onnx` exporter (`dynamo=True`, 72 s, 1.6 GB with external weights).

| Variant | File (MB) | Diff. to PyTorch fp32 | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|---|---|
| PyTorch fp32 | 1800 | 0.0000 | 0.141 | 0.225 | 99% | 95.8 / 98.3 | 10.4 |
| PyTorch bf16 autocast | 1800 | 0.0017 | 0.141 | 0.226 | 99% | 55.5 / 57.6 | 18.0 |
| PyTorch bf16 + CUDA graphs | 1800 | 0.0014 | 0.141 | 0.225 | 99% | 18.9 / 19.0 | 52.9 |
| TensorRT fp32 | 1580 (engine) | 0.0002 | 0.141 | 0.225 | 99% | 22.2 / 22.3 | 45.0 |
| **TensorRT bf16** | 893 (engine) | 0.0017 | 0.141 | 0.225 | 99% | **11.9 / 12.0** | 84.0 |

Building the fp32 engine took 58 s. Its actions are the PyTorch fp32 actions to 0.0002. The bf16 + 3 steps rows here
(55.5 and 18.9 ms) agree with section 1 (57.7 and 21.1 ms) within run-to-run noise. All rows are from one run; an
earlier run without the bf16 engine gave the same numbers within 2 ms.

**The bf16 engine.** TensorRT 11 has no fp16/bf16 builder flag any more: the precision comes from the ONNX types. So
the graph is exported under bf16 autocast (`--bf16`), which keeps the fp32 weights and casts them inside the graph.
Built from that file, the engine was killed for memory four times at the notebook's 10 GB of RAM. Two changes made it fit:

1. `fold_weights` does the casts (and the transposes after them) once, before TensorRT sees the graph: 593 nodes
   removed, 689 MB of bf16 weights instead of 1.6 GB of fp32 ones, 5 s. Parsing then needs 0.9 GB.
2. The builder's optimization level. The default level 3 and level 2 still went past 10 GB while choosing kernels;
   level 1 built in 34 s with a peak of 4.6 GB (level 0: 29 s, 4.2 GB).

The bf16 engine runs a chunk in 11.9 ms: 8× faster than PyTorch fp32, 1.9× faster than the fp32 engine and 1.6× faster
than PyTorch bf16 + CUDA graphs, with the same actions as PyTorch bf16 (difference to fp32 0.0017) and the same accuracy.
The engine file is also half the size. Level 1 tries fewer kernels than the default, so a build with more RAM (or on
the Orin) may be a little faster still. What did not work before: converting the fp32 ONNX to fp16 with
onnxconverter-common (TensorRT rejected a Div with one fp32 and one fp16 input) and bf16 weights without autocast
(LeRobot makes some tensors in fp32).

### int8 engine (teacher)

Raw numbers: [`tensorrt_full_model_int8.json`](tensorrt_full_model_int8.json) (a full run; the other rows agree with the
table above within 2.5 ms). `export_trt.py quantize` adds int8 Q/DQ nodes with onnxruntime: per-channel int8
weights and int8 activations for every MatMul with a weight, symmetric as TensorRT needs, biases and all other layers in
fp32. Calibrated on 99 frames of training episodes 0, 5, 10, 15 (not the test episodes), 64 s, peak 5.7 GB. The engine
built at the default level in 35 s (peak 4.1 GB). First try: TensorRT rejected the int32 bias nodes onnxruntime makes
by default (`QuantizeBias: False` fixed it).

| Variant | Engine (MB) | Diff. to PyTorch fp32 | MAE vx (m/s) | MAE wz (rad/s) | Turn direction | Latency median / p90 (ms) |
|---|---|---|---|---|---|---|
| TensorRT bf16 | 893 | 0.0017 | 0.141 | 0.225 | 99% | **11.9 / 12.0** |
| TensorRT int8 | 554 | 0.1504 | 0.186 | 0.351 | 90% | 14.0 / 14.1 |

int8 is worse on both counts: slower than bf16, because everything except those MatMuls stays fp32, and less accurate
(wz error +56%, 8 points fewer turns in the right direction). The actions drift because the activations are rounded to
256 levels at every MatMul through 3 flow steps. Better int8 would need quantization-aware training or int8 weights
with bf16 activations, which is not done. On this GPU bf16 is the choice.

### Distilled students (section 3) as engines

Same frames, script and settings, raw numbers: [`tensorrt_small_model_2_layers.json`](tensorrt_small_model_2_layers.json),
[`tensorrt_small_model_4_layers.json`](tensorrt_small_model_4_layers.json). Export 12 s (2 layers) and 17 s (4 layers); the
bf16 engines built at level 1 inside the benchmark run, with the PyTorch model loaded, without running out of memory.

| Model | Variant | Engine (MB) | MAE wz (rad/s) | Turn direction | Latency median / p90 (ms) | Chunks/s |
|---|---|---|---|---|---|---|
| Teacher (16 layers) | TensorRT bf16 | 893 | 0.225 | 99% | 11.9 / 12.0 | 84.0 |
| 4 layers, distilled | PyTorch fp32 | - | 0.245 | 95% | 63.6 / 64.1 | 15.7 |
| 4 layers, distilled | PyTorch bf16 + CUDA graphs | - | 0.245 | 93% | 10.3 / 10.3 | 97.1 |
| 4 layers, distilled | TensorRT fp32 | 812 | 0.245 | 95% | 14.7 / 14.7 | 68.0 |
| 4 layers, distilled | **TensorRT bf16** | 507 | 0.245 | 95% | **6.7 / 6.8** | 149.3 |
| 2 layers, distilled | PyTorch fp32 | - | 0.245 | 95% | 59.5 / 60.6 | 16.8 |
| 2 layers, distilled | PyTorch bf16 + CUDA graphs | - | 0.246 | 95% | 8.9 / 9.0 | 112.4 |
| 2 layers, distilled | TensorRT fp32 | 683 | 0.245 | 95% | 13.5 / 13.5 | 74.1 |
| 2 layers, distilled | **TensorRT bf16** | 442 | 0.245 | 95% | **5.9 / 6.0** | 169.5 |

The engines give the same actions as the students' PyTorch fp32 (difference 0.0001 for fp32, 0.0014 for bf16). The
2-layer engine is 2× faster than the teacher's bf16 engine and 10× faster than the 2-layer student in PyTorch fp32. The
gain from 16 to 2 layers is smaller than the layer count suggests: the image encoder (not cut) is a fixed cost.

**Preprocessing** (normalize, tokenize the task, resize and pad the images, copy to the GPU; timed per frame in the
same runs): median 1.6 and 2.0 ms. The p90 was 3.3 ms in one run and 96 ms in the other; that run shared the 2.4 CPU
cores with other work for a while, so the tail depends on what else runs on the CPU. With the 2-layer bf16 engine the
whole policy step after the camera frame arrives is about 8 ms on this GPU (2 ms preprocessing + 6 ms model).

### Person detector (`best.pt`, the team's YOLO pose model)

24 Go2 frames from `go2_data/team/yolo_eval`, 640 px, confidence 0.25, Ultralytics' own export. Boxes are compared
with the PyTorch fp32 model on the same images.

| Variant | Inference median / p90 (ms) | With pre- and postprocessing (ms) | People found | Same count as fp32 | Mean best IoU vs fp32 | File (MB) | Export (s) |
|---|---|---|---|---|---|---|---|
| PyTorch fp32 | 3.46 / 3.94 | 4.43 | 9 | 100% | 1.000 | 6 | - |
| PyTorch fp16 | 3.66 / 3.71 | 4.40 | 9 | 100% | 0.997 | 6 | - |
| ONNX (onnxruntime-gpu 1.30) | 4.23 / 4.32 | 5.37 | 9 | 100% | 0.963 | 11.9 | 4.6 |
| TensorRT fp32 | 1.73 / 1.73 | 2.52 | 9 | 100% | 0.963 | 72.9 | 134 |
| TensorRT fp16 | 1.28 / 1.29 | 2.06 | 9 | 100% | 0.963 | 62.8 | 266 |

The exported models take a fixed 640 × 640 input; PyTorch pads the image only to a multiple of 32. That is the most
likely reason for the same 0.963 IoU in fp32 and fp16: the boxes move a little, no person is lost or added. Ultralytics
installed `onnxruntime-gpu` on its own, so the ONNX row ran on the GPU. A first run while a student was training on the
same GPU was about twice as slow (PyTorch fp32 7.4 ms, TensorRT fp16 3.6 ms) and took 27 minutes to build the fp32
engine; the table is the second run, with nothing else on the GPU.

## 5. Task-level check: the 2-layer student that explores from the map (10 December 2026)

The search mode on the dog (`scripts/explore_map.py --policy`) uses a 2-layer student distilled from
`smolvla_go2_scan_v1` (same recipe as section 3), retrained to drive from a top-down image of the LiDAR coverage map.
It is tested against the rule-based explorer in the simulator (`scripts/sim_explore.py --random 12 --time 600`):
12 random rooms, 600 s each, real turning model of the dog. Score = share of the free floor the dog walked near.

| Room | Rule-based explorer | `explore_student2` (2 layers) |
|---|---|---|
| random0 | 80% | 64% |
| random1 | 66% | 14% |
| random2 | 92% | 96% |
| random3 | 77% | 81% |
| random4 | 80% | 54% |
| random5 | 99% | 92% |
| random6 | 97% | 62% |
| random7 | 94% | 70% |
| random8 | 96% | 71% |
| random9 | 98% | 98% |
| random10 | 96% | 88% |
| random11 | 93% | 93% |
| **Mean (worst)** | **89% (66%)** | **74% (14%)** |
| Map of the lab room (real LiDAR map) | 86% | 92% |

`explore_student2` takes the previous command as an extra input and often repeated it (turning on the spot in
random1). `explore_student3` is the same 2-layer student trained without that input (`--zero-state`, 12 000 steps,
labels only, `--alpha 0`). Same test, same 12 rooms:

| Room | Rule-based explorer | `explore_student3` (2 layers, no previous command) |
|---|---|---|
| random0 | 81% | 75% |
| random1 | 67% | 65% |
| random2 | 96% | 95% |
| random3 | 81% | 81% |
| random4 | 96% | 77% |
| random5 | 99% | 94% |
| random6 | 97% | 75% |
| random7 | 95% | 68% |
| random8 | 96% | 63% |
| random9 | 99% | 97% |
| random10 | 98% | 96% |
| random11 | 93% | 91% |
| **Mean (worst)** | **92% (67%)** | **81% (63%)** |

- The mean is 11 points under the rule-based explorer (81% against 92%), the worst room is 63% (rule 67%).
- Still clearly behind the rule in random4, random6, random7 and random8 (63-77% against 95-97%).
- **This table cannot be compared with the `explore_student2` table above.** The explorer and simulator code changed
  between the two tests (search-mode commits of 10 December); that moved the rule column from 89% to 92%.
  `explore_student2` is being run again on the current version. Its first rooms: random0 62%, random1 65% (it was 14%
  on the old version), so the gain in random1 comes from the code change and not from the retraining. The comparison
  of the two students follows when that run ends.
- `explore_student3` has not been tested on the map of the lab room yet.

## 6. The same steps on the laptop that drives the dog: Apple M4 (10 December 2026)

The Go2 Air has no computer of its own for the model, so in the demo the policy runs on the laptop next to the dog:
MacBook, Apple M4, 24 GB, PyTorch 2.15 on the Apple GPU (`mps`). Same script with `--device mps --half fp16`
(the "bf16" steps use fp16 here), raw numbers: [`optimization_steps_mac_m4.json`](optimization_steps_mac_m4.json),
[`mac_m4_full_model_16_layers.json`](mac_m4_full_model_16_layers.json),
[`mac_m4_small_model_2_layers.json`](mac_m4_small_model_2_layers.json).
`smolvla_go2_scan_v1`, 60 synthetic frames (random images, zero state), so this section measures **speed and size
only**; the accuracy of every step is in sections 1 and 3 (it does not depend on the device). "Diff. to baseline" is
against the Mac's own fp32 output. The dashboard stack (person detector, controller and map in Docker, CPU only) was
running during the measurements, as it does in the demo.

| Step | Flow steps | Weights (MB) | Diff. to baseline | Latency median / p90 (ms) | Chunks/s | vs Mac baseline |
|---|---|---|---|---|---|---|
| fp32 baseline | 10 | 1800 | 0.000 | 271.9 / 308.6 | 3.7 | 1.0× |
| fp16 autocast | 10 | 1800 | 0.000 | 341.6 / 414.1 | 2.9 | 0.8× |
| fp16 weights | 10 | 900 | 0.000 | 254.0 / 268.4 | 3.9 | 1.1× |
| fp16 autocast + 5 flow steps | 5 | 1800 | 0.011 | 236.5 / 247.0 | 4.2 | 1.1× |
| fp16 autocast + 3 flow steps | 3 | 1800 | 0.026 | 194.2 / 202.9 | 5.1 | 1.4× |
| fp16 autocast + 1 flow step | 1 | 1800 | 0.080 | 158.7 / 171.1 | 6.3 | 1.7× |
| **fp32 + 3 flow steps** | 3 | 1800 | 0.026 | **162.6 / 163.7** | 6.2 | 1.7× |
| fp16 weights + 3 flow steps | 3 | 900 | 0.026 | 167.6 / 174.5 | 6.0 | 1.6× |
| fp16 autocast + 3 steps + `torch.compile` | 3 | 1800 | 0.066 | 158.0 / 160.0 | 6.3 | 1.7× |
| int8 weights (accuracy only, stored as floats) | 10 | 597 | 0.001 | 357.1 / 388.5 | 2.8 | 0.8× |
| int4 weights g128 (accuracy only) | 10 | 396 | 0.022 | 379.6 / 512.7 | 2.6 | 0.7× |
| prune 30% unstructured | 10 | 1800 | 0.071 | 350.7 / 413.4 | 2.9 | 0.8× |
| prune 50% unstructured | 10 | 1800 | 0.299 | 334.6 / 336.5 | 3.0 | 0.8× |
| prune 2:4 | 10 | 1800 | 0.261 | 336.1 / 339.1 | 3.0 | 0.8× |
| 2-layer student, fp32, 10 flow steps | 10 | 906 | - | 137.5 / 178.4 | 7.3 | 2.0× |
| 2-layer student, fp32 + 3 flow steps | 3 | 906 | - | 116.5 / 125.4 | 8.6 | 2.3× |
| **2-layer student, fp16 weights + 3 flow steps** | 3 | 453 | - | **100.6 / 109.6** | 9.9 | **2.7×** |
| 2-layer student, fp16 autocast + 3 steps + `torch.compile` | 3 | 906 | - | 99.6 / 103.5 | 10.0 | 2.7× |

The student rows are the fine-tuned model cut to 2 of 16 layers with `--layers 2` (the architecture of the distilled
student of section 3, whose trained weights are on the server): its speed and size, not its actions.
Not available on the Mac: torchao int8 kernels (not installed), CUDA graphs and TensorRT (NVIDIA only).
The int8, int4 and pruning rows ran under fp16 autocast like on the server, so compare them with the fp16 autocast
row (341.6 ms), not with fp32.

What is different from the server:

- **Half precision does not pay on the Apple GPU.** fp16 autocast is slower than fp32 (342 vs 272 ms): every layer
  casts its fp32 weights again. fp16 weights are as fast as fp32 (254 vs 272 ms, 168 vs 163 ms with 3 flow steps); their gain is
  the size (1800 → 900 MB).
- **Fewer flow steps help less** (10 → 3 steps: 1.7× here, 2.4× on the server). The image encoder and the VLM run
  once per chunk whatever the number of flow steps, and on the Mac they are most of the time: 1 flow step still
  takes 159 ms.
- **That is why cutting layers is the step that matters on this device:** 2 layers instead of 16 halves the time on
  its own (272 → 138 ms). Together with 3 flow steps and fp16 weights: **101 ms per chunk, 2.7× the Mac baseline, a
  quarter of the size (453 MB)**. On the server the same student was 2.1× faster than the teacher.
- **`torch.compile` gives almost nothing on `mps`** (158 vs 163 ms) and moves the actions more than the other
  steps (0.066 against 0.026 for the same 3 flow steps), so it is not used on the Mac.
- **Frequency:** the search loop (`explore_map.py`) runs at 10 Hz and asks the model for a new chunk every 10 steps,
  using the chunk's actions in between. While the model computes, the loop waits: 272 ms with the fp32 baseline is
  almost 3 loop steps without a new command, 163 ms with 3 flow steps is under 2, and 101 ms with the 2-layer
  student is 1.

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
- **Distillation (8 of 16 layers):** 1.4-1.5× faster than the teacher at every step (fp32 161 → 110 ms, fastest setting
  20.7 → 14.5 ms), 28% fewer parameters. Cutting the layers without training costs accuracy (MAE vx 0.150 → 0.218,
  wz 0.239 → 0.301); 3000 steps of retraining win it back to the teacher's level (vx 0.135, wz 0.229 with 3 flow
  steps). Training on the teacher's actions gave **no measurable gain over training on the labels alone** (vx 0.135 vs
  0.129, wz 0.229 vs 0.238, turn direction 95% vs 96%; one turning frame is 1.4%): the teacher was trained on the same
  labelled episodes, so its actions add little the labels do not already have. The teacher's actions would matter on
  recordings without labels (for example the 23 recordings of 4 December, which have no `cmd_vel`).
- **Smaller students (4 and 2 layers):** most of the accuracy stays. With 3 flow steps + CUDA graphs, MAE vx is
  0.139-0.144 (teacher 0.141) and MAE wz 0.245-0.246 (teacher 0.225, 8-layer 0.229); turn direction 93-96% (teacher
  99%). The 2-layer student runs in 9.9 ms, 2.1× faster than the teacher. Again, training on the teacher's actions and on
  the labels alone end equal (4 layers: wz 0.245 vs 0.246). On these 184 frames most of the depth is not needed; whether
  that holds in new rooms is not tested.
- **TensorRT (SmolVLA):** the bf16 engine is the fastest way to run the model: 11.9 ms per chunk, 8× faster than
  PyTorch fp32 (95.8 ms) and 1.6× faster than PyTorch bf16 + CUDA graphs (18.9 ms), with the same accuracy. It needs no
  C compiler or `torch.compile` at run time. The fp32 engine (22.2 ms) gives the same actions as PyTorch fp32 to
  0.0002, but cannot use the bf16 tensor cores.
- **TensorRT (students, int8):** the 2-layer student's bf16 engine runs a chunk in 5.9 ms, the 4-layer one in 6.7 ms,
  with the students' accuracy. With 2 ms of preprocessing the whole policy step is about 8 ms here. int8 (teacher)
  is slower than bf16 (14.0 vs 11.9 ms) and clearly less accurate (turn direction 90% vs 99%).
- **TensorRT (person detector):** fp16 is 2.7× faster than PyTorch fp32 for the network (3.46 → 1.28 ms) and 2.2× for
  the whole call with pre- and postprocessing (4.43 → 2.06 ms), with the same people found on all 24 frames.
- **Video decoding** competes for the 2.4 CPU cores: the same fp32 model took 300 ms per chunk in `eval_offline.py`
  (decoding frames in between) and 162 ms here (frames decoded beforehand).

## Not done

- Distillation on unlabelled recordings (teacher actions as the only labels).
- The bf16 engine at the default optimization level (needs more than 10 GB of RAM to build).
- Accuracy of the steps on v0_89 (needs its simulated test set).
- Time in the robot loop with the camera stream and ROS: sections 1-4 are server numbers and section 6 is the model on
  the laptop with synthetic frames. The TensorRT engines have to be built again on every NVIDIA device they run on
  (`export_trt.py smolvla ... --bf16`).
- The trained 2-layer student's own actions on the Mac (only its speed is measured there).
- int8 with less accuracy loss (quantization-aware training, or int8 weights only).
