#!/usr/bin/env python3
"""Export to ONNX and TensorRT and compare speed and outputs with PyTorch (step 6 of the evaluation framework).

    python scripts/export_trt.py smolvla <checkpoint>/pretrained_model <dataset_root> --work /tmp/trt \
        --out results/smolvla/tensorrt_full_model.json
    python scripts/export_trt.py yolo <detector.pt> <image_folder> --work /tmp/trt --out results/smolvla/tensorrt_person_detector.json

SmolVLA: the graph is `sample_actions` (image encoder, VLM prefix, expert, the flow-matching loop unrolled for
--flow-steps steps) at batch 1 with fixed shapes. Image resizing and tokenizing stay in PyTorch before it, as in
the policy. Every variant sees the same held-out frames and the same noise as scripts/optimize_bench.py.
Latency is the graph only, median and p90 after 3 warm-up runs; preprocessing (normalize, tokenize, resize the images,
copy to the GPU) is timed on its own per frame and written to meta.
--bf16 also exports the graph under bf16 autocast and builds a bf16 engine. Two things keep that build within the 10 GB
of RAM of our Kubeflow notebook: the weights are folded to bf16 first (fold_weights), and the builder runs at
optimization level 1 (peak 4.6 GB; level 2 and the default 3 went past 10 GB). It can also be built on its own:
    python scripts/export_trt.py build /tmp/trt/smolvla_chunk_bf16_folded.onnx /tmp/trt/smolvla_chunk_bf16.plan --opt-level 1
--int8: run `quantize` first (same arguments as smolvla). It calibrates int8 Q/DQ nodes on frames of training episodes
(--calib-episodes) with onnxruntime and writes smolvla_chunk_int8.onnx next to the fp32 ONNX in --work.
YOLO: Ultralytics' own ONNX and TensorRT export at 640 px; boxes are compared with the PyTorch fp32 model.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch


def _trt():
    import tensorrt as trt
    return trt, trt.Logger(trt.Logger.WARNING)


def build_engine(onnx_path, plan_path, opt_level=None):
    """Parse the ONNX file and build a TensorRT engine. TensorRT 11 has no FP16 builder flag any more: the
    network is strongly typed, so each layer runs in the precision of its ONNX tensors (see Bf16)."""
    trt, log = _trt()
    builder = trt.Builder(log)
    flag = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    net = builder.create_network(0 if flag is None else 1 << int(flag))
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))[:500])
    _mem("parsed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if opt_level is not None:                                # 0-5, default 3; lower tries fewer kernels, needs less RAM
        cfg.builder_optimization_level = opt_level
    t = time.time()
    if hasattr(builder, "build_serialized_network_to_stream"):   # writes the plan to disk instead of a copy in RAM
        class Writer(trt.IStreamWriter):
            def __init__(self, f):
                trt.IStreamWriter.__init__(self)
                self.f = f

            def write(self, data):
                self.f.write(data)
                return len(data)

        with open(plan_path, "wb") as f:
            ok = builder.build_serialized_network_to_stream(net, cfg, Writer(f))
    else:
        plan = builder.build_serialized_network(net, cfg)
        ok = plan is not None and open(plan_path, "wb").write(plan)
    if not ok:
        os.remove(plan_path) if os.path.exists(plan_path) else None
        raise RuntimeError("TensorRT build failed")
    _mem("built")
    return time.time() - t


def _mem(tag):
    """Log the notebook's memory use (cgroup) and this process' peak, to see where a build runs out of RAM."""
    import resource
    try:
        cg = f"{int(open('/sys/fs/cgroup/memory.current').read()) / 1e9:.1f}"
    except OSError:
        cg = "?"
    print(f"[mem] {tag}: notebook {cg} GB, process peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
          flush=True)


def fold_weights(src, dst):
    """Copy of the ONNX graph where Cast and Transpose nodes applied to weights are done once, here. The bf16
    autocast export keeps the fp32 weights and casts them in the graph; TensorRT then holds the fp32 weights and
    the folded bf16 copies at the same time, which did not fit in 10 GB. After folding only the bf16 weights are
    left. Works tensor by tensor from the external data files, so it needs little RAM."""
    import ml_dtypes
    import onnx
    from onnx import TensorProto, numpy_helper

    base = os.path.dirname(os.path.abspath(src))
    assert base == os.path.dirname(os.path.abspath(dst)), "dst must be next to src (shared external data)"
    m = onnx.load(src, load_external_data=False)
    g = m.graph
    np_type = {TensorProto.FLOAT: np.float32, TensorProto.FLOAT16: np.float16, TensorProto.BFLOAT16: ml_dtypes.bfloat16}
    inits = {t.name: t for t in g.initializer}
    users = {}
    for n in g.node:
        for i in n.input:
            users[i] = users.get(i, 0) + 1
    for o in g.output:
        users[o.name] = users.get(o.name, 0) + 1

    def load(t):
        info = {e.key: e.value for e in t.external_data}
        if t.data_location != TensorProto.EXTERNAL:
            return numpy_helper.to_array(t)
        count = int(np.prod(t.dims)) if len(t.dims) else 1
        return np.fromfile(os.path.join(base, info["location"]), np_type[t.data_type], count,
                           offset=int(info.get("offset", 0))).reshape(tuple(t.dims))

    done, keep_nodes = {}, []                                # done: folded tensors, kept in RAM until written
    for n in g.node:
        x = n.input[0] if n.input else None
        src_ok = x in done or (x in inits and inits[x].data_type in np_type)
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "Cast" and src_ok and attrs.get("to") in np_type:
            arr = done[x] if x in done else load(inits[x])
            done[n.output[0]] = arr.astype(np_type[attrs["to"]])
        elif n.op_type == "Transpose" and src_ok:
            arr = done[x] if x in done else load(inits[x])
            done[n.output[0]] = np.ascontiguousarray(np.transpose(arr, attrs.get("perm")))
        else:
            keep_nodes.append(n)
            continue
        users[x] -= 1
        if x in done and not users[x]:
            del done[x]                                      # only needed as the input of this node
    still_used = {i for n in keep_nodes for i in n.input} | {o.name for o in g.output}
    data_name = os.path.basename(dst) + ".data"
    new_inits, off = [], 0
    with open(os.path.join(os.path.dirname(os.path.abspath(dst)), data_name), "wb") as f:
        for name, arr in done.items():
            if name not in still_used:
                continue
            t = TensorProto(name=name, dims=arr.shape,
                            data_type={np.dtype(v): k for k, v in np_type.items()}[arr.dtype])
            b = arr.tobytes()
            f.write(b)
            t.data_location = TensorProto.EXTERNAL
            for k, v in (("location", data_name), ("offset", str(off)), ("length", str(len(b)))):
                t.external_data.add(key=k, value=v)
            new_inits.append(t)
            off += len(b)
    kept = [t for t in g.initializer if t.name in still_used]   # these still point to the source data file
    folded = len(g.node) - len(keep_nodes)
    del g.node[:]
    g.node.extend(keep_nodes)
    del g.initializer[:]
    g.initializer.extend(kept + new_inits)
    gone = set(inits) - still_used
    inputs = [i for i in g.input if i.name not in gone]      # old IR versions also list weights as graph inputs
    del g.input[:]
    g.input.extend(inputs)
    open(dst, "wb").write(m.SerializeToString())
    return {"folded_nodes": folded, "folded_weights_MB": round(off / 1e6, 1), "kept_weights": len(kept)}


def quantize(src, dst, inputs):
    """int8 Q/DQ graph for TensorRT: per-channel int8 weights and int8 activations for the MatMuls with a weight,
    symmetric (TensorRT has no zero points), everything else stays fp32. Calibrated with onnxruntime (min/max)."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    folded = src.replace(".onnx", "_folded.onnx")
    if not os.path.exists(folded):                           # weights straight into the MatMul, not behind a Transpose,
        fold_weights(src, folded)                            # so the quantizer treats them as weights

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(inputs)

        def get_next(self):
            return next(self.it, None)

    t = time.time()
    quantize_static(folded, dst, Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["MatMul", "Gemm"],
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, use_external_data_format=True,
                    calibration_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "MatMulConstBOnly": True,
                                   "QuantizeBias": False,   # TensorRT has no int32 dequantize
                                   "CalibMaxIntermediateOutputs": 2})
    _mem("quantized")
    return {"quantize_s": round(time.time() - t, 1), "calib_frames": len(inputs)}


class Engine:
    """Runs a TensorRT engine on torch CUDA tensors, keyed by input name."""

    def __init__(self, plan_path):
        trt, log = _trt()
        self.trt = trt
        self.e = trt.Runtime(log).deserialize_cuda_engine(open(plan_path, "rb").read())
        self.c = self.e.create_execution_context()
        self.names = [self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors)]
        self.dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16,
                   trt.int64: torch.int64, trt.int32: torch.int32, trt.bool: torch.bool}

    def __call__(self, inputs):
        keep, outs = [], {}
        for n in self.names:
            if self.e.get_tensor_mode(n) == self.trt.TensorIOMode.INPUT:
                x = inputs[n].contiguous()
                keep.append(x)
                self.c.set_tensor_address(n, x.data_ptr())
            else:
                outs[n] = torch.empty(tuple(self.c.get_tensor_shape(n)), dtype=self.dt[self.e.get_tensor_dtype(n)],
                                      device="cuda")
                self.c.set_tensor_address(n, outs[n].data_ptr())
        self.c.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return outs


def timed(fn, items):
    out, lat = [], []
    for x in items:
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = fn(x)
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t)
        out.append(y)
    lat = np.sort(lat[3:]) * 1000
    return out, round(float(np.median(lat)), 1), round(float(lat[int(len(lat) * 0.9)]), 1)


def smolvla(a):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    p = SmolVLAPolicy.from_pretrained(a.model).to("cuda").float()
    p.train(False)
    p.config.num_steps = p.model.config.num_steps = a.flow_steps
    pre, post = make_pre_post_processors(p.config, pretrained_path=a.model)
    adim = p.config.action_feature.shape[0]

    calib = a.what == "quantize"                            # int8 calibration: frames of training episodes, not the test ones
    eps = a.calib_episodes if calib else a.episodes
    ds = LeRobotDataset(a.repo_id, root=a.data, episodes=[int(x) for x in eps.split(",")], video_backend="pyav")
    keys = [k for k in p.config.input_features if k in ds.features]
    g = torch.Generator(device="cuda").manual_seed(0)
    frames, true, prep = [], [], []
    with torch.no_grad():
        for i in range(0, len(ds), a.stride * 4 if calib else a.stride):
            it = ds[i]                                      # video decoding: not timed, the robot gets raw frames
            torch.cuda.synchronize()
            t = time.perf_counter()                         # preprocessing as on the robot: normalize, tokenize,
            b = pre({**{k: it[k] for k in keys}, "task": it["task"]})   # resize and pad the images, to the GPU
            imgs, masks = p.prepare_images(b)
            state = p.prepare_state(b)
            torch.cuda.synchronize()
            prep.append(time.perf_counter() - t)
            x = {f"img{j}": t for j, t in enumerate(imgs)} | {f"mask{j}": m for j, m in enumerate(masks)}
            x |= {"tokens": b["observation.language.tokens"], "lang_mask": b["observation.language.attention_mask"],
                  "state": state,
                  "noise": torch.randn(1, p.config.chunk_size, p.config.max_action_dim, device="cuda", generator=g)}
            frames.append(x)
            true.append(it["action"].numpy()[:3])
    true = np.array(true)
    if calib:
        inputs = [{k: v.cpu().numpy() for k, v in x.items()} for x in frames]
        del p, frames
        torch.cuda.empty_cache()
        out = quantize(os.path.join(a.work, "smolvla_chunk.onnx"), os.path.join(a.work, "smolvla_chunk_int8.onnx"), inputs)
        print(json.dumps({**out, "calib_episodes": eps}), flush=True)
        return
    n_img = sum(k.startswith("img") for k in frames[0])
    names = list(frames[0])

    class Chunk(torch.nn.Module):
        """sample_actions with fixed shapes: what the ONNX graph and the TensorRT engine compute."""

        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, *x):
            imgs, masks = list(x[:n_img]), list(x[n_img:2 * n_img])
            tokens, lang_mask, state, noise = x[2 * n_img:]
            return self.m.sample_actions(imgs, masks, tokens, lang_mask, state, noise=noise)

    class Bf16(torch.nn.Module):
        """Chunk under bf16 autocast (the "PyTorch bf16 autocast" row), fp32 in and out. TensorRT 11 takes the precision
        from the ONNX types, so the casts have to be in the graph. What did not work: converting the fp32 ONNX to fp16
        with onnxconverter-common (TensorRT rejected a Div with one fp32 and one fp16 input) and bf16 weights without
        autocast (LeRobot makes some tensors in fp32: "mat1 and mat2 must have the same dtype")."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.inner(*x).float()

    chunk = Chunk(p.model).train(False)
    as_args = lambda x: tuple(x[n] for n in names)

    def export_bf16(path):
        bf = Bf16(chunk).train(False)
        with torch.no_grad():
            torch.onnx.export(bf, as_args(frames[0]), path, input_names=names, output_names=["actions"],
                              opset_version=18, dynamo=True, external_data=True)

    def first_action(y):
        return post(y[:, 0, :adim].float()).float().cpu().numpy().reshape(-1)

    rows, ref = [], None

    def add(name, fn, extra=None):
        nonlocal ref
        row = {"variant": name, "flow_steps": a.flow_steps, **(extra or {})}
        try:
            with torch.inference_mode():
                ys, med, p90 = timed(fn, frames)
            pred = np.array([first_action(y) for y in ys])
            ref = pred if ref is None else ref
            mae = np.abs(pred[:, :3] - true).mean(0)
            turning = np.abs(true[:, 2]) > 0.2
            row.update({"diff_to_torch_fp32": round(float(np.abs(pred - ref).mean()), 4),
                        "mae_vx": round(float(mae[0]), 3), "mae_vy": round(float(mae[1]), 3),
                        "mae_wz": round(float(mae[2]), 3),
                        "turn_dir": round(float(np.mean(np.sign(pred[turning, 2]) == np.sign(true[turning, 2]))), 3),
                        "latency_ms_median": med, "latency_ms_p90": p90, "chunks_per_s": round(1000 / med, 1)})
        except Exception as e:                              # report and go on with the next variant
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append(row)
        print(json.dumps(row), flush=True)

    add("PyTorch fp32", lambda x: chunk(*as_args(x)))

    def bf16(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return chunk(*as_args(x))
    add("PyTorch bf16 autocast", bf16)
    compiled = torch.compile(bf16, mode="reduce-overhead")
    add("PyTorch bf16 + CUDA graphs (torch.compile)", lambda x: compiled(x).clone())   # graph reuses its output buffer

    os.makedirs(a.work, exist_ok=True)
    onnx_path = os.path.join(a.work, "smolvla_chunk.onnx")
    export = {"exporter": "reused"} if os.path.exists(onnx_path) else {}   # delete --work to export again
    for dynamo in (True, False) if not export else ():      # new exporter first, TorchScript exporter as fallback
        try:
            t = time.time()
            with torch.no_grad():
                torch.onnx.export(chunk, as_args(frames[0]), onnx_path, input_names=names, output_names=["actions"],
                                  opset_version=18, dynamo=dynamo, external_data=True)
            export = {"exporter": "dynamo" if dynamo else "torchscript", "export_s": round(time.time() - t, 1)}
            break
        except Exception as e:
            export[f"error_{'dynamo' if dynamo else 'torchscript'}"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(export), flush=True)
    if "exporter" in export:
        export["onnx_MB"] = round(sum(os.path.getsize(os.path.join(a.work, f)) for f in os.listdir(a.work)
                                      if f.startswith("smolvla_chunk.onnx")) / 1e6, 1)
        for prec in ["fp32"] + ["bf16"] * a.bf16 + ["int8"] * a.int8:
            plan = os.path.join(a.work, f"smolvla_chunk_{prec}.plan")
            src = {"fp32": onnx_path, "bf16": os.path.join(a.work, "smolvla_chunk_bf16_folded.onnx"),
                   "int8": os.path.join(a.work, "smolvla_chunk_int8.onnx")}[prec]
            try:
                if prec == "int8" and not os.path.exists(src):
                    raise RuntimeError("no int8 ONNX: run the quantize command first")
                if not os.path.exists(src):
                    raw = os.path.join(a.work, "smolvla_chunk_bf16.onnx")
                    if not os.path.exists(raw):
                        export_bf16(raw)
                    export["bf16_fold"] = fold_weights(raw, src)
                level = 1 if prec == "bf16" else None        # bf16 at the default level 3 needed more than 10 GB
                build_s = None if os.path.exists(plan) else round(build_engine(src, plan, level), 1)
                eng = Engine(plan)
                add(f"TensorRT {prec}", lambda x: eng(x)["actions"],
                    {"build_s": build_s, "engine_MB": round(os.path.getsize(plan) / 1e6, 1)})
            except Exception as e:
                rows.append({"variant": f"TensorRT {prec}", "error": f"{type(e).__name__}: {str(e)[:300]}"})
                print(json.dumps(rows[-1]), flush=True)

    prep = np.sort(prep[3:]) * 1000
    meta = {"checkpoint": a.model, "frames": len(frames), "turning_frames": int((np.abs(true[:, 2]) > 0.2).sum()),
            "preprocess_ms_median": round(float(np.median(prep)), 1), "preprocess_ms_p90": round(float(prep[int(len(prep) * 0.9)]), 1),
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, **export}
    try:
        meta["tensorrt"] = _trt()[0].__version__
    except Exception:
        pass
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w"), indent=1)


def yolo(a):
    from ultralytics import YOLO

    os.makedirs(a.work, exist_ok=True)
    pt = os.path.join(a.work, os.path.basename(a.model))
    shutil.copy(a.model, pt)                                # Ultralytics writes the exports next to the .pt
    imgs = sorted(os.path.join(a.data, f) for f in os.listdir(a.data) if f.lower().endswith((".jpg", ".png")))
    rows, ref = [], None

    def run(name, model, **kw):
        nonlocal ref
        row = {"variant": name}
        try:
            res = [model.predict(i, imgsz=640, conf=0.25, verbose=False, **kw)[0] for i in imgs]
            inf = np.sort([r.speed["inference"] for r in res][3:])
            tot = np.sort([sum(r.speed.values()) for r in res][3:])
            boxes = [r.boxes.xyxy.cpu().numpy() for r in res]
            ref = boxes if ref is None else ref
            row.update({"inference_ms_median": round(float(np.median(inf)), 2),
                        "inference_ms_p90": round(float(inf[int(len(inf) * 0.9)]), 2),
                        "with_pre_post_ms_median": round(float(np.median(tot)), 2),
                        "people": int(sum(len(b) for b in boxes)),
                        "same_count_as_fp32": round(float(np.mean([len(b) == len(r) for b, r in zip(boxes, ref)])), 3),
                        "mean_best_iou_vs_fp32": round(float(np.mean([box_iou(r, b) for b, r in zip(boxes, ref)
                                                                      if len(r)] or [1.0])), 3)})
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append(row)
        print(json.dumps(row), flush=True)

    run("PyTorch fp32", YOLO(pt), half=False)
    run("PyTorch fp16", YOLO(pt), half=True)
    for fmt, kw in (("onnx", {}), ("engine", {"half": False}), ("engine", {"half": True})):
        name = {"onnx": "ONNX (onnxruntime)", "engine": f"TensorRT {'fp16' if kw.get('half') else 'fp32'}"}[fmt]
        try:
            t = time.time()
            path = YOLO(pt).export(format=fmt, imgsz=640, **kw)
            build = round(time.time() - t, 1)
            run(name, YOLO(path, task="pose"))
            rows[-1].update({"export_s": build, "file_MB": round(os.path.getsize(path) / 1e6, 1)})
        except Exception as e:
            rows.append({"variant": name, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(json.dumps(rows[-1]), flush=True)
    import onnxruntime                                       # Ultralytics runs ONNX on CUDA when onnxruntime-gpu is installed
    json.dump({"meta": {"model": a.model, "images": len(imgs), "gpu": torch.cuda.get_device_name(),
                        "onnxruntime": onnxruntime.__version__, "ort_providers": onnxruntime.get_available_providers()},
               "rows": rows},
              open(a.out, "w"), indent=1)


def box_iou(ref, boxes):
    """Mean over the reference boxes of the best IoU with any box of the other model (0 if it has none)."""
    if not len(boxes):
        return 0.0
    r, b = ref[:, None], boxes[None]
    inter = (np.minimum(r[..., 2:], b[..., 2:]) - np.maximum(r[..., :2], b[..., :2])).clip(0).prod(-1)
    area = lambda x: (x[..., 2:] - x[..., :2]).prod(-1)
    return float((inter / (area(r) + area(b) - inter)).max(1).mean())


def _self_check():
    a = np.array([[0, 0, 10, 10]], float)
    assert box_iou(a, a) == 1.0 and box_iou(a, np.zeros((0, 4))) == 0.0
    assert abs(box_iou(a, np.array([[5, 0, 15, 10]], float)) - 1 / 3) < 1e-9


if __name__ == "__main__":
    _self_check()
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["smolvla", "yolo", "fold", "build", "quantize"])
    ap.add_argument("model", help="fold/build: the source ONNX file")
    ap.add_argument("data", help="fold: the output ONNX file, build: the output .plan")
    ap.add_argument("--work", default="/tmp/trt")
    ap.add_argument("--out")
    ap.add_argument("--repo-id", default="go2/scan_v1")
    ap.add_argument("--episodes", default="20,21,22")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--flow-steps", type=int, default=3)
    ap.add_argument("--bf16", action="store_true", help="SmolVLA: also a bf16 engine")
    ap.add_argument("--opt-level", type=int, help="build: TensorRT builder optimization level (default 3)")
    ap.add_argument("--int8", action="store_true", help="SmolVLA: also the int8 engine (run quantize first)")
    ap.add_argument("--calib-episodes", default="0,5,10,15", help="quantize: training episodes for calibration")
    args = ap.parse_args()
    if args.what == "fold":
        print(json.dumps(fold_weights(args.model, args.data)))
    elif args.what == "build":
        _mem("start")
        print(json.dumps({"build_s": round(build_engine(args.model, args.data, args.opt_level), 1),
                          "engine_MB": round(os.path.getsize(args.data) / 1e6, 1)}))
    elif args.what == "quantize":                             # same arguments as smolvla; needs its fp32 ONNX in --work
        smolvla(args)
    elif not args.out:
        ap.error("--out is required for smolvla and yolo")
    else:
        (smolvla if args.what == "smolvla" else yolo)(args)
