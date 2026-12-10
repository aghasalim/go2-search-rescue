#!/usr/bin/env python3
"""Chart for the README: latency of one SmolVLA action chunk after each optimization step, against the fp32 baseline.
Numbers are the summary rows of results/smolvla/optimization_report.md (server GPU: summary table, MacBook: section 6).

    python scripts/plot_optimization_steps.py        # writes results/smolvla/optimization_steps.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERVER = [("fp32 baseline (PyTorch, 10 flow steps)", 161.9), ("+ bf16 weights", 126.2), ("+ 3 flow steps instead of 10", 57.7),
          ("+ CUDA graphs", 21.1), ("+ TensorRT bf16 engine", 11.9), ("+ distilled to 2 of 16 layers", 5.9)]
MAC = [("fp32 baseline (PyTorch, 10 flow steps)", 271.9), ("fp16 weights", 254.0), ("3 flow steps instead of 10", 162.6),
       ("2 of 16 layers + fp16 weights + 3 flow steps", 100.6)]
INK, MUTED, BLUE, GREY = "#191919", "#666666", "#257de0", "#9c9c9c"

fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), gridspec_kw={"height_ratios": [len(SERVER), len(MAC)], "hspace": 0.55})
for ax, rows, title in ((axes[0], SERVER, "Server GPU (NVIDIA H200 slice): each step added to the ones above"),
                        (axes[1], MAC, "MacBook M4, the laptop that drives the dog")):
    names, ms = [r[0] for r in rows], [r[1] for r in rows]
    y = range(len(rows))
    ax.barh(y, ms, height=0.5, color=[GREY] + [BLUE] * (len(rows) - 1))      # baseline in grey, steps in one hue
    for i, v in zip(y, ms):
        ms_txt = f"{v:.0f} ms" if v >= 20 else f"{v:.1f} ms"
        ax.text(v + max(ms) * 0.012, i, f"{ms_txt}  ·  {ms[0] / v:.1f}× faster" if i else f"{ms_txt}  ·  baseline", va="center", ha="left", color=INK, fontsize=10)
    ax.set_yticks(list(y), names, fontsize=10, color=INK); ax.invert_yaxis()
    ax.set_xlim(0, max(ms) * 1.3); ax.set_xlabel("time for one action chunk (ms), lower is faster", fontsize=9, color=MUTED)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=8)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
out = os.path.join(os.path.dirname(__file__), "..", "results", "smolvla", "optimization_steps.png")
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white"); print("wrote", os.path.normpath(out))
