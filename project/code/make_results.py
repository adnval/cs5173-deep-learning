# Results tables and charts from results/results.log (one line per model x condition, written by run_eval.sh).
# Run: python make_results.py [split]    split = val (default) or mini_val. Writes results/<split>_table.csv/.md
# and results/figs/<split>_{map,nds}.png (one panel per Degradation, original vs fine-tuned BEVFusion).
import os, re, sys
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG, OUT = os.path.join(HERE, "results", "results.log"), os.path.join(HERE, "results")
# Model -> (colour, marker). Colours in fixed categorical order, checked with the dataviz palette validator (light);
# below 3:1 contrast on white, so each model also has its own marker, a legend and the table.
MODELS = {"BEVFusion": ("#257de0", "o"), "BEVFusion + Modality Dropout": ("#f47230", "s"),
          "BEVFusion LiDAR-only": ("#00b894", "^"), "CenterPoint": ("#f2a600", "D"), "DETR3D": ("#ee7fac", "v")}
TEXT, GRID = "#1f1f1f", "#d9d9d9"

# Degradation -> (axis label, [(condition, severity value)]); severity 0 is the clean run
PANELS = {
    "Dropped LiDAR points": ("points dropped (%)", [("clean", 0), ("points_drop_70", 70), ("points_drop_80", 80),
                                                    ("points_drop_90", 90), ("no_lidar", 100)]),
    "Depth error":          ("range noise σ (m)", [("clean", 0), ("depth_0.1", 0.1), ("depth_0.3", 0.3), ("depth_0.5", 0.5)]),
    "Calibration offset":   ("rotation (°)", [("clean", 0), ("calib_1deg", 1), ("calib_3deg", 3)]),
    "Motion blur":          ("blur σ (px)", [("clean", 0), ("blur_6px", 6), ("blur_13px", 13)]),
    "Camera loss":          ("cameras lost", [("clean", 0), ("no_camera", 6)]),
}

# Parse "[model | cond | seed 67] split (N samples) | mAP x | NDS y | time Ts"; the last line per key wins (re-runs)
pat = re.compile(r"\[(.+?) \| (.+?) \| seed (\d+)\] (\S+) \((\d+) samples\) \| mAP ([\d.]+) \| NDS ([\d.]+) \| time (\d+)s")
rows = [m.groups() for m in map(pat.match, open(LOG).read().splitlines()) if m]
df = pd.DataFrame(rows, columns=["model", "condition", "seed", "split", "samples", "mAP", "NDS", "time_s"])
df = df[df.split == SPLIT].astype({"mAP": float, "NDS": float, "samples": int, "time_s": int})
df = df.drop_duplicates(["model", "condition"], keep="last")
print(f"{len(df)} runs on {SPLIT} ({df.samples.max() if len(df) else 0} samples)")

# Table: condition rows, (metric, model) columns, plus the drop from clean
order = list(dict.fromkeys(c for _, (_, conds) in PANELS.items() for c, _ in conds))
models = [m for m in MODELS if m in set(df.model)]          # fixed model order; empty cells = condition not run
table = df.pivot(index="condition", columns="model", values=["mAP", "NDS"]).reindex(order)
table = table.reindex(columns=pd.MultiIndex.from_product([["mAP", "NDS"], models]))
for m in models:
    table[("mAP drop", m)] = table[("mAP", m)] - table.loc["clean", ("mAP", m)]
pd.set_option("display.float_format", "{:.4f}".format); pd.set_option("display.width", 160)
print(table)
table.to_csv(os.path.join(OUT, f"{SPLIT}_table.csv"), float_format="%.4f")
table.columns = [f"{a} | {b}" for a, b in table.columns]
open(os.path.join(OUT, f"{SPLIT}_table.md"), "w").write(table.to_markdown(floatfmt=".4f", missingval="not run"))


def plot(metric):
    # One panel per Degradation; x = severity, one line per model, clean at x = 0
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.6), sharey=True)
    for ax, (name, (xlabel, conds)) in zip(axes, PANELS.items()):
        for model, (color, marker) in MODELS.items():
            sub = df[df.model == model].set_index("condition")
            pts = [(x, sub.loc[c, metric]) for c, x in conds if c in sub.index]
            if len(pts) < 2: continue                     # condition not run: it does not touch this model's sensor
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=model)
            ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=TEXT)
        ax.set_title(name, fontsize=11, color=TEXT); ax.set_xlabel(xlabel, color=TEXT)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
        ax.set_xticks([x for _, x in conds]); ax.set_xticklabels([f"{x:g}" for _, x in conds]); ax.margins(x=0.15)
    axes[0].set_ylabel(f"{metric} (higher is better)", color=TEXT); axes[0].set_ylim(0, None)
    seen = {}                                             # legend: every model in any panel, in MODELS order
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()): seen.setdefault(l, h)
    labels = [m for m in MODELS if m in seen]; handles = [seen[m] for m in labels]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    path = os.path.join(OUT, "figs", f"{SPLIT}_{metric.lower()}.png")
    plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); print("saved", path)


for metric in ["mAP", "NDS"]: plot(metric)
