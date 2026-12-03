# Results tables and charts from results/results.log (one line per model x condition, written by run_eval.sh).
# Run: python make_results.py [split]    split = val (default) or mini_val. Writes results/<split>_table.csv/.md
# results/<split>_table_{map,nds}.tex and results/figs/<split>_{map,nds}[_poster].png (one panel per Degradation).
import os, re, sys
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
HERE = os.path.dirname(os.path.abspath(__file__))
LOG, OUT = os.path.join(HERE, "results", "results.log"), os.path.join(HERE, "results")
# Model -> (colour, marker, line style), in table order; None = table only (not charted).
# The three BEVFusion variants share every panel: three colours that pass the dataviz palette validator on all pairs
# (below 3:1 contrast on white, so each line also has its own marker, a legend and the tables). The single-sensor
# references never share a panel (LiDAR-only: LiDAR panels; PETR: camera panels), so both are dark gray dashed,
# told apart by marker and legend. CenterPoint, a second LiDAR-only reference, is in the tables only.
REF = "#4d4d4d"
MODELS = {"BEVFusion": ("#257de0", "o", "-"), "BEVFusion fine-tuned (no dropout)": ("#00b894", "D", "-"),
          "BEVFusion + Modality Dropout": ("#f47230", "s", "-"), "BEVFusion LiDAR-only": (REF, "^", "--"),
          "CenterPoint": None, "PETR": (REF, "v", "--")}
LEGEND = {"BEVFusion LiDAR-only": "LiDAR-only BEVFusion (reference)", "PETR": "PETR, cameras only (reference)"}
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

# LaTeX rows for the Final Report: mAP and NDS per model, "--" where a condition does not touch the model's sensor
LABELS = {"clean": "Clean", "points_drop_70": "Points dropped 70\\%", "points_drop_80": "Points dropped 80\\%",
          "points_drop_90": "Points dropped 90\\%", "no_lidar": "No LiDAR", "depth_0.1": "Depth error 0.1 m",
          "depth_0.3": "Depth error 0.3 m", "depth_0.5": "Depth error 0.5 m", "calib_1deg": "Calib. offset 1$^\\circ$",
          "calib_3deg": "Calib. offset 3$^\\circ$", "blur_6px": "Motion blur 6 px", "blur_13px": "Motion blur 13 px",
          "no_camera": "No camera"}
SHORT = {"BEVFusion": "BEVFusion", "BEVFusion fine-tuned (no dropout)": "+ FT", "BEVFusion + Modality Dropout": "+ MD",
         "BEVFusion LiDAR-only": "LiDAR-only", "CenterPoint": "CenterPoint", "PETR": "PETR"}
cell = lambda v: "--" if pd.isna(v) else f"{v:.4f}"
for metric in ["mAP", "NDS"]:                             # one table per metric: six models fit the page width
    tex = ["\\begin{tabular}{@{}l" + "c" * len(models) + "@{}}", "\\toprule",
           "Condition & " + " & ".join(SHORT[m] for m in models) + " \\\\", "\\midrule"]
    for c in order:
        tex.append(LABELS[c] + " & " + " & ".join(cell(table.loc[c, (metric, m)]) for m in models) + " \\\\"
                   + ("\n\\midrule" if c == "clean" else ""))
    tex += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(OUT, f"{SPLIT}_table_{metric.lower()}.tex"), "w").write("\n".join(tex) + "\n")

# Resistance Ability (MultiCorrupt): RA = NDS under the Degradation / clean NDS, averaged over its severities
GROUPS = {"Dropped points": ["points_drop_70", "points_drop_80", "points_drop_90"], "No LiDAR": ["no_lidar"],
          "Depth error": ["depth_0.1", "depth_0.3", "depth_0.5"], "Calib. offset": ["calib_1deg", "calib_3deg"],
          "Motion blur": ["blur_6px", "blur_13px"], "No camera": ["no_camera"]}
ra = pd.DataFrame({m: {g: table.loc[cs, ("NDS", m)].mean() / table.loc["clean", ("NDS", m)] for g, cs in GROUPS.items()}
                   for m in models})
print("\nResistance Ability (NDS)"); print(ra)
ra.to_csv(os.path.join(OUT, f"{SPLIT}_ra.csv"), float_format="%.4f")
tex = ["\\begin{tabular}{@{}l" + "c" * len(models) + "@{}}", "\\toprule",
       "Degradation & " + " & ".join(SHORT[m] for m in models) + " \\\\", "\\midrule"]
tex += [g + " & " + " & ".join("--" if pd.isna(v) else f"{v:.3f}" for v in ra.loc[g]) + " \\\\" for g in GROUPS]
tex += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, f"{SPLIT}_ra.tex"), "w").write("\n".join(tex) + "\n")
table.columns = [f"{a} | {b}" for a, b in table.columns]
open(os.path.join(OUT, f"{SPLIT}_table.md"), "w").write(table.to_markdown(floatfmt=".4f", missingval="not run"))


def plot(metric, poster=False):
    # One panel per Degradation; x = severity, one line per model, clean at x = 0.
    # Report: one row of 5 panels, legend on top. Poster: 2 x 3 grid with large type, legend in the sixth cell.
    k = 1.7 if poster else 1.0                            # type scale
    if poster:
        fig, grid = plt.subplots(2, 3, figsize=(15, 9.5), sharey=True); axes = grid.ravel()[:5]
    else:
        fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.6), sharey=True)
    for ax, (name, (xlabel, conds)) in zip(axes, PANELS.items()):
        ends = []                                         # (x, y) of each line's last point, for the value labels
        for model, style in MODELS.items():
            if style is None: continue                    # table only
            color, marker, ls = style
            sub = df[df.model == model].set_index("condition")
            pts = [(x, sub.loc[c, metric]) for c, x in conds if c in sub.index]
            if len(pts) < 2: continue                     # condition not run: it does not touch this model's sensor
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, ls=ls, lw=2 * (1.3 if poster else 1), marker=marker, ms=8 * (1.4 if poster else 1),
                    mec="white", mew=1.5, label=LEGEND.get(model, model))
            ends.append((xs[-1], ys[-1]))
        if not poster:                                    # value at each line's end, spread 0.04 apart so none overlap
            ends.sort(key=lambda e: e[1]); placed = []
            shifted = offset_copy(ax.transData, fig=fig, x=6, y=0, units="points")
            for x, y in ends:
                ty = max(y, placed[-1] + 0.04) if placed else y; placed.append(ty)
                ax.text(x, ty, f"{y:.3f}", transform=shifted, va="center", fontsize=9, color=TEXT)
        ax.set_title(name, fontsize=11 * k, color=TEXT); ax.set_xlabel(xlabel, color=TEXT, fontsize=10 * k)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(labelsize=9 * k)
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
        ticks = [x for _, x in conds]
        if poster and 80 in ticks: ticks = [t for t in ticks if t not in (80, 90)]   # collide at poster type size
        ax.set_xticks(ticks); ax.set_xticklabels([f"{x:g}" for x in ticks]); ax.margins(x=0.15)
        ax.yaxis.set_tick_params(labelleft=True)
    for ax in (axes[[0, 3]] if poster else axes[:1]):
        ax.set_ylabel(f"{metric} (higher is better)", color=TEXT, fontsize=10 * k)
    axes[0].set_ylim(0, None)
    seen = {}                                             # legend: every model in any panel, in MODELS order
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()): seen.setdefault(l, h)
    labels = [LEGEND.get(m, m) for m in MODELS if LEGEND.get(m, m) in seen]; handles = [seen[l] for l in labels]
    if poster:
        grid[1, 2].axis("off")
        grid[1, 2].legend(handles, labels, loc="center", frameon=False, fontsize=10 * k, handlelength=2.5)
        plt.tight_layout()
    else:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.02))
        plt.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
    path = os.path.join(OUT, "figs", f"{SPLIT}_{metric.lower()}{'_poster' if poster else ''}.png")
    plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); print("saved", path)


for metric in ["mAP", "NDS"]: plot(metric); plot(metric, poster=True)
