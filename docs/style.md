# Kevin's code and writing style

Distilled from HW1–HW4 (`homework/`). HW3/HW4 are the current form: when the homeworks disagree, follow HW4.
Read this before writing code or prose that will carry Kevin's name.

**Scope rule.** Apply the code conventions below in **code Kevin writes himself** (notebooks, scripts, the
project's own experiment code). When editing a **third-party codebase** (e.g. an official BEVFusion/TransFusion repo
or mmdetection3d), follow *that* codebase's style and config system instead, and keep Kevin's style to the glue
scripts around it.

## Code

### Shape of a notebook or experiment script
1. **Title cell** (H1): task, data, metric, and how to run (`Run top to bottom. test_model(...) at the end ...`).
2. **`## Importing Libraries and Configuration`**: imports, then UPPERCASE config constants with aligned trailing
   comments, device, seeds, output folders.
3. **`## Loading the Dataset`**: `find_data_dir()`.
4. **`## Data Analysis`**: one `print(f"...")` per fact the report needs (counts, shapes, min/max, missing values).
5. **`## Splitting the Data into Training, Validation and Test Sets`**, **`## Pre-processing: ...`**.
6. **`## Model Definitions (...)`**: `nn.Module` classes + `MODEL_BUILDERS`, printing parameter counts.
7. **`## Loss, Metrics and Training Function (...)`**: `criterion`, `predict`, `scores`, `train_model`, `save_screenshot`.
8. **`## Training All Models Across Learning Rates`**: the sweep into `results[(model_name, lr)]`.
9. Extra comparisons (baseline, ensemble, ablation) each under their own `##`.
10. **`## Model Selection ...`** tables, **`## Model Performance: Training and Validation Curves`**, ROC/other plots.
11. **`## Submission and Saving the Best Weights`**, then **`## test_model: Load the Trained Weights and Predict ...`**.

Markdown cells under headings explain *why* in 2–5 plain sentences, with **bold** key terms and `code` names.

### Conventions
- **Imports** packed by family on shared lines, then `warnings.filterwarnings("ignore")`:
  ```python
  import os, glob, json, time, copy, warnings
  import numpy as np, pandas as pd
  import torch, torch.nn as nn, torch.nn.functional as F
  ```
- **Config**: UPPERCASE constants, aligned `#` comments; `SEED = 67` everywhere (seeds 67–71 for repeats).
  ```python
  SEED = 67
  NUM_EPOCHS = 200                          # epochs per run
  LEARNING_RATES = [0.01, 0.003, 0.001]     # compared for every model (AdamW + OneCycle peak LR)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(SEED); np.random.seed(SEED)
  ```
- **Data paths**: `find_data_dir()` checks an env var (`HW4_DATA_DIR`), then `/kaggle/input/**`, then a local
  folder. Never hardcode an absolute path.
- **Models**: `nn.Module` classes configured by constructor args; variants registered by name:
  `MODEL_BUILDERS = {"GCN-3 layer": lambda: GraphNet("gcn", 3), ...}`. Names are human-readable and reused
  verbatim in logs, tables, plot titles and file names (`name.replace(' ', '_')`).
- **Training**: `train_model(model_name, lr, num_epochs=..., seed=SEED, ...)` reseeds, builds from
  `MODEL_BUILDERS`, runs a plain epoch/batch loop, records
  `history = {"train_loss": [], "train_f1": [], "val_loss": [], "val_f1": []}`, keeps the best-**validation**
  weights via `copy.deepcopy(model.state_dict())`, reloads them, and returns a dict
  (`name, lr, seed, model, history, weights, best_epoch, best_val_*, log, time, params`).
- **Sweeps**: double loop over `MODEL_BUILDERS` × `LEARNING_RATES` into `results[(model_name, lr)]`; selection is
  always `max(results, key=lambda k: results[k]["best_val_..."])`, never by test score.
- **Log lines**: f-strings with ` | ` separators, 4 decimals, fixed-width epoch:
  `[GCN-3 layer | lr 0.003 | seed 67] epoch  10/200 | train loss 0.9123 F1 0.6512 | val loss 1.1034 F1 0.6011`.
  A final `TEST [...]` line adds test scores and time (`{t:.0f}s`).
- **Screenshots**: `save_screenshot(lines, path)` renders the log as a monospace matplotlib PNG into
  `screenshots/{model}_lr{lr}.png` (the instructor asked for training logs as evidence).
- **Tables**: `pd.set_option("display.float_format", "{:.4f}".format)`; `print("Title")` then `display(df)`;
  learning-rate columns labeled `"LR: 0.01"`.
- **Plots**: `fig, axes = plt.subplots(2, N, sharex=True)`, train vs val lines, titles like `f"{m} | LR {lr}"`,
  lowercase axis labels, `plt.tight_layout(); plt.savefig("figs/name.png", dpi=150); plt.show()`.
- **Saving**: `best_model_weights.pt` is a checkpoint **dict** (model name(s), `state_dict`, normalization stats,
  anything `test_model` needs), plus `best_model_weights.txt`, a text dump: a summary header, then
  `f"{name} {tuple(t.shape)}\n{t.float().cpu().numpy().round(5)}"` per tensor (`.float()` matters for fp16).
- **`test_model(weights_path="best_model_weights.pt", data_dir=None, out_path=...)`**: loads with
  `weights_only=False`, rebuilds from `MODEL_BUILDERS`, predicts, `assert`s the output shape/columns/range, writes,
  prints a one-line summary, and is called in the same cell.
- **Density**: no type hints; docstrings rare (one-line `#` comment at the top of a helper instead); short trailing
  comments (`# residual`, `# classes 1-6 -> 0-5`); short related statements joined with `;`
  (`loss.backward(); optimizer.step(); scheduler.step()`); lines up to ~130 characters; comprehensions welcome.
- **Habits worth keeping**: fit scalers/imputers on the training split only; stratified splits; repeat seeds when
  data is small; report parameter count and wall time per model; a non-deep baseline to show what the network adds.

## Writing

### Voice
- Plain, direct, first person ("I used ...") for individual work, **"we"** for Group work (the Final Report).
- **Register**: the plain HW2/HW3 voice: simple declarative sentences, one idea each, no flourish. Do not polish
  toward an "AI" register (no "delve", "crucial", "leverage", "robust" as filler, no em-dash chains).
- **American spelling** (labeled, neighbors, normalize), even though HW4 drifted British.
- Restate the question in the first sentence of the answer ("There are 600 data samples (graphs) included in ...").
- Justify every choice with *because/since*, and say what was deliberately **not** done and why.
- Kevin's recurring phrases (use sparingly, naturally): "It is worth mentioning ...", "In the end, I chose ...",
  "So in total ...", "well within the margin of noise", "take it with a grain of salt", "could be worth trying".

### Numbers and evidence
- Metrics to **4 decimals** (0.8039), parameter counts with commas (1,942,577), learning rates written out
  (0.001, not 1e-3), "about"/"~" for approximations, image sizes as "512 x 512".
- Pick by validation, report on test, and say so ("to keep the test set unbiased").
- Call out noise: how much one sample is worth, when a gap is within noise, cross validation or seeds when possible.
- Every figure gets one lead-in sentence and one or two sentences of interpretation after it.
- Answers are prose paragraphs; tables for results; no bullet lists inside answers.

### Homework report format (for reference)
Cover page (HWN Report / topic / CS 5173 / Kevin Chu), then `# Step N: <Name>` sections mirroring the prompt
(Data, Model, Objective, Optimization, Model Selection, Model Performance or Demo, AI Usage and Reflection), each
prompt question in bold, answered in prose. Built from Markdown with `homework/templates/build_report.py`.

### AI Usage and Reflection
Share link first, then two or three honest paragraphs: what was asked, the concrete example that made it click,
how it was checked against Kevin's own numbers, and at least one answer that was wrong or did not apply to his code.
Ends with a line like "I still had to check each answer against my own code."

## Commits
`<area>: <what>` in the imperative, lowercase after the colon is fine (`HW4: fix NaNs in ...`,
`project: add degradation module`); a wrapped body explains *why* when it isn't obvious.
