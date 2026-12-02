# HW4: ENZYMES Graph Classification with Graph Neural Networks (Kevin Chu)

All code is in `ChuKevin_HW4Notebook.ipynb` (PyTorch + PyTorch Geometric). Each graph is one protein. Its nodes are
secondary structure elements with 18 attributes, and the task is to predict its enzyme class (EC 1–6), scored by
Macro-F1. The notebook compares GCN with 1, 2 and 3 layers, GAT, GraphSAGE and GraphConv at 3 learning rates. It
adds a non-graph Extra Trees baseline and an ensemble. The final Kaggle model is the ensemble retrained on all 480
labelled graphs.

## Contents
| File | What it is |
|---|---|
| `ChuKevin_HW4Notebook.ipynb` | All code, run top to bottom with saved outputs: data analysis, graph building, models, training, tables, plots, `test_model`, submission |
| `ChuKevin_HW4Report.pdf` | Report: Steps 1–6 and the AI reflection |
| `report.md` | Markdown copy of the report text, for reading and search |
| `best_model_weights.pt` | Final ensemble: 4 architectures × 5 seeds of graph-model weights (fp16), the Extra Trees model and the feature scaler |
| `best_model_weights.txt` | Text dump of the same graph-model weights |
| `submission.csv` | Kaggle predictions for the 120 test graphs |
| `screenshots/` | Training and testing log of every run (train/val loss and Macro-F1 every 10 epochs, then held-out test scores), the final models' logs, and `test_model.png` |
| `figs/` | Report figures: graph sizes, training curves, validation F1 by learning rate, ROC curves |

## How to run
1. Install the packages: `pip install torch torch_geometric pandas scikit-learn matplotlib jupyter`
   (on Kaggle only `torch_geometric` is missing; uncomment the `pip install` line in the first cell).
   For a GPU on Windows/Linux, install a CUDA build of PyTorch, e.g.
   `pip install torch --index-url https://download.pytorch.org/whl/cu128`.
2. Put `train.csv`, `test.csv` and `sample_submission.csv` in `assignment/` next to the notebook. On Kaggle, the
   notebook finds them in `/kaggle/input` by itself. To use another folder, set `HW4_DATA_DIR=/path/to/folder`.
3. Run all cells. The notebook trains 18 runs (6 models × 3 learning rates, 200 epochs each) plus 20 final runs
   (4 architectures × 5 seeds on all 480 graphs). That's about 30 minutes on an RTX 4070 Ti SUPER. It uses the
   GPU automatically if PyTorch finds one. Running it writes the weights, `submission.csv`, the screenshots and the
   figures into the notebook's folder.

## Data split
The 480 graphs in `train.csv` are split 70/15/15, stratified by class, with seed 67: 336 training, 72 validation
and 72 **held-out test** graphs (12 per class). Validation picks the epoch, learning rate and best model. The
held-out test split is used only for the report's numbers. The 120 graphs in `test.csv` (the **Kaggle test set**)
have no labels and are only predicted for `submission.csv`.

## test_model
`test_model(weights_path="best_model_weights.pt", data_dir=None, out_path="submission.csv")` loads the saved ensemble,
rebuilds the test graphs with the saved scaler, averages the 20 graph models with Extra Trees, and writes
`submission.csv` in the row order of `sample_submission.csv`. To predict without retraining:
1. Run the cells from the top through **Model Definitions**. Then run the **Loss, Metrics and Training Function**
   cell (for `predict`) and the first cell of **Non-Graph Baseline** (for `graph_summary`). To skip fitting the
   trees, run only the `def graph_summary` part.
2. Run the `test_model` cell, or call `test_model("best_model_weights.pt")`.
