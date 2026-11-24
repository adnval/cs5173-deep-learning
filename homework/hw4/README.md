# HW4: ENZYMES Graph Classification with GCN and GAT (Kevin Chu)

All code is in `ChuKevin_HW4Notebook.ipynb` (PyTorch + PyTorch Geometric). Each graph is one protein, and the
task is to predict its enzyme class (1–6). The notebook compares GCN with 1 layer, GCN with 2 layers and a
2-layer GAT, each at 3 learning rates and 3 seeds, on one fixed split of the 480 labelled graphs.

## Contents
| File | What it is |
|---|---|
| `ChuKevin_HW4Notebook.ipynb` | All code: data analysis, graph building, models, training, tables, plots, `test_model`, submission |
| `best_model_weights.pt` | Best run by validation Macro-F1 (also stores the model name and the node attribute mean/std) |
| `best_model_weights.txt` | Text dump of the same weights |
| `submission.csv` | Kaggle predictions for the 120 test graphs |
| `screenshots/` | Training and testing log of every run: train/val loss and Macro-F1 every 5 epochs, final held-out test scores |
| `figs/` | Report figures: best model's curves, validation F1 by learning rate, ROC curves |
| `tests/` | pytest checks of the notebook's code cells (parsing, split, models, training, `test_model`) |
| `GLOSSARY.md` | Terms used in the report and code (e.g. held-out test split vs Kaggle test set) |

## How to run
1. Install the packages: `pip install torch torch_geometric pandas scikit-learn matplotlib jupyter`
   (on Kaggle, only `torch_geometric` may be missing; uncomment the `pip install` line in the first cell).
2. Put `train.csv`, `test.csv` and `sample_submission.csv` in a folder named `assignment/` next to the notebook.
   On Kaggle, the notebook finds them in `/kaggle/input` by itself. To use another folder, set
   `HW4_DATA_DIR=/path/to/folder`.
3. Run all cells. The notebook trains 27 runs (3 models × 3 learning rates × 3 seeds, 200 epochs each) and
   uses a GPU automatically if PyTorch finds one. Running it writes the weights, `submission.csv`, the
   screenshots and the figures into the notebook's folder.

## Data split
The 480 graphs in `train.csv` are split 70/15/15, stratified by enzyme class, with seed 67: 336 training,
72 validation and 72 **held-out test** graphs. The validation split chooses the epoch, model and learning rate,
and the held-out test split is only used for the report's numbers. The 120 graphs in `test.csv` (the
**Kaggle test set**) have no labels and are only predicted for `submission.csv`.

## test_model
`test_model` loads the trained weights and predicts. To predict without retraining:
1. Run the cells from the top through "Loss, Metrics and Training Function" (skip "Training All Models"
   and everything after it up to the `test_model` section).
2. Run the cell that defines `save_best_weights` and `test_model`.
3. Call it:
   ```python
   test_model("best_model_weights.pt")                  # writes submission.csv for the Kaggle test set
   test_model("best_model_weights.pt", held_out=True)   # prints Macro-F1, accuracy and AUC on the held-out test split
   ```

## Tests
From `homework/hw4`, with the packages and `pytest` installed: `python -m pytest tests -q`.
The tests run only the notebook cells tagged `lib`, so the notebook stays one self-contained file for Kaggle.
