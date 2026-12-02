# HW3: Retina Blood Vessel Segmentation with U-Net (Kevin Chu)

All code is in `ChuKevin_HW3Notebook.ipynb` (PyTorch). The U-Net is written from scratch (the `DoubleConv` and
`UNet` classes), without any pre-defined U-Net. The notebook was run top to bottom on a CPU, and its saved
outputs are the results in the report. The best model is the 4-block U-Net with BatchNorm at LR 0.001:
test Dice 0.8039, IoU 0.6723, and Kaggle public 0.80225 / private 0.80494.

## Contents
| File | What it is |
|---|---|
| `ChuKevin_HW3Report.docx` | Report: Steps 1–6 and the AI reflection |
| `report.md` | Markdown copy of the report text, for reading and search |
| `ChuKevin_HW3Notebook.ipynb` | All code: data analysis, U-Net models, training, tables, plots, `test_model`, submission |
| `best_model_weights.pt` | Best model by validation Dice (also stores the model name and normalization stats) |
| `best_model_weights.txt` | Text dump of the same weights |
| `screenshots/` | Training and testing log of every model: per-epoch train/val loss and Dice, final test Dice/IoU |
| `figs/` | Figures used in the report: data examples, training curves, learning-rate curves, demo predictions |

## How to run
1. Install the packages: `pip install torch opencv-python-headless numpy pandas scikit-learn matplotlib jupyter`.
2. Put the course data in a folder named `data/` next to the notebook, so that there are `data/train/image`,
   `data/train/mask`, `data/test/image` and `data/test/mask` (`data/` is gitignored). To use another folder,
   set `HW3_DATA_DIR=/path/to/data`.
3. Run all cells. The notebook trains U-Nets with 2, 3 and 4 blocks, each with and without BatchNorm, and then
   two more learning rates for the best one (40 epochs each, about an hour in total on a 4-core CPU). It uses
   a GPU automatically if PyTorch finds one. Running it writes the weights, `submission.csv`, `pred_masks/`,
   the plots and the screenshots into the notebook's folder.

## test_model
`test_model` loads the trained weights and predicts the test set. In the notebook, `rle_encode` is defined in
the same cell that saves the training results, so to predict without retraining:
1. Run the cells from the top through "Loss, Metrics and Training Function" (skip the training cells).
2. Define the run-length encoder (the same function as in the notebook and the course's `make_submission.py`):
   ```python
   def rle_encode(binary):
       flat = binary.astype(np.uint8).reshape(-1)
       idx = np.flatnonzero(np.diff(np.r_[0, flat, 0]))
       return " ".join(str(x) for pair in zip(idx[::2] + 1, idx[1::2] - idx[::2]) for x in pair)
   ```
3. Run the cell that defines `test_model`. It calls `test_model()` with the saved weights, which predicts all
   20 test images, saves the masks to `pred_masks/`, writes `submission.csv`, and prints the test Dice and
   IoU (Dice 0.8039, IoU 0.6723). To use other weights or data: `test_model("weights.pt", data_dir="path")`.
