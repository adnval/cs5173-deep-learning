# HW3: Retina Blood Vessel Segmentation with U-Net

All code is in `ChuKevin_HW3Notebook.ipynb` (PyTorch). The U-Net is written from scratch (`DoubleConv` + `UNet`
classes), with no pre-defined U-Net library.

## Files
| File | What it is |
|---|---|
| `ChuKevin_HW3Notebook.ipynb` | Data analysis, U-Net definitions, training, tables, plots, `test_model`, submission |
| `best_model_weights.pt` | Weights of the best model by validation Dice (also stores the model name and normalization stats) |
| `best_model_weights.txt` | Text dump of the same weights |
| `submission.csv` | Kaggle submission (`Id`, `RLE`) |
| `make_submission.py` | Provided script. `python make_submission.py pred_masks` rebuilds `submission.csv` from the PNG masks |
| `screenshots/` | Training/testing logs for every model (per-epoch train/val loss and Dice, final test Dice/IoU) |
| `figs/` | Plots used in the report |

## How to run
1. Install: `pip install torch opencv-python-headless pandas scikit-learn matplotlib`
2. Data: either the Kaggle competition data (`train.csv`, `test.csv`, `train_images/`, `train_masks/`,
   `test_images/`) or the Canvas zips unzipped into one folder (`train/image`, `train/mask`, `test/image`,
   `test/mask`). On Kaggle the folder is found automatically under `/kaggle/input`. Locally:
   `export HW3_DATA_DIR=/path/to/data`.
   - The Dice/IoU test tables and the demo figure need the **test masks**, which are only in the Canvas zip.
3. Run the notebook top to bottom (`jupyter nbconvert --to notebook --execute ChuKevin_HW3Notebook.ipynb`).
   On a 4-core CPU the whole run takes about an hour, and much less on a Kaggle GPU.
4. To only predict with the saved weights, run the cells up to the model definitions and the loss/metric
   cell, then call:
   ```python
   test_model("best_model_weights.pt", data_dir="/path/to/data")
   ```
   `test_model` loads the weights, predicts all 20 test images, writes `pred_masks/0.png … 19.png` and
   `submission.csv`, and prints test Dice/IoU if test masks are available.
