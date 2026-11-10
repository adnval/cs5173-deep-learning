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
| `figs/`, `*.png` | Figures used in the report (data examples, curves, demo predictions) |

## How to run on Kaggle (GPU)
1. Create a notebook, upload `ChuKevin_HW3Notebook.ipynb` (File → Import Notebook).
2. Settings → Accelerator → GPU (T4 or P100).
3. Add Input → the competition `hw-3-uc-2026`, and also the Canvas `train.zip`/`test.zip` uploaded as a
   private dataset (needed only for the test masks used in the Dice/IoU tables and demo figure).
4. Run All (or Save Version → Save & Run All). On GPU the notebook uses 100 epochs, 8 crops per image,
   32 base channels and mixed precision. Outputs (`submission.csv`, `best_model_weights.pt`, `screenshots/`,
   plots) end up in `/kaggle/working`. Submit `submission.csv` to the competition.

## How to run on your own GPU (NVIDIA or Apple silicon)
The notebook picks the device by itself (`cuda`, then `mps`, then `cpu`). On a GPU it switches to the
bigger settings: 100 epochs, 8 crops per image and 32 base channels, plus mixed precision on NVIDIA.
It needs only about 2–3 GB of GPU memory.

1. **Get the code.** Pull this branch and work inside `homework/hw3/`.
2. **Make an environment and install PyTorch with GPU support.**
   - NVIDIA: run `nvidia-smi` to see your CUDA version, then use the matching command from
     <https://pytorch.org/get-started/locally/>, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu124`.
     A plain `pip install torch` on Windows gives a CPU-only build.
   - Mac (M1/M2/M3): a plain `pip install torch` already includes MPS support.
   - Then: `pip install -r requirements.txt`.
3. **Check that PyTorch sees the GPU:** `python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"`.
   One of the two must be `True`.
4. **Put the data in `homework/hw3/data/`.** Unzip the Canvas `train.zip` and `test.zip` there so you get
   `data/train/image`, `data/train/mask`, `data/test/image`, `data/test/mask`. The notebook finds `data/`
   by itself, so no environment variable is needed. `data/` is in `.gitignore`, so the dataset is never committed.
5. **Quick check (about a minute):** run everything with 2 epochs to make sure it all works:
   - macOS/Linux: `HW3_QUICK=1 jupyter nbconvert --to notebook --execute ChuKevin_HW3Notebook.ipynb --output quick_check.ipynb`
   - Windows PowerShell: `$env:HW3_QUICK=1; jupyter nbconvert --to notebook --execute ChuKevin_HW3Notebook.ipynb --output quick_check.ipynb; Remove-Item Env:HW3_QUICK`

   The first output line should say `cuda` (or `mps`). Delete `quick_check.ipynb` afterwards, because its
   numbers are not real results and it overwrites the weights, plots and submission in this folder.
6. **Full run:** open the notebook in Jupyter or VS Code and Run All, or
   `jupyter nbconvert --to notebook --execute --inplace ChuKevin_HW3Notebook.ipynb`.
   This overwrites the notebook outputs, `best_model_weights.pt`, `submission.csv`, `screenshots/` and the
   plots with your GPU results. The report numbers then need updating to match.

## How to run on CPU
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
