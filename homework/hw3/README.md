# HW3: Retina Blood Vessel Segmentation with U-Net

PyTorch U-Net written from scratch (the `DoubleConv` and `UNet` classes), without any pre-defined U-Net.
The best model is the 4-block U-Net with BatchNorm at LR 0.001: test Dice 0.8039, IoU 0.6723, and Kaggle
public 0.80225 / private 0.80494.

## Two notebooks
| Notebook | Use it for |
|---|---|
| `ChuKevin_HW3Notebook.ipynb` | **The submitted notebook.** Run on a CPU; its saved outputs are the numbers in the report. |
| `kaggle/ChuKevin_HW3Notebook_kaggle.ipynb` | **New runs (GPU or CPU), no outputs.** Same models and training, plus GPU settings, Apple-silicon (MPS) support, a quick-check mode and more flexible data loading. In a CPU check, its first four models matched the submitted run exactly, epoch by epoch. |

`notebook_src.py` is the source the second notebook is generated from.

## Files
| File | What it is |
|---|---|
| `ChuKevin_HW3Report.docx` / `report.md` | Report (Steps 1–6 and AI reflection) and its Markdown source |
| `ChuKevin_HW3Prompts.docx` / `prompts.md` | All prompts used |
| `best_model_weights.pt` | Best model by validation Dice (also stores the model name and normalization stats) |
| `best_model_weights.txt` | Text dump of the same weights |
| `submission.csv` | Kaggle submission (`Id`, `RLE`) |
| `pred_masks/` | Predicted test masks (0.png … 19.png) |
| `make_submission.py` | Provided script; `python make_submission.py pred_masks` gives the same `submission.csv` |
| `screenshots/` | Training and testing log of every model (per-epoch train/val loss and Dice, final test Dice/IoU) |
| `figs/`, `*.png` | Figures used in the report |
| `requirements.txt` | Python packages |

## Data
Unzip the Canvas `train.zip` and `test.zip` into `homework/hw3/data/` so there are `data/train/image`,
`data/train/mask`, `data/test/image` and `data/test/mask`. `data/` is gitignored. The test masks are only
used to score the models (the Dice/IoU tables and the demo figure).

## Predict with the saved weights (`test_model`)
In the submitted notebook, `rle_encode` is defined in the same cell that saves the training results, so to
predict without retraining (run from `homework/hw3/`):
1. Run the cells from the top through "Loss, Metrics and Training Function" (skip the training cells).
2. Load the same encoder from the provided script:
   ```python
   from make_submission import encode_rle as rle_encode
   ```
3. Run the cell that defines `test_model`, then call:
   ```python
   test_model("best_model_weights.pt", data_dir="data")
   ```
`test_model` predicts all 20 test images, writes `pred_masks/` and `submission.csv`, and prints the test
Dice/IoU (Dice 0.8039, IoU 0.6723 with the saved weights).

## Train again on a GPU (NVIDIA or Apple silicon)
Use `kaggle/ChuKevin_HW3Notebook_kaggle.ipynb`. It picks the device itself (`cuda`, then `mps`, then `cpu`).
On a GPU it uses 100 epochs, 8 crops per image and 32 base channels, with mixed precision on NVIDIA.
It needs about 2–3 GB of GPU memory.

1. **Install PyTorch with GPU support.**
   - NVIDIA: run `nvidia-smi` to see your CUDA version, then use the matching command from
     <https://pytorch.org/get-started/locally/>, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu124`.
     A plain `pip install torch` on Windows gives a CPU-only build.
   - Mac (M1/M2/M3): a plain `pip install torch` already includes MPS support.
   - Then: `pip install -r requirements.txt`.
2. **Check that PyTorch sees the GPU:** `python -c "import torch; print(torch.cuda.is_available(), torch.backends.mps.is_available())"`.
   One of the two must be `True`.
3. **Point the notebook at the data.** Jupyter runs a notebook from its own folder (`kaggle/`), so set
   `HW3_DATA_DIR` to the full path of `homework/hw3/data`:
   - macOS/Linux: `export HW3_DATA_DIR="$(pwd)/data"` (run from `homework/hw3/`)
   - Windows PowerShell: `$env:HW3_DATA_DIR = "$PWD\data"`
4. **Quick check (about a minute)** with 2 epochs, to make sure everything works:
   `HW3_QUICK=1 jupyter nbconvert --to notebook --execute kaggle/ChuKevin_HW3Notebook_kaggle.ipynb --output quick_check.ipynb`
   (PowerShell: set `$env:HW3_QUICK=1` first, then `Remove-Item Env:HW3_QUICK` afterwards).
   The first output line should say `cuda` or `mps`. The numbers are not real results; delete
   `kaggle/quick_check.ipynb` and the files it wrote in `kaggle/`.
5. **Full run:** `jupyter nbconvert --to notebook --execute --inplace kaggle/ChuKevin_HW3Notebook_kaggle.ipynb`,
   or open it and Run All. The weights, `submission.csv`, `screenshots/` and plots are written to `kaggle/`,
   so the submitted results in this folder stay untouched. The report would need updating to use them.
