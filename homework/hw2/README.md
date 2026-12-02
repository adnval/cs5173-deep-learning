# HW2: MNIST Digit Recognition with CNNs (Kevin Chu)

All code is in `ChuKevin_HW2Notebook.ipynb` (PyTorch + torchvision), run on a Kaggle GPU notebook (Digit Recognizer,
42000 labelled 28 x 28 images). The notebook compares a DNN, a ConvNet, a small VGG and ResNet18 at learning rates
0.1, 0.01 and 0.001 (SGD with Nesterov momentum, weight decay 5e-4, OneCycle), plus an Adam check and an ensemble.
ResNet18 was best on the test split (accuracy 0.9960), and VGG at LR 0.1 was chosen as the best model because it was
best on validation (0.9957) with 0.58M parameters vs 11.2M.

## Contents
| File | What it is |
|---|---|
| `ChuKevin_HW2Notebook.ipynb` | All code: data analysis, split, augmentation, models, training across learning rates, tables, curves, ROC, submission |
| `ChuKevin_HW2Report.docx` | Submitted report: Steps 1–7 (Data … Model Performance, AI reflection) |
| `report.md` | Markdown copy of the report text, for reading and search |
| `best_model_weights.txt` | Text dump of the VGG weights (layer name, shape, values 8 per line). The `.pt` file was not kept |

## Notes
- Split 80/10/10 stratified with seed 67. Pixels are scaled to 0–1 and standardized with training-split statistics.
- Augmentation is small rotations, zooms and shifts; no flips, since a flipped digit is a different digit.
- HW2 set the notebook layout that HW3 and HW4 built on: configuration constants, `MODEL_BUILDERS`, `train_model`
  with a `history` dict, results tables by learning rate, curves, ROC, and submission.
