# HW1: Cancer Mortality Regression with Deep Neural Networks (Kevin Chu)

All code is in `ChuKevin_HW1Notebook.ipynb` (PyTorch + scikit-learn), run on a Kaggle notebook (competition `hw-1-uc-2026`).
The task is to predict county cancer mortality (`TARGET_deathRate`, 2437 rows) as a regression problem, scored by
R². The notebook compares linear regression with five fully connected networks (DNN 8, 16-8, 16-8-4, 30-16-8-4,
64-32-16) trained with SGD and MSE, then retrains DNN-8 with Huber and MAE loss. DNN-8 was best on the test split
(R² 0.9367), and DNN-16-8-4 was submitted to Kaggle because it was best on validation (R² 0.9383).

## Contents
| File | What it is |
|---|---|
| `ChuKevin_HW1Notebook.ipynb` | All code: data analysis, preprocessing, training of all models, loss plots, submission |
| `ChuKevin_HW1Report.docx` | Submitted report: Steps 1–6 (Data, Model, Objective, Optimization, Model Performance, AI reflection) |
| `report.md` | Markdown copy of the report text, for reading and search |
| `best_model_weights.pt` | Best model `state_dict` |
| `best_model_weights.txt` | Text dump of the same weights |

## Notes
- Split 80/10/10 with `random_state=67`. Imputation and scaling are fit on the training split only; the target is
  standardized too and converted back before computing R².
- Preprocessing drops ID, Geography and binnedInc, drops columns that are mostly missing (PctSomeCol18_24), imputes
  the rest with the training mean, treats the avgAnnCount placeholder 1962.667684 as missing, and adds three log
  per-capita features.
- This is the earliest homework: most of the training code sits in one cell, and the data path is hardcoded to
  `/kaggle/input/competitions/hw-1-uc-2026/`.
