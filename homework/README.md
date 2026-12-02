# Homework (finished)

All four Homeworks are submitted and graded work. Treat these folders as **read-only records**: read them for
Kevin's code and writing style and for reusable code, but don't edit the submitted files.

| HW | Topic | Data | Models compared | Metric | Result | Ran on |
|---|---|---|---|---|---|---|
| [HW1](hw1/README.md) | Regression with DNNs | Cancer mortality, 2437 rows | Linear regression vs 5 MLPs; MSE vs Huber vs MAE | R² | DNN-8 test 0.9367 | Kaggle CPU |
| [HW2](hw2/README.md) | Image classification with CNNs | MNIST, 42000 images | DNN, ConvNet, VGG, ResNet18 × 3 LRs; SGD vs Adam; ensemble | Accuracy | ResNet18 test 0.9960, VGG chosen by val | Kaggle GPU |
| [HW3](hw3/README.md) | Segmentation with U-Net (from scratch) | Retina vessels, 80 + 20 images, 512 x 512 | U-Net 2/3/4 blocks ± BatchNorm; 3 LRs | Dice / IoU | 4 blocks + BN: Dice 0.8039, IoU 0.6723 | Local CPU |
| [HW4](hw4/README.md) | Graph classification with GNNs | ENZYMES, 480 + 120 graphs | GCN 1/2/3, GAT, GraphSAGE, GraphConv × 3 LRs; Extra Trees; ensemble | Macro-F1 | Ensemble: 5-fold CV 0.7512, Kaggle 0.76831 | Local GPU |

Each `hwN/` holds the submitted notebook (`ChuKevin_HWNNotebook.ipynb`), the submitted report
(`ChuKevin_HWNReport.docx`, or `.pdf` for HW4), a markdown copy of the report text (`report.md`), the best
weights (`best_model_weights.pt` + `.txt` dump), and a `README.md`. HW3 and HW4 also have `figs/` (report
figures) and `screenshots/` (training logs rendered as images).

## Where to look for what
- **Kevin's code and writing conventions**: `docs/style.md` (distilled from all four, HW3/HW4 are the current form).
- **Best reference notebooks**: HW4 (most complete: config cell, `find_data_dir`, `MODEL_BUILDERS`, `train_model`,
  seeds, ensemble, `test_model`, weights dump), then HW3 (model written from scratch, `save_screenshot`).
- **Reusable templates**: `templates/notebook_template.ipynb` (HW3/HW4 layout) and `templates/report_template.md` +
  `templates/build_report.py` (Markdown → .docx in the HW report format; needs pandoc).

## Lessons that carry over to the final project
- Pick by **validation**, report on **test**; never choose a model by its test score (HW2, HW4).
- Small evaluation sets are noisy: one HW4 test graph was worth 1.4%. Say when a gap is within noise, and prefer
  cross validation or repeated seeds when the data allows (HW4).
- Compare learning rates for every model; 3 values spaced ~3x apart (0.01 / 0.003 / 0.001) was the HW4 choice.
- AdamW + OneCycle was stable across all GNNs (HW4); SGD + Nesterov + OneCycle for CNNs (HW2).
- Save the best weights as a checkpoint dict (model name + state_dict + normalization stats) so `test_model` can
  rebuild the model without retraining (HW3, HW4).
- When dumping fp16 weights to text, call `.float()` before numpy `round(5)`: rounding multiplies by 1e5, past the
  fp16 max of 65504, and the dump prints `nan` (HW4 fix).
