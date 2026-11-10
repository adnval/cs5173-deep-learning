# Homework structure & Kevin's writing style

Learned from HW1 (cancer mortality regression) and HW2 (MNIST digit classification).
Use this for drafting, reviewing, or explaining homework so it matches how Kevin works.
Kevin's reports include an **AI Usage and Reflection** section with a share link to the AI chat,
so AI help is disclosed. Help in a way he can stand behind: explain choices so he understands them.

## Templates (`homework/templates/`)
- `report_template.md`: the report skeleton (front matter + `# Step N` sections + standard
  Data questions). Copy it to `homework/hwN/report.md`, fill it in, then build the .docx:
  `python3 homework/templates/build_report.py homework/hwN/report.md homework/hwN/ChuKevin_HWNReport.docx`
  - The output has the same cover page, fonts, headings, bold questions, inline-code style and
    centered "Grid Table Light" tables as HW1/HW2.
  - Needs `pandoc` (installed here).
  - Check it by rendering: `soffice --headless --convert-to pdf`, then `pdftoppm`.
  - Pandas-output screenshots come from Kevin's Kaggle notebook. Leave image placeholders
    for him, or use saved plots.
- `notebook_template.ipynb`: a Kaggle notebook skeleton with the HW2 section order and conventions.
- `reference.docx`: the style reference used by the build script. Don't replace it with a raw
  report: the original lacks pandoc's "Table" style, and tables render broken without it.

## How assignments are structured
- Each homework is a **Kaggle competition** (e.g. `hw-1-uc-2026`) with `train.csv`, `test.csv`,
  and a sample submission. Work is done in a **Kaggle notebook** (GPU available on Kaggle; the cloud
  environment here is CPU-only). Framework so far: **PyTorch** (+ pandas, numpy, scikit-learn, matplotlib).
- **Deliverables**, in a folder named `ChuKevin_HWN/`:
  - `ChuKevin_HWNNotebook.ipynb`
  - `ChuKevin_HWNReport.docx`
  - best model weights (`best_model_weights.pt`/`.pth`, plus a `best_model_weights.txt` text dump)
  - a Kaggle `submission.csv`.
- **The report follows numbered steps**, each a `# Step N: <Name>` heading.
  - **Step 1: Data** — the same question list every time, each question as a **bold heading**
    answered in a paragraph:
    - How many data samples are included in the dataset?
    - Which problem will this dataset try to address?
    - What is the minimum value and the maximum value in the dataset?
    - How many features / what is the dimension of each data sample?
    - Does the dataset have any missing information?
    - What is the label of this dataset?
    - How many percent of data will you use for training, validation, and testing?
    - What kind of data pre-processing will you use for your training dataset?
  - **Step 2: Model** — a results table, with the model name and its metric to 4 decimals.
    HW1 also included a bias/variance analysis: which model underfit or overfit, best/worst, and why.
  - **Step 3: Objective** — the loss function. HW1 also had "Can you try a different loss function?"
  - **Step 4: Optimization** — the optimizer and why. HW2 explained SGD, momentum, Nesterov,
    weight decay and OneCycle in plain words, plus an SGD vs Adam comparison.
  - **Step 5: Model Selection** — the best model plus the assignment's questions. In HW2 these were:
    - Accuracy table by learning rate.
    - Have you experienced different learning rates?
    - Any other learning rate you would like to try?
    - Have you tried other learning rate techniques?
    - How do you avoid overfitting and underfitting?
  - **Step 6: Model Performance** — metric tables (HW2: F1 and AUC by model × LR), train/val
    loss and accuracy plots, and the best model's ROC curve.
  - **Final step: AI Usage and Reflection** — a claude.ai share link and a short honest paragraph
    on how AI was used, plus any AI suggestion that turned out wrong
    (e.g. "it assumed ResNet18 would be my best model, it turned out VGG was").
  - The step list varies a little between assignments, so always mirror the current assignment's prompt.

## Writing style (report prose)
- **First person, plain and direct.** "I trained…", "I chose…", "I compared the two by…".
  Sounds like a student explaining to a classmate, not a paper. No hype, no filler.
- **Restate the question in the answer's first sentence**, then give the number.
  For example: "There are 42000 data samples included in the dataset."
- **Show the evidence.** Put a pandas screenshot right after a sentence like
  "The following pandas function was used to find …".
- **Concrete numbers everywhere**, often in parentheses: "(0.9535 and 0.9579)", "(~28s) vs (~175s)",
  "1,828 missing, about 75% of the samples". Metrics to 4 decimals.
- **Justify every choice** with "because", "since" or "as". Mention alternatives that weren't chosen
  and why (e.g. flipping wasn't used because it changes the digit; Geography was dropped for high cardinality).
- **Rigor habits he cares about:**
  - Select models by **validation**, not test, "to keep the test set unbiased".
  - Fit scalers and imputation on the **training set only** to prevent leakage.
  - Point out when differences are **within noise** ("with 4200 test images, the difference is well
    within margin of noise").
  - Note the trade-offs: parameter count and training time.
- **Recurring phrases:** "It is worth mentioning…", "In the end, I chose…", "so in total…",
  "could be worth trying", "take it with a grain of salt".
- **Bias/variance language from lecture:** underfit = low even on training data, i.e. too simple;
  overfit = high train score with a larger train–test gap and more parameters for limited data.
- **Tone is modest and hedged where appropriate:** "possibly because…", "could be random variation".
- Paragraphs are medium length. No bullet lists in the prose answers; tables are used for results.
- Small grammar slips do appear (e.g. "much less parameters"). When polishing, fix them gently
  without changing his voice.

## Notebook/code style
- Markdown section headers that mirror the report:
  - Import Libraries / Load Data
  - Data Analysis
  - Split
  - Pre-processing
  - Model Definitions
  - Training
  - Comparisons
  - Model Selection tables
  - Curves
  - ROC
  - Submission & Saving Weights
- `SEED = 67` / `random_state=67`. 80/10/10 split via two `train_test_split` calls,
  stratified for classification.
- Short comments only ("# Impute missing values with training-set means only").
- Compact helpers rather than big frameworks: `train_model(...)` with a manual mini-batch loop,
  a best-val checkpoint (`copy.deepcopy(state_dict)`), and `MODEL_BUILDERS` / `architectures` dicts
  to loop over models × learning rates.
- Results collected into **pandas DataFrames** and printed or `display`ed as the report's tables.
- Plots saved with `plt.savefig(..., dpi=150)` for the report.
- The submission is written with an `assert` sanity check on its length and columns, then the
  weights are saved.

## Running log
- **HW1** (regression, R²):
  - DNN-8 best on test (0.9367).
  - DNN-16-8-4 selected by validation for Kaggle.
  - Linear regression underfit (0.8818).
  - Huber and MAE were slightly worse than MSE.
- **HW2** (MNIST, accuracy):
  - ResNet18 best on test (0.9960).
  - VGG selected by validation (0.9957), with 0.58M params vs 11.2M.
  - SGD + Nesterov + OneCycle; LR 0.1 was usually best and 0.001 underfit.
  - Small factual slip: the report says pixel "0 is black, 255 is white". Kaggle's Digit Recognizer
    describes higher values as darker, i.e. ink. Watch for this in later image assignments.
- **HW3** (retina vessel segmentation, U-Net from scratch, Dice/IoU):
  - Data: 80 train + 20 test, 512×512 RGB; masks anti-aliased (threshold at 127); ~8.7% vessel pixels.
  - Train on random 256×256 crops + flips/rot90, predict on full 512×512; BCE + Dice loss, Adam + cosine.
  - CPU run (40 epochs, 16 base channels): 4 blocks + BatchNorm best by val (0.8107), test Dice 0.8039 / IoU 0.6723.
    2/3 blocks close (0.7969 / 0.8004); no BatchNorm 7–11 Dice points worse; LR 0.001 > 0.01 > 0.0001.
  - Submitted the CPU set. Kaggle: public 0.80225, private 0.80494.
  - Gotchas: the competition data has only the CSVs (images and test masks come from the Canvas zip);
    the official RLE is row-major (C order); `*.pt` is gitignored, so force-add the weights.
