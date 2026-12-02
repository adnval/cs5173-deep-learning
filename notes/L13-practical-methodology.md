# L13: Practical Methodology

Source: `lectures/CS5173_6073_Lecture13.pdf` (19 pages; text-extractable, figures and init formulas read from rendered pages)
Keywords: practical methodology, goals and metrics, precision, recall, F1, mAP, IoU, imbalanced data, end-to-end, baseline model, overfitting, underfitting, gather more data, capacity, hyperparameter tuning, grid search, random search, Optuna, Ray Tune, WandB, TensorBoard, Xavier/Glorot init, He init
Use when: planning or justifying experiments (final project), choosing metrics and baselines, debugging under/overfitting, tuning hyperparameters, choosing weight initialization

Objective (p. 1): how to successfully apply deep learning techniques.

## Three-step process (p. 2)
1. **What is your goal?** How to quantitatively evaluate it? What is important to your problem? Choose metrics.
2. **Build a system**: start from a simple end-to-end system.
   - Apply the state-of-the-art model from related publications.
   - Choose the baseline from number of training samples, noise level, data-structure complexity.
   - No structure -> FC; spatial structure -> CNN; sequential -> recurrent; graph -> graph model.
3. **Data-driven refinement**: what changes to make based on your data.

## Flow chart (p. 3, repeated with highlights on p. 6, p. 12)
```
Set Goals & Metrics -> Establish Baseline Model -> Iterative Improvements
Iterative Improvements -> {Gather More Data, Adjust Model Capacity <-> Tune Hyperparameters,
                           Design New Model, Design New Loss} -> Evaluate & Repeat
```
- p. 3 highlights goals/metrics, p. 6 the baseline, p. 12 the iterative-improvement loop.

## Set goal (p. 4)
- Goal depends on the application:
  - Implantable cardioverter defibrillator (ICD): **tiny model, fast inference**; device has 258 KB flash, 64 KB SRAM.
  - Lung CT tumor detection: **accurate, precise**.
- Imbalance example: "1000 normal, 1 disease; accuracy = 99.9%, Sensitivity = 100%, F1 = ?, Precision = ?" -> accuracy alone is misleading on imbalanced data; you must look at precision/F1.

## Choose metrics (p. 5)
- Accuracy? Is the dataset balanced? Use comprehensive evaluation metrics.
| Task | Metrics on slide |
|---|---|
| Classification | accuracy, precision, recall, F1, AUC |
| Segmentation | IoU, pixel accuracy, dice coefficient |
| Object detection | mAP, IoU |
| Image reconstruction | SSIM (structured similarity index), signal-to-noise ratio, MSE |
| Language | perplexity, bits-per-character, bits-per-word, word error rate, BLEU |

## Build a system (p. 7-8)
- Build an end-to-end system to avoid spending too much time on small sub-problems.
  - Advantages: learns the full task from data ("let data speak"); fewer hand-designed components.
  - Disadvantages: needs more data; excludes potentially useful hand-designed components.
- End-to-end example (p. 8), autonomous driving: modular pipeline LiDAR/camera/radar -> **Perception** (computer vision, point clouds, radar, 3D reconstruction, object tracking, prediction, **sensor fusion**) -> **Localization** (GPS, map; SLAM, EKF localization, RTK) -> **Planning** (trajectory generation, decision making; uses car parameters) -> **Control** -> steering/throttle. Versus a single "end to end network" mapping all sensors + GPS + map + car parameters directly to steering/throttle.

## Should you use a deep model? (p. 9)
- Depends on the data.
- **Little structure, large noise** (simple function suffices, few samples; Bayesian approach): logistic regression, SVM, boosted trees, random forest.
- **Complex structure, little noise** (noise does not hide the structure, many samples, complex function needed): deep model.

## Data structure -> model (p. 10)
- No structure, standard length -> fully connected network.
- Spatial (grid) -> CNN.
- Sequential -> recurrent.
- Spatial + sequential -> CNN over space and recurrent over sequence, or convolution over space and time (WaveNet).
- Graph -> graph model.

## Start baseline (p. 11)
- FC model: 2-3 layer MLP, ReLU, batch normalization, Adam, dropout?
- CNN model: **download a pretrained model**, deep residual network, batch normalization, Adam.
- Sequential model: LSTM, SGD, gradient clipping.
- Graph model: GNN, pooling.
- "Read problem related papers!"

## Data-driven adaptation (p. 13)
- Use data to target the changes you make; choose what to do based on your data, not on what is most popular now.
- **Underfitting** (debug): inspect data, inspect code for bugs, tune optimization settings, increase model complexity.
- **High test error** (overfitting): data augmentation, dropout, collect more data (test using a subset of training data), use a large model and apply a regularizer.

## Whether to gather more data (p. 14)
- Consider test-set performance, the cost of gathering more data, and how much to gather.
- Goodfellow Fig. 5.4 (synthetic degree-5 polynomial regression): as training-set size grows, the fixed-capacity (quadratic) model's train error rises and test error falls, but test error asymptotes high (not enough capacity); the optimal-capacity model's test error approaches the Bayes error. Optimal capacity (polynomial degree) grows with training-set size and plateaus once complex enough. Training error can fall below Bayes error by memorization.

## Manually tuning hyperparameters (p. 15-16)
- Goal: match the model's **effective capacity** to the task complexity. Effective capacity depends on:
  - Representational capacity (more layers / hidden units -> higher).
  - The learning algorithm's ability to minimize the training cost.
  - How much the cost function and training procedure regularize the model.

| Hyperparameter | Increases capacity when |
|---|---|
| Number of hidden units | Increased |
| Learning rate | Tuned optimally |
| Convolution kernel width | Increased |
| Implicit zero padding | Increased |
| Weight decay coefficient | Decreased |
| Dropout rate | Decreased |

## Automated hyperparameter tuning (p. 17)
- Expensive; often start from a range.
  - **Grid search**, e.g. learning rate {0.1, 0.01, 0.001, 0.0001, 0.00001} x layer width {1024, 512, 256}.
  - **Random search**.
  - **Model-based** hyperparameter tuning.
- Tuning tools: Ray Tune, Optuna, Hyperopt, Scikit-optimize, Google Vizier, Microsoft NNI, AWS SageMaker, Azure ML.
- Experiment tracking: Neptune, WandB, Comet, TensorBoard, Optuna, HiPlot.

## Weight initialization (p. 18)
- Zero initialization.
- Random initialization: random normal, random uniform.
- **Xavier/Glorot** (for sigmoid), uniform on $[-x, x]$ with
$$x = \sqrt{\frac{6}{\text{inputs} + \text{outputs}}}$$
- **Normalized Xavier/Glorot**: normal, mean 0,
$$\sigma = \sqrt{\frac{2}{\text{inputs} + \text{outputs}}}$$
- **He uniform** (for ReLU): as printed on the slide,
$$w_i \sim U\left[-\sqrt{\tfrac{6}{\text{fan\_in}}},\ \sqrt{\tfrac{6}{\text{fan\_out}}}\right]$$
- **He normal**: $w_i \sim N(0, \sigma)$, $\sigma = \sqrt{\tfrac{2}{\text{fan\_in}}}$.

## Next class (p. 19)
- Autoencoder, representation learning, deep generative learning, graph model, transformer, diffusion.

## Slide typos and gotchas
- He uniform on p. 18 has fan_in on the lower bound and fan_out on the upper bound; the standard form is symmetric, $U[-\sqrt{6/\text{fan\_in}}, \sqrt{6/\text{fan\_in}}]$.
- p. 4's numbers: if a model flags the single disease case (sensitivity 100%) and accuracy is 99.9% over 1001 samples, it made about one false positive, so precision = 1/2 and F1 = 2/3. A model predicting "normal" for everything also gets 99.9% accuracy with sensitivity 0. The point: accuracy hides this.
- "Model layer {1024, 512, 256}" on p. 17 is a width (hidden units), not a layer count.
- Fig. 5.4 on p. 14 is Goodfellow's; the "Bottom" panel in its caption is the right-hand plot on the slide.

## Beyond the slides
- (Not on slides) Formulas: precision $= TP/(TP+FP)$, recall/sensitivity $= TP/(TP+FN)$, $F1 = 2PR/(P+R)$, IoU $= |A \cap B| / |A \cup B|$, Dice $= 2|A \cap B| / (|A|+|B|)$.
- (Not on slides) Random search usually beats grid search at equal budget because only a few hyperparameters matter; sample learning rate and weight decay on a log scale.
- (Not on slides) Standard debugging step before tuning: overfit a tiny subset (one batch) to near-zero loss; if that fails it is a bug or an optimization problem, not a capacity problem.

## Project relevance
- The flow chart is the template for the final project's experiment plan: fix metrics first (nuScenes **mAP** and **NDS**, plus per-class AP; IoU/center-distance matching), establish a baseline (a published model such as BEVFusion/TransFusion with pretrained backbones, per p. 11 "download a pretrained model"), then change one thing at a time and evaluate.
- p. 8 frames camera-LiDAR **sensor fusion** as part of the perception module of a modular driving stack, which is the setting for this project.
- Use p. 13 to decide what to try when results disappoint: under-fitting vs. high test error, and track runs with TensorBoard/WandB.
