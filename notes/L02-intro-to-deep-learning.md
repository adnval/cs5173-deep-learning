# L02: Introduction to Deep Learning

Source: `lectures/CS5173_6073_Lecture2.pdf` (28 pages; text-extractable, equation/figure slides read from rendered pages)
Keywords: AI vs ML vs deep learning, supervised learning, unsupervised, semi-supervised, reinforcement learning, hypothesis class, approximation error, estimation error, optimization error, bias-variance tradeoff, empirical risk minimization (ERM), structural risk minimization (SRM), cross-validation, train/validation/test split, components of an ML model
Use when: defining learning types or risk/generalization terms, explaining bias-variance or ERM vs SRM, choosing a validation scheme, laying out the data/model/objective/optimization/model-selection pipeline for a homework or project write-up

## AI, machine learning, deep learning (pp. 2-6)
- Artificial Intelligence dates to 1956 (p. 2; slide illustrated with The Matrix "Machines").
- Machine learning = the algorithms inside AI. Listed examples (p. 3): decision trees, support-vector machines, regression analysis, Bayesian networks, Gaussian processes, linear regression, k-nearest-neighbor, k-means, artificial neural networks.
- Artificial neural networks (ANN) are one ML family (pp. 4-5); figure shows a "deep neural network" with input layer, hidden layers 1-3, output layer, fully connected.
- Deep learning (p. 6): a subset of machine learning; "deep" refers to the use of **multiple layers** in the network.

## Types of learning (pp. 7-21)
| Type | Slide definition | Examples on slides |
|---|---|---|
| Supervised (pp. 8-15) | labelled; goal: make predictions; each training case is an input vector $\boldsymbol{x}$ and a target output $y$ | classification, regression |
| Unsupervised (p. 17) | predict without supervision; goal: find structure in data; network mimics the data and uses the error in its mimicked output to correct itself | clustering, dimensionality reduction, autoencoder, deep belief network |
| Semi-supervised (p. 19) | combined labelled and unlabelled data; normally a small amount labelled, large amount unlabelled | weakly supervised learning, graph neural network |
| Reinforcement (p. 21) | feedback-based process; teach an agent to take actions based on the current environment to maximize reward | — |

Reinforcement learning terms (p. 21):
- **Policy**: what the RL algorithm is trying to learn; the probability of taking a particular action given the current state.
- **Value function**: what the RL algorithm tries to maximize; the expected return starting at a given state and following a given policy.
- **Exploration vs exploitation** trade-off.

## Supervised learning framing (p. 9)
- Choose a model class $y = g(\boldsymbol{x}; \boldsymbol{W})$: $g$ uses numerical parameters $\boldsymbol{W}$ to map each input vector to a predicted output.
- Learning = adjusting the parameters to reduce the discrepancy between the target output on each training case and the model's actual output.
- Two basic approaches to choosing the function: **empirical risk minimization** and **structural risk minimization**.

Two types of supervised learning (p. 15):
- **Classification**: target is a finite categorical label (car, cat, dog, bird, table, ...).
- **Regression**: target is a real number or a whole vector of reals; predicts a continuous quantity (stock price in 6 months, temperature at noon tomorrow).

## Approximation, estimation, optimization error (pp. 10-11)
Generalization error decomposes into components (figure: hypothesis class $\mathcal{H}$ as an ellipse):
- $c$: the true function (may lie outside $\mathcal{H}$).
- $h^*$: the hypothesis in $\mathcal{H}$ closest to the true function. **Approximation error** = distance $h^* \to c$.
- $\hat{h}$: the hypothesis learned from data. **Estimation error** = distance $\hat{h} \to h^*$.
- **Optimization error** additionally occurs if $\hat{h}$ is not actually found by the optimization algorithm.
- Question posed (p. 11): what happens as the hypothesis class gets larger? (Answer is not written on the slide; see Beyond the slides.)

## Bias-variance tradeoff (p. 12)
- Goal: avoid overfitting and underfitting.
- **Bias** (oversimplifies the model): difference between the average prediction of the model and the correct value.
- **Variance** (does not generalize): variability of the model's prediction for a given data point.
- Bullseye figure, four panels: low bias/low variance (tight cluster on center), high bias/low variance (tight cluster off center), low bias/high variance (scattered around center), high bias/high variance (scattered off center).

## Empirical risk minimization (p. 13)
- Gives theoretical bounds on a learning algorithm's performance.
- The supervised algorithm seeks the function $g$ that minimizes the risk:
$$R(g) = E\left[L(g(\boldsymbol{x}), y)\right], \qquad g^* = \arg\min_{g \in G} R(g)$$
- Assume the $n$ samples are drawn i.i.d. from the distribution; then the expectation of the empirical error equals the generalization error.

## Structural risk minimization (p. 14)
- SRM addresses overfitting by balancing model complexity against success at fitting the training data.
- Implemented by minimizing
$$E_{train} + \beta H(\boldsymbol{W})$$
where $E_{train}$ is the training error, $H(\boldsymbol{W})$ is the regularization function, and $\beta$ is a constant.

## Model validation (pp. 22-24)
- Model validation: evaluating whether a chosen model is appropriate; validation with existing data or with new data. Methods: residual diagnostics, cross-validation (p. 22).
- Cross-validation variants (p. 23): leave-p-out, **leave-one-out**, **k-fold**, **holdout**, repeated random sub-sampling (the bolded three are highlighted in red on the slide).
- Data usage (p. 24):
  - **Training set**: examples used to learn the model.
  - **Validation set**: examples used to tune the hyperparameters.
  - **Test set**: data used to evaluate a learned model.

## Components of an ML model (pp. 25-26)
Pipeline figure (p. 25), all feeding "Model Performance" (test data, performance metric):

| Data | Model | Objective | Optimization | Model selection |
|---|---|---|---|---|
| sample complexity, distribution, noise | features, hypothesis class, method | loss function, uncertainty | algorithm, implementation | hyperparameters, bias-variance tradeoff, performance metric |

Worked example, cats vs dogs image classification (p. 26):
- Data: how many images; balanced or imbalanced classes; background noise, object size and location.
- Model: features are image pixels; method is a CNN; hypothesis class is the set of all possible classifiers.
- Objective: cross-entropy loss (others possible).
- Optimization: e.g. stochastic gradient descent; backpropagation computes gradients.
- Model selection: how many layers, filters per layer, learning rate; selection metric can match the evaluation metric, e.g. ROC AUC.
- Model performance: confusion matrix; ROC AUC.

Review (p. 27): deep learning, supervised learning, generalization error, ERM/SRM, model evaluation, components of ML. Next class: math review (p. 28).

## Slide typos and gotchas
- The model class is written $y = g(\boldsymbol{x}; \boldsymbol{W})$ here; from L05 on the course uses Goodfellow's $y = f(\boldsymbol{x}; \theta)$. Same idea.
- $H(\boldsymbol{W})$ in SRM is a **regularizer**, not a hidden layer and not entropy $H(x)$ (both of which also use $H$ elsewhere).
- "The temperature at non tomorrow" (p. 15) means "at noon tomorrow".
- The ERM slide defines the true (expected) risk $R(g)$ but never writes the empirical risk itself; see below.

## Beyond the slides
- (Not on slides) Empirical risk: $\hat{R}_n(g) = \frac{1}{n}\sum_{i=1}^{n} L(g(\boldsymbol{x}^{(i)}), y^{(i)})$; ERM picks $\hat{g} = \arg\min_{g\in G} \hat{R}_n(g)$. Its expectation over i.i.d. samples equals $R(g)$, which is the p. 13 claim.
- (Not on slides) Answer to p. 11: a larger hypothesis class lowers approximation error (bias) but raises estimation error (variance) for fixed data size.
- (Not on slides) In deep learning practice SRM is weight decay: $\tilde{J}(\theta) = J(\theta) + \lambda \Omega(\theta)$, e.g. $\Omega = \tfrac12\|\boldsymbol{w}\|_2^2$.

## Project relevance
- Train/val/test discipline (p. 24): nuScenes has fixed train/val/test splits; tune on val, report on test (or val, as most fusion papers do), never tune on test.
- The data/model/objective/optimization/model-selection breakdown (p. 25) is a usable outline for a project report on a fusion detector.
