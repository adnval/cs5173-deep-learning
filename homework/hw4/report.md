---
hw: 4
topic: Graph Classification (ENZYMES)
course: CS 5173
author: Kevin Chu
---

# Step 1: Data

The train.csv and test.csv datasets were analyzed using pandas and numpy in Python. The node features, node types and edges of each graph are stored as JSON arrays inside the CSV, so they were parsed with `json.loads` first.

**How many data samples are included in the dataset?**

There are 600 data samples (graphs) included in the dataset: 480 labelled graphs in train.csv and 120 unlabelled graphs in test.csv, which are the graphs predicted for Kaggle. Every graph is one protein. The following function was used to find the number of data samples:

![](figs/samples.png){width=6in}

**Which problem will this dataset try to address?**

This dataset addresses the problem of predicting the function of a protein from its structure, as a multi-class graph classification task. Every protein in ENZYMES is an enzyme, and the goal is to predict which of the 6 top-level Enzyme Commission (EC) classes it belongs to, for example oxidoreductases (EC 1) or hydrolases (EC 3). Unlike the earlier homeworks, one sample is a whole graph and not a row of numbers or an image, so the model has to give one prediction for a graph that can have anywhere from 2 to 126 nodes.

**What are nodes, edges and features in your dataset?**

The nodes are the secondary structure elements of the protein (helices, sheets and turns), and the edges connect elements that are neighbours in the protein, either along the amino-acid sequence or close to each other in 3D space. Each node has 18 continuous attributes (`node_features`) and one node type (`node_labels`, 1 to 3). In total, the 480 training graphs have 15,595 nodes, so a graph has 32.49 nodes and 62.15 undirected edges on average. The edge lists are stored in both directions (480/480 graphs are symmetric) with no self-loops. The node features range from -213.00 to 761.70 and are on very different scales, for example f5 goes up to 761.70 while f4 only goes up to 13.79. The node types are also imbalanced: 7,585 type 1, 7,647 type 2 and only 363 type 3. The following functions were used to find these:

![](figs/graph_stats.png){width=6.5in}

![](figs/labels.png){width=6.5in}

The distribution of graph sizes is shown below. Most graphs have 15 to 50 nodes, with a long tail of larger proteins:

![](figs/graph_sizes.png){width=6in}

**Does the dataset have any missing information?**

No, the dataset does not have any missing information. There are 0 missing values in train.csv and test.csv, 0 NaN node features, and every graph has as many feature rows as its `num_nodes`. It is worth mentioning that 76 nodes have no edges at all (isolated nodes), which is not missing data, but it means those nodes can only use their own features. This is one reason I added the node degree as a feature.

![](figs/missing.png){width=6in}

**What is the label of this dataset?**

The label of this dataset is the `label` column, the enzyme class of the protein from 1 to 6. The classes are perfectly balanced with 80 graphs each, so Macro-F1 (the competition metric) and accuracy end up very close for every model.

**How many percent of data will you use for training, validation and testing?**

Of the 480 labelled graphs, 70% (336) will be used for training, 15% (72) for validation, and the remaining 15% (72) for testing. I used two stratified `train_test_split` calls with `random_state=67`, so the test split has exactly 12 graphs per class. I used 70/15/15 instead of the 80/10/10 from my earlier homeworks because with 80/10/10 the validation and test splits would only have 48 graphs (8 per class), and one graph would change the score by about 2%. Validation is used to choose the epoch, the learning rate and the model, and the test split is only used to report the scores, to keep the test set unbiased. Every model is compared on the same 72 test graphs.

![](figs/split.png){width=5in}

**What kind of data pre-processing will you use for your training dataset?**

I used four pre-processing steps. First, since the node attributes are heavy-tailed and on very different scales, I applied a signed log, `sign(x)·log(1+|x|)`, which shrinks large values but keeps the sign of negative values like f0 and f3. Second, I standardized each attribute with the mean and standard deviation of the **training split only** to prevent leakage, the same as fitting the scaler on training data in HW1. Third, I added the node type as a one-hot vector (3 values), because it is a category and not a number. Last, I added the node degree divided by 5, so the model knows how connected each node is (including the 76 isolated nodes). So in total each node has 18 + 3 + 1 = 22 features. During training I also used DropEdge, which removes 10% of the edges at random in every step, as a kind of data augmentation for the graph structure. I did not use other graph augmentations like dropping nodes, since some graphs only have 2 to 4 nodes and dropping one would change the protein a lot.

# Step 2: Model

All models share the same frame so that only the graph layer changes. A linear encoder maps the 22 node features to 128 hidden features, then `L` graph layers are applied, each `conv -> BatchNorm -> ReLU` with a residual connection. The graph-level readout is mean and max pooling over all nodes after every layer (jumping knowledge), and a 2-layer MLP with dropout 0.5 outputs the 6 class scores. I compared GCN with 1, 2 and 3 layers, and three other graph layers with 3 layers each: GAT (GATv2, which learns an attention weight for each neighbour), GraphSAGE (concatenates a node with the mean of its neighbours) and GraphConv (separate weights for the node itself and its neighbours). I also trained an Extra Trees forest on summary statistics of each graph (mean, std, max, min and quartiles of the attributes, neighbour-averaged attributes, size and node type fractions) as a baseline without message passing, and an ensemble that averages the probabilities of the four 3-layer graph models and Extra Trees. Each model is reported at its best learning rate by validation, on the held-out test split:

| **Model** | **Params** | **F1** | **Accuracy** |
|-----------|-----------|--------|--------------|
| GCN-1 layer | 86,406 | 0.6242 | 0.6250 |
| GCN-2 layer | 135,942 | 0.6124 | 0.6111 |
| GCN-3 layer | 185,478 | 0.5967 | 0.5972 |
| GAT-3 layer | 235,782 | 0.6348 | 0.6389 |
| GraphSAGE-3 layer | 234,630 | 0.6126 | 0.6111 |
| GraphConv-3 layer | 234,630 | 0.6276 | 0.6250 |
| Extra Trees (no graph) | – | 0.5858 | 0.5833 |
| Ensemble (4 GNNs + Extra Trees) | – | 0.6240 | 0.6250 |

On the held-out test split, GAT was the best single model (0.6348 F1) and Extra Trees was the worst (0.5858), but all graph models are within about 4 points of each other. With only 72 test graphs, one graph is worth 1.4%, so the difference between GCN-1 (0.6242), GraphConv (0.6276) and GAT (0.6348) is well within the margin of noise. To get a more reliable comparison, I also ran 5-fold cross validation on all 480 graphs outside the notebook (same models, 3 seeds each, so every graph is used for testing once). There the single graph models reached about 0.71 to 0.72 Macro-F1, Extra Trees 0.6837, and the ensemble 0.7512. So the held-out split seems to be a harder draw than average: even Extra Trees, which does not use the validation set at all, scored 10 points lower on it than in cross validation.

None of the models underfit, since every graph model reached a training Macro-F1 of 0.9970 to 1.0000 at its best learning rate. Instead, they all overfit: the training loss keeps dropping to about 0.45 while the validation loss levels off around 1.1 to 1.25 (see the curves in Step 6). The deeper models with more parameters did not help on this small dataset, for example GCN-3 (185,478 parameters) scored lower on test than GCN-1 (86,406), possibly because 336 training graphs are not enough for the extra layers. The graph models still beat Extra Trees in cross validation (about 0.71 vs 0.68), which shows that passing messages along the edges adds information on top of the summary statistics. The ensemble helped the most in cross validation, since different architectures make different mistakes and averaging them cancels some of those out.

# Step 3: Objective

I used the cross-entropy loss, since this is a multi-class classification problem with 6 classes, and the model outputs one score per class that softmax turns into probabilities. I added label smoothing of 0.1, which trains the model towards 0.9 for the correct class and spreads 0.1 over the other classes instead of a hard 1.0. Since every model quickly reached a training F1 of 1.0, label smoothing keeps the model from becoming overconfident on the 336 training graphs. I did not use class weights because the classes are perfectly balanced (80 each), so plain cross-entropy already treats every class equally, which matches the Macro-F1 metric.

# Step 4: Optimization

I used AdamW with weight decay 5e-4, a batch size of 32 graphs, and a OneCycle learning-rate schedule over 200 epochs.

Adam keeps a running average of each weight's gradient (like momentum) and of its squared gradient, and scales each weight's step by that, so every weight gets its own effective learning rate. This works well for graph networks, where the gradients of the encoder, the attention weights and the classifier can be on very different scales. AdamW is Adam with the weight decay applied directly to the weights instead of mixed into the gradient, which makes the weight decay act as real L2 regularization; I used it because the models were overfitting. The OneCycle schedule warms the learning rate up from a small value to the peak learning rate over the first 30% of training and then decays it with a cosine curve to almost zero. The warm-up keeps the first steps stable while BatchNorm statistics are still noisy, and the low learning rate at the end lets the model settle into a minimum, so the last epochs are stable. This is why I could keep the final weights when training the Kaggle model without a validation set. A batch size of 32 gives 11 steps per epoch on 336 graphs, which is enough noise to regularize but still stable for BatchNorm.

# Step 5: Model Selection

**Based on your training experience, which model gives the best performance?**

By validation Macro-F1, the best single model was GCN-3 layer at LR 0.003 (0.7612 on validation), but it only scored 0.5967 on the held-out test split. This is the biggest gap of all the models, and I think it shows that choosing one model by its best epoch on 72 validation graphs overfits the validation set a bit. On the held-out test split GAT was the best single model (0.6348), but as mentioned in Step 2 these differences are within noise. In the end, I chose the ensemble of GCN-3, GAT-3, GraphSAGE-3, GraphConv-3 and Extra Trees as my final model, since in 5-fold cross validation, which uses all 480 graphs and is much less noisy than one 72-graph split, it was clearly the best (0.7512 vs about 0.71 to 0.72 for the single graph models). For Kaggle, I retrained the ensemble on all 480 labelled graphs (25% more data than the training split) with 5 seeds for each architecture, so 20 graph models plus Extra Trees, and kept the final weights after 200 epochs. **The Kaggle public score was 0.76831**, which is close to the cross validation estimate of 0.7512.

**Have you experienced different learning rates?**

Yes, I trained every model with three learning rates, 0.01, 0.003 and 0.001 (the peak learning rate of OneCycle). The validation and test Macro-F1 are shown below:

| **Validation F1** | **LR: 0.01** | **LR: 0.003** | **LR: 0.001** |
|---|---|---|---|
| **GCN-1 layer** | 0.6441 | 0.6849 | 0.6285 |
| **GCN-2 layer** | 0.5259 | 0.7226 | 0.6519 |
| **GCN-3 layer** | 0.6419 | 0.7612 | 0.7482 |
| **GAT-3 layer** | 0.4675 | 0.7006 | 0.7401 |
| **GraphSAGE-3 layer** | 0.6231 | 0.6840 | 0.7020 |
| **GraphConv-3 layer** | 0.4536 | 0.7325 | 0.7043 |

| **Test F1** | **LR: 0.01** | **LR: 0.003** | **LR: 0.001** |
|---|---|---|---|
| **GCN-1 layer** | 0.5858 | 0.6242 | 0.5529 |
| **GCN-2 layer** | 0.5170 | 0.6124 | 0.5546 |
| **GCN-3 layer** | 0.5056 | 0.5967 | 0.5638 |
| **GAT-3 layer** | 0.4417 | 0.6806 | 0.6348 |
| **GraphSAGE-3 layer** | 0.5404 | 0.5710 | 0.6126 |
| **GraphConv-3 layer** | 0.4181 | 0.6276 | 0.6522 |

| **Test Accuracy** | **LR: 0.01** | **LR: 0.003** | **LR: 0.001** |
|---|---|---|---|
| **GCN-1 layer** | 0.5972 | 0.6250 | 0.5556 |
| **GCN-2 layer** | 0.5278 | 0.6111 | 0.5556 |
| **GCN-3 layer** | 0.5139 | 0.5972 | 0.5694 |
| **GAT-3 layer** | 0.4722 | 0.6806 | 0.6389 |
| **GraphSAGE-3 layer** | 0.5417 | 0.5556 | 0.6111 |
| **GraphConv-3 layer** | 0.4167 | 0.6250 | 0.6528 |

LR 0.01 was clearly too high: it was the worst learning rate for five of the six models on both validation and test (only GCN-1, the smallest model, did better with 0.01 than with 0.001), and for GAT and GraphConv it only reached a training F1 of 0.6594 and 0.4998, so the training was unstable and the models underfit. LR 0.003 and 0.001 were much closer. 0.003 was best by validation for four models (the GCNs and GraphConv) and 0.001 for GAT and GraphSAGE, which have more parameters. The best test score overall was actually GAT at LR 0.003 (0.6806), but since it was not the best by validation, I did not pick it, to keep the test set unbiased. In my cross validation runs, LR 0.001 was also slightly better than 0.003 for GCN (0.7274 vs 0.7044), but that is within noise, so I think anything between 0.001 and 0.003 works with AdamW and OneCycle.

**How do you avoid overfitting?**

Since every model reaches a training F1 of 1.0, overfitting was the main problem in this homework. I used dropout 0.5 in the classifier and 0.1 after every graph layer, weight decay 5e-4, label smoothing 0.1, DropEdge 0.1, and BatchNorm. I also kept the weights from the epoch with the best validation F1. I tried stronger regularization in cross validation (dropout 0.6 with DropEdge 0.2), but it was worse (0.6886 vs 0.7044), so the models seem to need their capacity, and more training data would be the real fix. This is why the final ensemble is retrained on all 480 graphs and averages 20 models, which reduces the variance of any single model.

# Step 6: Model Performance

**A. Report the performance plot of AUC curve.**

Below are the one-vs-rest ROC curves for each enzyme class on the held-out test split, for the best single model by validation (GCN-3 layer, LR 0.003) and for the ensemble. The macro AUC is the average of the six class AUCs:

![](figs/roc_auc.png){width=6.5in}

The ensemble has a higher macro AUC (0.8685) than GCN-3 (0.8356), and it is better for four of the six classes, with the biggest gains on EC 5 (0.9431 vs 0.8653) and EC 4 (0.8931 vs 0.8236). Even though the Macro-F1 of the ensemble (0.6240) on this split is about the same as the single models, the higher AUC means its probabilities rank the correct class higher more often, which could be why it did better in cross validation and on Kaggle. EC 5 is the easiest class for the ensemble (AUC 0.9431, 10 of 12 test graphs correct), while EC 1 is one of the hardest (AUC 0.8194, 6 of 12 correct). The test macro AUC of every model and learning rate is shown below:

| **Test AUC** | **LR: 0.01** | **LR: 0.003** | **LR: 0.001** |
|---|---|---|---|
| **GCN-1 layer** | 0.8252 | 0.8428 | 0.8155 |
| **GCN-2 layer** | 0.7931 | 0.8856 | 0.8134 |
| **GCN-3 layer** | 0.7956 | 0.8356 | 0.8438 |
| **GAT-3 layer** | 0.7539 | 0.8900 | 0.8729 |
| **GraphSAGE-3 layer** | 0.8000 | 0.8569 | 0.8366 |
| **GraphConv-3 layer** | 0.7509 | 0.8683 | 0.8713 |

Here are each model's training and validation loss and Macro-F1 at its best learning rate. The training F1 reaches 1.0 around epoch 100 to 130 for every model while the validation F1 levels off at about 0.65 to 0.75, which is the overfitting discussed in Step 5:

![](figs/model_curves.png){width=6.5in}

And here is the validation Macro-F1 of every model for each learning rate, where LR 0.01 is clearly noisier and lower:

![](figs/val_f1_by_lr.png){width=6.5in}

# Step 7: AI Usage and Reflection

<https://claude.ai/share/5ab3dfb0-aed8-4eb5-832c-6fea5ac4ef98>

I used Claude Code (Claude Opus) for this homework. I gave it the assignment, the three CSV files and the Kaggle link, and asked it to aim for at least 0.8 Macro-F1. It could not read the Kaggle page (it only loads in a browser), so it took the details, like the Macro-F1 metric and the submission format, from the assignment document instead. My computer did not have Python installed, so it set up the environment first and then explored the data. One check I thought was good was testing whether the `graph_id` numbers leak the label, since in the original ENZYMES files the graphs can be grouped by class. The IDs turned out to be shuffled, so there was no leak. Before writing the notebook, it used 5-fold cross validation to compare models, which is where the numbers of about 0.70 for a single graph model and 0.7512 for the ensemble came from.

The biggest mistake was the hardware. It installed the CPU version of PyTorch because my project notes said there was no GPU, even though my computer has an RTX 4070 Ti SUPER, and I only found out because I asked whether the runs were using my GPU. I told it to cancel and switch if the runs were not far along, but they were about 80% done, so it let them finish and installed the GPU version on the side. Then it found its own bug: the results were never saved because of a Windows file path, so those runs were lost anyway and had to be redone on the GPU, where they took about 10 minutes. Another suggestion that did not work out was the tuned settings (LR 0.001, hidden size 256, no DropEdge). Each single model looked about the same or slightly better in cross validation, but their ensemble was worse (0.7305 vs 0.7512), so I kept the original settings. When it checked its own first draft of this report against the notebook, it also found three wrong claims and fixed them, for example that LR 0.01 was the worst for every model when it was actually five of the six. This showed me that AI-written numbers need to be checked against the real outputs.

When the held-out test split came out much lower than cross validation (0.6240 vs 0.7512 for the ensemble), it explained that 72 test graphs is a small and noisy sample and that even Extra Trees dropped 10 points on that split, so it estimated my Kaggle score at about 0.65 to 0.75. The real public score was 0.76831, a bit higher than expected but close to the cross validation estimate. Since that is still below my 0.8 goal, it gave me the choice between more tuning and writing the report, and recommended stopping, because 0.8 is above most published results on ENZYMES and tuning against the public leaderboard could overfit it. I agreed and chose to write the report. I also asked it to explain parts of the results I did not understand, like what the AUC table means and why AUC is much higher than F1, which helped me understand the difference between ranking the right class high and getting the top prediction right. Overall, AI saved me a lot of setup and coding time, but the things that mattered most, like noticing the GPU was not used and deciding when to stop tuning, came from asking questions and not just accepting the first answer.
