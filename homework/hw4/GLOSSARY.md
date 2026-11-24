# HW4: ENZYMES Graph Classification

Classifying protein graphs from the ENZYMES dataset into one of six enzyme classes, for the
course's HW4 Kaggle competition.

## Data

**Graph**:
One protein, one row of the CSV. Its nodes are secondary-structure elements and its edges connect
elements that are neighbours in the amino-acid sequence or close in 3D space.
_Avoid_: Sample (in the report, "data sample" means one graph), molecule

**Node type**:
The secondary-structure category of a node (helix, sheet or turn, coded 1–3), from the `node_labels` column.
_Avoid_: Node label (confusable with the graph's class label)

**Node attributes**:
The 18 continuous values describing each node, from the `node_features` column.
_Avoid_: Node features (when node type is also meant)

**Enzyme class**:
The graph's target, an integer 1–6 (the EC top-level class), from the `label` column.
_Avoid_: Label (unqualified), node label

## Splits

**Kaggle test set**:
The 120 unlabelled graphs in `test.csv`, predicted for `submission.csv` and scored on the leaderboard.
_Avoid_: Test set (unqualified)

**Held-out test split**:
The stratified 15% (72 graphs) of the 480 labelled graphs in `train.csv`, never used for training or
selection, and the one fixed set on which all models are compared in the report.
_Avoid_: Test set (unqualified)

**Validation split**:
The stratified 15% (72 graphs) of the labelled graphs used to choose the epoch, model and learning rate.
_Avoid_: Dev set
