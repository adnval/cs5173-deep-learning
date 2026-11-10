---
hw: N
topic: <Assignment topic, e.g. Recurrent Neural Network>
course: CS 5173
author: Kevin Chu
---

<!--
Report template based on HW1/HW2. Copy to homework/hwN/report.md, fill in, then build:
  python3 homework/templates/build_report.py homework/hwN/report.md homework/hwN/ChuKevin_HWNReport.docx
Mirror the CURRENT assignment's step list and questions; add/remove steps as its prompt requires.
Style: first person, restate the question, concrete numbers (4 decimals), justify choices,
select by validation, note when differences are within noise. See homework/STYLE.md.
Images: ![](figs/name.png){width=6in}
-->

# Step 1: Data

The train.csv dataset was analyzed using the pandas library from Python.

**How many data samples are included in the dataset?**

There are <N> data samples included in the dataset. The following pandas function was used to find the number of data samples/rows in the dataset:

![](figs/samples.png){width=4in}

**Which problem will this dataset try to address?**

This dataset addresses the problem of <...> as a <regression / multi-class classification / ...> task. <What the input is, what is predicted, practical use.>

**What is the minimum value and the maximum value in the dataset?**

<Min/max of the label or input values and what they represent.>

**What is the dimension of each data sample?**

<Number of features / shape, which columns are excluded and why, how the model consumes it.> The following pandas function was used to find the number of columns in the dataset:

![](figs/columns.png){width=4in}

**Does the dataset have any missing information?**

<Yes/no, which columns and how many, and the function used.>

![](figs/missing.png){width=4in}

**What is the label of this dataset?**

The label of this dataset is <column>, and it represents <...>.

**How many percent of data will you use for training, validation, and testing?**

Of the <N> data samples, 80% of the data (<n>) will be used for training, 10% (<n>) will be used for validation, and the remaining 10% (<n>) will be used for testing.

**What kind of data pre-processing will you use for your training dataset?**

<Dropped columns and why, imputation/scaling fit on the training set only to prevent leakage, augmentation and what was deliberately not used, and why.>

# Step 2: Model

| **Model** | **<Metric>** |
|-----------|--------------|
| <Model A> | 0.0000 |
| <Model B> | 0.0000 |

<If asked: bias/variance analysis — which model underfit (low even on training), which overfit (larger train–test gap, more parameters), best/worst and possible reasons.>

# Step 3: Objective

<Loss function used and why. If asked to try another, report the comparison with numbers.>

# Step 4: Optimization

I used <optimizer, momentum, weight decay, batch size, LR schedule>.

<Plain-language explanation of each piece, why it was chosen, and any comparison (e.g. SGD vs Adam) with a note on whether the difference is within noise.>

# Step 5: Model Selection

**Which model gives the best performance (<Metric>)?**

<Ranking with numbers. Then the model chosen by validation, not test, and why. Note parameters/training time if relevant.>

| | **LR: 0.1** | **LR: 0.01** | **LR: 0.001** |
|---|---|---|---|
| **<Model A>** | 0.0000 | 0.0000 | 0.0000 |

**<Next question from the assignment prompt>**

<Answer.>

# Step 6: Model Performance

<Metric tables, then:>

Here are each model's performance plots (training and validation loss and accuracy):

![](figs/model_curves.png){width=6.5in}

# Step 7: AI Usage and Reflection

<https://claude.ai/share/...>

<Honest paragraph: what AI was used for, what you verified yourself, and at least one suggestion that was wrong, incomplete or not the best choice, and how you noticed.>
