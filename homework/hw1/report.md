# HW1 Report (markdown copy)

Text of the submitted `ChuKevin_HW1Report.docx`, converted for reading and search. Figures are omitted; the submitted file is the record.

# Step 1: Data

The train.csv dataset was analyzed using the pandas library from Python.

**How many data samples are included in the dataset?**

There are 2437 data samples included in the dataset. The following pandas function was used to find the number of data samples/rows in the dataset:

*[figure omitted: see the submitted report]*

**Which problem will this dataset try to address?**

This dataset will be used to predict the results of cancer mortality rates as a regression problem since the result is more of a continuous value rather than a category. The dataset includes socioeconomic, biological, and ethnic features such as median income, poverty percentage, median age of both male and females, household size, marriage status, race, etc., to help in improving the accuracy of the model’s prediction. The following pandas function was used to find a list of all the columns/features in the dataset:

*[figure omitted: see the submitted report]*

**What is the minimum value and the maximum value in the dataset?**

The minimum mortality rate for the dataset was 59.7 while the maximum value was 362.8. The following pandas function was used to find the min and max values of TARGET_deathRate in the dataset:

*[figure omitted: see the submitted report]*

**How many features in each data samples?**

The dataset has 35 columns, however one of those columns is the ID identifier for each sample and another is the label. One additional column to note is the Geography column, which can be excluded as a feature because it is a mostly unique and high cardinality categorical identifier. Another column to note is the binnedInc column, which can be dropped since its value is stored as a string which means it can't be multiplied with a weight. One last column is PctSomeCol18_24; it is missing a high number of values so it would be best to exclude it from the features. So in total, each data sample has 30 original features. During preprocessing, three additional features are engineered from these (log deaths per capita, log cases per capita, and log deaths per case), so the models are trained on 33 input features. The following pandas function was used to find the amount of columns/features in the dataset:

*[figure omitted: see the submitted report]*

**Does the dataset have any missing information? E.g., missing features**

Some of the data samples are missing values in columns such as the percentage of people 18-24 years old with some college education (PctSomeCol18_24) with about 1828 missing values, percentage of people that are 16+ years old and employed (PctEmployed16_Over) with about 123 missing values, and percentage of people with private insurance as their only source of coverage (PctPrivateCoverageAlone) with about 480 missing values. This pandas function was used to find the sum of the data samples in each column that had null/empty values:

*[figure omitted: see the submitted report]*

**What is the label of this dataset?**

The label of this dataset is the value we are trying to predict: the cancer mortality rate, TARGET_deathRate.

**How many percent of data will you use for training, validation, and testing?**

80% of the data will be for training, 10% will be for validation, and the remaining 10% will be for testing.

**What kind of data pre-processing will you use for your training dataset?**

First, the non-feature columns that were identified earlier (ID, TARGET_deathRate, Geography) will be dropped, along with binnedInc, which is stored as a string range and is already captured by the numeric medIncome column. The ID is a unique row identifier and as a result, doesn't have any predictive signal. TARGET_deathRate is dropped from the features because it is the label of the dataset. Geography is dropped because it is mostly high cardinality, which could cause overfitting and give cause for it to be dropped as well. For the data samples/features that are missing values, a combination of dropping the entire column and imputing (filling in values with the training-set mean) will be done for pre-processing. Columns like PctEmployed16_Over (123 missing) and PctPrivateCoverageAlone (480 missing) can undergo imputing since they are only missing a small to moderate number of values. Columns like PctSomeCol18_24 (1,828 missing, about 75% of the samples) are going to be dropped because they have a much higher number of missing values. The avgAnnCount column also contains a repeated placeholder value (1962.667684) where the real count was unavailable, so those entries are treated as missing as well. Three additional features are engineered from the existing columns: the log of deaths per capita, the log of cases per capita, and the log of deaths per case. The data is then split into training, validation, and testing sets (80/10/10) before imputing, so the mean values come only from the training set and no information leaks from the validation or test data. Finally, the features are normalized/standardized using the scaler, which is fit on the training data only and then applied to the validation and test data. The target is standardized the same way, and the predictions are converted back to the original death-rate units before computing R².

# Step 2: Model

| **Model**            | **Test R-Squared** |
|----------------------|--------------------|
| Linear Regression    | 0.881762           |
| DNN 8-Output         | 0.936688           |
| DNN 16-8-Output      | 0.933375           |
| DNN16-8-4-Output     | 0.935610           |
| DNN-30-16-8-4-Output | 0.922938           |
| DNN-64-32-16-Output  | 0.928919           |

**Analyze the hypothesis your model learned in terms of bias and variance. Which model underfitted? Which model overfitted? Which model works best and which model works worst? What could be the possible reason?**

Linear regression underfitted the data since it had the lowest R-squared value on the training (0.8926), validation (0.8987), and test (0.8818) sets. Because it is low even on the training data, it is too simple for this data since it can only learn linear relationships. The DNN-30-16-8-4 and DNN-64-32-16 models overfitted slightly, since they have the most parameters and the highest training R-squared (0.9535 and 0.9579), but their test R-squared dropped to 0.9229 and 0.9289, a gap of about 0.03. That is larger than the gap of the smaller networks, and there are only about 1,950 training samples. DNN-8 worked the best on the test set (0.9367, MSE 54.35) because it is complex enough to learn nonlinear patterns while being small enough to avoid overfitting, and it has the smallest gap between training (0.9391) and test R-squared. DNN-16-8-4 had the highest validation R-squared (0.9383), so it was the model selected for the Kaggle submission. Linear regression worked the worst (test MSE 101.51) because it was underfitted.

# Step 3: Objective

**Can you try a different loss function?**

Yes, I trained the DNN-8-output model with Huber loss and Mean Absolute Error (MAE), keeping everything else the same (same seed, learning rate, epochs, and data split). Huber loss got a test R-squared of 0.9295 (MSE of 60.53) and MAE got 0.9278 (MSE of 61.94). Both are slightly lower than the original MSE loss, which got 0.9367 (MSE of 54.35). Huber and MAE are less sensitive to outliers than MSE, but R-squared is calculated from squared error, so a model trained directly on MSE is expected to score best on that metric. The drop is small (about 0.007 to 0.009), which suggests the outliers in this dataset don't have a large effect on the model. Huber did slightly better than MAE, possibly because it behaves like MSE for small errors, which gives smoother gradients for SGD, though the difference is small enough that it could be random variation.

# Step 4: Optimization

SGD was used to train my model.

# Step 5: Model Performance

**Models’ Loss Plots**

*[figure omitted: see the submitted report]*

*[figure omitted: see the submitted report]*

# Step 6: AI Usage and Reflection

**Describe at least one instance where an AI tool’s suggestion was wrong, incomplete, or not the best choice. How did you notice this, and what did you change?**

[**https://claude.ai/share/2d33af2e-cb69-4bab-bec3-1fdef5adeca4**](https://claude.ai/share/2d33af2e-cb69-4bab-bec3-1fdef5adeca4)

With my AI usage, I didn’t notice anything wrong. I used AI for mostly generating insights and asking it questions on the way I should approach analyzing and processing the data. I also asked it to help me with Huber Loss implementation as I was confused on how to implement it. I did take what it said with a grain of salt and made sure to double check and verify everything it suggested.
