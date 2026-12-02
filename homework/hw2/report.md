# HW2 Report (markdown copy)

Text of the submitted `ChuKevin_HW2Report.docx`, converted for reading and search. Figures are omitted; the submitted file is the record.

# Step 1: Data

The train.csv dataset was analyzed using the pandas library from Python.

**How many data samples are included in the dataset?**

There are 42000 data samples included in the dataset. The following pandas function was used to find the number of data samples/rows in the dataset:

*[figure omitted: see the submitted report]*

**Which problem will this dataset try to address?**

This dataset addresses the problem of handwritten digit recognition, more specifically digits 0-9, as a supervised multi-class image classification task. Each digit is treated as a class, giving 10 classes in total. Given a 28-pixel x 28-pixel grayscale image of a handwritten digit, the model must predict which class (digits 0-9) the handwritten digit belongs to. This problem has practical uses, as it can be used for things like automated reading of postal codes or bank checks.

**What is the minimum value and the maximum value in the dataset?**

The pixel values in the dataset range from 0 to 255 which represents the grayscale intensity (0 is black, 255 is white) of each pixel. The label values in the dataset range from 0 to 9, which represents each of the 10 digits that the models’ predictions are going to classify each image under.

**What is the dimension of each data sample?**

Each data sample has 784 pixels (number of columns excluding label), which if we take the square root of, we can say that each is a 28-pixel x 28-pixel grayscale image of a handwritten digit. In the dataset CSV file, each image is flattened into 1 row of 784 columns (pixel0 to pixel783). The CNN models reshape each row into a (1, 28, 28) tensor while the DNN uses the flattened 784-value vector. The following pandas function was used to find the number of columns in the dataset:

*[figure omitted: see the submitted report]*

**Does the dataset have any missing information?**

No, there is no missing information in the dataset. Every image’s pixel each has a value ranging from 0 to 255 and no null values. This was confirmed by using the following function to sum up missing/empty/null values in each column:

*[figure omitted: see the submitted report]*

**What is the label of this dataset?**

The label of this dataset is the label column, and it represents the digits 0-9 shown in each image that are the classes for the model to predict and classify each image under.

**How many percent of data will you use for training, validation, and testing?**

Of the 42000 data samples, 80% of the data (33600) will be used for training, 10% (4200) will be used for validation, and the remaining 10% (4200) will be used for testing.

**What kind of data pre-processing will you use for your training dataset?**

The pixel values are first scaled from a range of 0-255 to 0-1 and then reshaped into (1, 28, 28) tensors for the CNN models. They are then standardized using the mean and standard deviation calculated from the training set only to prevent leakage. To address potential overfitting, data augmentation was done onto the training data by rotating, zooming, and shifting the images by a slight degree. Flipping the images weren’t considered because then the images would no longer represent the same digit (0-9). Because the dataset did not have any missing data, no additional cleaning or resampling was required.

# Step 2: Model

| **Model**                       | **Accuracy** |
|---------------------------------|:------------:|
| DNN                             |    0.9869    |
| ConvNet                         |    0.9914    |
| VGG                             |    0.9945    |
| ResNet18                        |    0.9960    |
| Ensemble (ConvNet+VGG+ResNet18) |    0.9952    |

# Step 3: Objective

Cross-Entropy was used as the loss function to train my models.

# Step 4: Optimization

I used SGD with Nesterov momentum, weight decay of 5e-4, a batch size of 128, and a OneCycle learning rate schedule.

SGD updates the model’s weights after each small batch of images by moving them in the direction that lowers the loss. Momentum (around 0.9) keeps part of the previous updates so that the training is smoother and faster. Nesterov momentum is a version that estimates where the weights are heading before computing the gradient, which reduces overshooting. Weight decay adds a small penalty on large weights to help prevent overfitting. The OneCycle schedule starts with a small learning rate, increases it during the first 20% of training, and then decreases it to nearly zero, which keeps early training stable and lets the model settle at the end.

I chose SGD with momentum as it is the standard optimizer for image classification with CNNs and tends to generalize well. The learning rates (0.1, 0.01) in this assignment are also well within typical range for SGD, while Adam usually becomes unstable at 0.1. I compared the two by testing ConvNet with Adam at a 0.001 LR, which I got 0.9931, vs SGD at a 0.01 LR, which I got 0.9914. While Adam did perform slightly better, it is worth mentioning that with 4200 test images, the difference is well within margin of noise. In the end, I chose to keep SGD as it let me test the full range of LRs (0.1, 0.01, 0.001) while still performing exceedingly well.

# Step 5: Model Selection

**Which model gives the best performance (Accuracy)?**

ResNet18 achieved the highest test accuracy of 0.9960, followed by the ensemble at 0.9952, VGG at 0.9945, ConvNet at 0.9914, and DNN at 0.9869.

|              | **LR: 0.1** | **LR: 0.01** | **LR: 0.001** |
|--------------|-------------|--------------|---------------|
| **DNN**      | 0.9869      | 0.9850       | 0.9612        |
| **ConvNet**  | 0.9914      | 0.9914       | 0.9864        |
| **VGG**      | 0.9945      | 0.9943       | 0.9914        |
| **ResNet18** | 0.9960      | 0.9955       | 0.9857        |

While ResNet18 achieved the highest test accuracy, it was not chosen as the final model as validation accuracy was the deciding factor to keep the test set unbiased. When it comes to validation accuracy, VGG scored the best at 0.9957 while ResNet18 scored 0.9955, hence VGG was selected as the best model. It is worth mentioning too that VGG has much less parameters (0.58M) compared to ResNet18 (11.2M) and trains about 6 times faster (~28s) vs ResNet18 (~175s).

*[figure omitted: see the submitted report]*

**Have you experienced different learning rates?**

In addition to testing LRs of 0.1 and 0.01, I also included testing for an LR of 0.001 as well for each model.

**Any other learning rate you would like to try?**

Since an LR of 0.1 often was the best in my case, maybe ones that are greater like 0.2 or 0.3 could be worth trying. I would also try values like 0.03 or 0.05 that are between 0.01 and 0.1 as they both also performed similarly well. Because 0.001 consistently underfit, I would try 0.003 or 0.005 to see whether a slightly larger LR closes the gap.

**Have your tried other learning rate technique?**

Yes, I used a OneCycle schedule, which allows a warmup to keep the early steps stable, allowing a high LR of 0.1 to train successfully. The LR starts at 1/25 of the peak value, then rises to the peak over the first 20% of training, and then decreases to nearly zero. The decay helps the model settle into a good solution. Some other possible techniques include constant rate, step decay, and reduce-on-plateau.

**How do you avoid overfit your model and underfit your model?**

Overfitting measures was covered in the data pre-processing section, but essentially I did data augmentation, dropout, weight decay, batch normalization, and keeping the model with the best-validation checkpoint. As for underfitting, having enough model capacity, enough epochs, and a good LR all contribute to minimizing/avoiding underfitting.

# Step 6: Model Performance

Here are each model’s F1 and AUC scores:

<table style="width:88%;">
<colgroup>
<col style="width: 12%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
<col style="width: 9%" />
</colgroup>
<thead>
<tr>
<th></th>
<th colspan="2"><strong>DNN</strong></th>
<th colspan="2"><strong>ConvNet</strong></th>
<th colspan="2"><strong>VGG</strong></th>
<th colspan="2"><strong>ResNet18</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td></td>
<td><strong>F1</strong></td>
<td><strong>AUC</strong></td>
<td><strong>F1</strong></td>
<td><strong>AUC</strong></td>
<td><strong>F1</strong></td>
<td><strong>AUC</strong></td>
<td><strong>F1</strong></td>
<td><strong>AUC</strong></td>
</tr>
<tr>
<td><strong>LR: 0.1</strong></td>
<td>0.9868</td>
<td>0.9998</td>
<td>0.9914</td>
<td>1.0000</td>
<td>0.9945</td>
<td>1.0000</td>
<td>0.9959</td>
<td>1.0000</td>
</tr>
<tr>
<td><strong>LR: 0.01</strong></td>
<td>0.9849</td>
<td>0.9997</td>
<td>0.9914</td>
<td>0.9999</td>
<td>0.9943</td>
<td>1.0000</td>
<td>0.9954</td>
<td>1.0000</td>
</tr>
<tr>
<td><strong>LR: 0.001</strong></td>
<td>0.9607</td>
<td>0.9989</td>
<td>0.9864</td>
<td>0.9997</td>
<td>0.9914</td>
<td>0.9999</td>
<td>0.9857</td>
<td>0.9999</td>
</tr>
</tbody>
</table>

Here are each model’s performance plots (training and validation loss and accuracy):

*[figure omitted: see the submitted report]*

*[figure omitted: see the submitted report]*

*[figure omitted: see the submitted report]*

*[figure omitted: see the submitted report]*

Here is the selected best model’s AUC-ROC curve:

*[figure omitted: see the submitted report]*

# Step 7: AI Usage and Reflection

<https://claude.ai/share/7a43c042-f7ae-4dbb-b0fa-bd311e62b906>

Regarding my AI usage, I mostly considered what I understood, and the things that I didn’t understand, I made sure I got more clarity for. I mainly used AI to answer some questions about the data set and what approaches and insights it may have had for me in regards to training the model. While it assumed ResNet18 would be my best model, it turned out that VGG was my best model. Insights about the low-learning rate curves improving at epoch 15 also turned out to be inaccurate as my data showed them plateauing/flattening.
