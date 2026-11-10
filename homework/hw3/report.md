---
hw: 3
topic: Medical Image Segmentation (U-Net)
course: CS 5173
author: Kevin Chu
---

<!-- DRAFT written with Claude. Read every answer, check each number against the notebook output, and
rewrite anything you would not say yourself before submitting. -->

# Step 1: Data

The retina images and masks were loaded with OpenCV and analyzed with numpy/pandas in Python.

**How many data samples are included in the dataset?**

There are 100 data samples included in the dataset: 80 training images with their blood vessel masks (listed in train.csv) and 20 test images (listed in test.csv, Id 0–19). Each sample is one retinal fundus image paired with one segmentation mask. The course zip also includes the 20 test masks, which I only used to score the models, never for training. The following output from the notebook shows the number of samples:

![](figs/step1_samples.png){width=5in}

**Which problem will this dataset try to address?**

This dataset addresses the problem of retinal blood vessel segmentation as a binary semantic segmentation task. Given a color fundus photograph of the retina, the model has to classify every pixel as either blood vessel (1) or background (0). This has practical use in ophthalmology, as the shape, width and branching of the vessels help with the early detection of diseases like diabetic retinopathy, and drawing these masks by hand is slow.

**What is the dimension ranging in the dataset?**

Every image in the dataset is 512 x 512 pixels with 3 color channels (RGB), and every mask is 512 x 512 with a single grayscale channel, so the dimensions do not actually vary in this version of the dataset even though the description says they might. The image pixel values range from 0 to 255. The mask values also range from 0 to 255 with all 256 values present, because the vessel edges are anti-aliased, so the masks are not perfectly binary as given (the assignment mentions "might need a little process to make it binary").

**Does the dataset have any missing information?**

No, there is no missing information in the dataset. Every one of the 80 training images has a matching mask with the same Id, and every image and mask could be read with the same 512 x 512 shape. This was confirmed with the following check:

![](figs/step1_missing.png){width=5in}

**What is the label of this dataset?**

The label of this dataset is the segmentation mask of each image, a 512 x 512 map where vessel pixels are 1 and background pixels are 0 after thresholding. It is worth mentioning that the classes are very imbalanced, as only about 8.74% of all pixels are vessels, which is why I did not rely on pixel accuracy (predicting all background would already give about 91%) and used Dice and IoU instead.

![](data_examples.png){width=6in}

**How many percent of data will you use for training, validation, and testing?**

Of the 100 data samples, 64% (64 images) will be used for training, 16% (16 images) will be used for validation, and the remaining 20% (the 20 provided test images) will be used for testing. I split the 80 labelled training images 80/20 into training and validation with `random_state=67`, and used the provided test set as the test set, so that every model is compared on the same test images, as the hint says. The validation set was used to pick the best epoch and the best model, to keep the test set unbiased.

**What kind of data pre-processing will you use for your training dataset?**

I converted the masks to binary by thresholding at 127 (above is vessel), since the given masks are anti-aliased grayscale. The images were scaled to 0–1 and then standardized per RGB channel with the mean and standard deviation of the training split only, to prevent leakage from the validation and test sets. For data augmentation, every training step takes random 256 x 256 crops from the 512 x 512 training images (2 crops per image per epoch) with random horizontal and vertical flips and random 90° rotations. Flipping and rotating are fine here, unlike for digits in HW2, because blood vessels do not have a fixed orientation, and cropping gives the model many different patches out of only 64 training images while also making training faster on my hardware. Because the U-Net is fully convolutional, validation and testing are done on the full 512 x 512 images without cropping. I did not resize the images, because the thinnest vessels are only one or two pixels wide and would disappear when downscaling.

# Step 2: Model

I built the U-Net from scratch in PyTorch. Each encoder block has two 3 x 3 convolutions (each followed by BatchNorm and ReLU), then a 2 x 2 max-pool; the decoder uses a 2 x 2 transposed convolution (up-conv), concatenates the skip connection from the matching encoder block, and applies two more 3 x 3 convolutions, and a final 1 x 1 convolution gives one vessel logit per pixel, as in the U-Net from lecture 10. I used padding of 1, so the output is the same size as the input and the skip connections do not need cropping. The first block has 16 channels and the channels double after every pooling. The hyperparameters I changed were the number of blocks (2, 3 or 4 encoder/decoder blocks), whether BatchNorm is used, and the learning rate. All runs used 40 epochs, Adam and the same split, and were scored on the same 20 test images:

| **Model** | **LR** | **Parameters** | **Val Dice** | **Test Dice** | **Test IoU** | **Time (s)** |
|---|---|---|---|---|---|---|
| U-Net 2 blocks | 0.001 | 117,361 | 0.8000 | 0.7969 | 0.6629 | 391 |
| U-Net 2 blocks (no BN) | 0.001 | 117,041 | 0.7176 | 0.7202 | 0.5655 | 302 |
| U-Net 3 blocks | 0.001 | 482,737 | 0.8061 | 0.8004 | 0.6675 | 472 |
| U-Net 3 blocks (no BN) | 0.001 | 482,033 | 0.7415 | 0.7282 | 0.5756 | 407 |
| U-Net 4 blocks | 0.001 | 1,942,577 | 0.8107 | 0.8039 | 0.6723 | 817 |
| U-Net 4 blocks (no BN) | 0.001 | 1,941,105 | 0.7011 | 0.6946 | 0.5373 | 465 |
| U-Net 4 blocks | 0.01 | 1,942,577 | 0.7939 | 0.7880 | 0.6513 | 533 |
| U-Net 4 blocks | 0.0001 | 1,942,577 | 0.7267 | 0.7257 | 0.5698 | 517 |

Adding blocks only helped a little (test Dice 0.7969, 0.8004 and 0.8039 for 2, 3 and 4 blocks with BatchNorm), even though the 4-block model has about 16 times as many parameters as the 2-block model. With only 20 test images, the 0.0070 difference between 2 and 4 blocks is small enough that I would take it with a grain of salt. Removing BatchNorm made a much bigger difference, dropping the test Dice by 0.0722 to 0.1093. None of the models overfit: the validation and test Dice are within about 0.01 of each other for every model, and the validation curves in Step 6 keep improving or stay flat instead of going back down. The models without BatchNorm and the 4-block model with LR 0.0001 underfit, since even their training Dice stayed low (about 0.68–0.71) after 40 epochs.

# Step 3: Objective

I trained every model with the sum of binary cross-entropy (BCE) and Dice loss, `loss = BCE(logits, mask) + (1 − soft Dice)`. BCE is the standard per-pixel loss for a binary task and gives smooth, stable gradients, but by itself it is dominated by the background, since about 91% of the pixels are background. The Dice loss uses the predicted probabilities directly, and since it measures overlap with the vessel pixels, the imbalance does not matter to it, and it directly optimizes the metric used by the Kaggle leaderboard. Combining them gave the stable start of BCE with the vessel focus of Dice. The model outputs one logit per pixel, and at evaluation time a sigmoid probability above 0.5 is counted as a vessel.

# Step 4: Optimization

I used the Adam optimizer with a learning rate of 0.001, a batch size of 8 crops, and a cosine annealing schedule that lowers the learning rate smoothly to almost 0 over the 40 epochs.

Adam keeps a running average of each weight's gradients (like momentum) and of their squared size, and uses it to give each weight its own step size. I chose it because it works well with the default learning rate of 0.001 without much tuning, and with only 8 training runs possible on my CPU I could not afford a big search over SGD learning rates and momentum like in HW2. The cosine schedule lets the model take bigger steps at the start and then fine-tune with small steps at the end, which made the validation Dice settle instead of bouncing around in the last epochs. For each run I kept the weights from the epoch with the best validation Dice.

# Step 5: Model Selection

**Which model gives the best performance?**

The 4-block U-Net with BatchNorm and a learning rate of 0.001 gives the best performance, with a test Dice of 0.8039 and a test IoU of 0.6723. I selected it because it also had the best validation Dice (0.8107), not because of its test score, to keep the test set unbiased. I used Dice and IoU instead of pixel accuracy, because only 8.74% of pixels are vessels, so a model that predicts no vessels at all would already be about 91% accurate. It is worth mentioning that the 3-block model was very close (0.8004) with about a quarter of the parameters and a little over half the training time (472s vs 817s), so it would be a reasonable choice if speed mattered more. This 4-block model's weights are the ones saved in `best_model_weights.pt` and used for the Kaggle submission. On Kaggle, this submission scored 0.80225 on the public leaderboard and 0.80494 on the private leaderboard, which is close to the 0.8039 I measured on the test set myself.

| **Model** | **Dice and IoU with normalization** | **Dice and IoU without normalization** |
|---|---|---|
| U-Net 2 blocks | Dice 0.7969, IoU 0.6629 | Dice 0.7202, IoU 0.5655 |
| U-Net 3 blocks | Dice 0.8004, IoU 0.6675 | Dice 0.7282, IoU 0.5756 |
| U-Net 4 blocks | Dice 0.8039, IoU 0.6723 | Dice 0.6946, IoU 0.5373 |

Here "normalization" means BatchNorm layers after every convolution in the U-Net. The input images were standardized the same way in every run, so the only difference between the two columns is the BatchNorm layers. BatchNorm helped every depth, and it helped the deepest model the most. Without it, the models predicted no vessels at all (Dice 0) for the first 5 to 8 epochs before starting to learn, and the 4-block model without BatchNorm even collapsed back to almost 0 around epoch 11 before recovering (see the curves in Step 6). This matches the lecture's explanation that BatchNorm keeps each layer's inputs at a stable scale, which makes deeper networks easier and faster to train.

**Have you experienced different learning rates?**

Yes, I trained the best architecture (4 blocks with BatchNorm) with learning rates of 0.01, 0.001 and 0.0001:

| | **LR: 0.01** | **LR: 0.001** | **LR: 0.0001** |
|---|---|---|---|
| **Test Dice** | 0.7880 | 0.8039 | 0.7257 |
| **Test IoU** | 0.6513 | 0.6723 | 0.5698 |

0.001 was the best. With 0.01, the validation Dice jumped around in the first 10 epochs (for example it dropped from 0.7332 at epoch 7 to 0.6116 at epoch 9) because the steps were too big, and it ended a bit lower at 0.7880. With 0.0001 the model learned too slowly and was still underfitting after 40 epochs, with a validation loss of about 1.12 compared to 0.43 for 0.001. One thing I noticed is that LR 0.01 ended with a lower validation loss (0.34) than LR 0.001 (0.43) but a lower Dice, so a lower loss did not always mean better masks after thresholding at 0.5, which is why I selected models by validation Dice and not by loss. All runs used a cosine schedule that lowers the learning rate during training, and with a longer budget it could be worth trying 0.0001 for more epochs or a warm-up.

**How do you avoid overfit your model and underfit your model?**

To avoid overfitting, I used data augmentation (random 256 x 256 crops, flips and 90° rotations), so the model rarely sees the exact same input twice even though there are only 64 training images, and I kept the weights from the epoch with the best validation Dice, which works like early stopping. I also checked the gap between validation and test Dice, which stayed within about 0.01 for every model, and the validation curves never turned back down. To avoid underfitting, I trained for 40 epochs with a learning rate that was large enough (0.001) to converge, and used BatchNorm, which was the biggest fix for underfitting in my results: the models without it stayed at a training Dice of about 0.68–0.71. Going from 2 to 4 blocks also gave the model a larger receptive field, so it can use more context around each pixel, which helped a little. The models still miss many of the thinnest capillaries (see Step 6), so they are slightly underfit on those, and training longer on a GPU could improve that.

# Step 6: Model Demo

**A. Show 4 test images with label and models prediction**

The following figure shows 4 of the test images (Id 0, 5, 10 and 15), their labels, and the predicted masks from the U-Net with 2, 3 and 4 blocks (all with BatchNorm, LR 0.001), along with the Dice score for each prediction:

![](demo_predictions.png){width=6.5in}

All three models find the main vessels and most of the branches, and their predictions look very similar, which matches how close their Dice scores are. The difference is mostly in the thinnest capillaries, which all of the models miss or break into pieces, especially in test image 5 (Dice 0.7837 to 0.7922), where the label has many thin vessels near the center. The 4-block model has the best Dice on all four of these images, but only by up to about 0.01.

Here are each model's performance plots (training and validation BCE + Dice loss on top, Dice on the bottom; solid lines are with BatchNorm and dashed lines are without):

![](unet_curves.png){width=6.5in}

The training Dice is lower than the validation Dice for every model because training is scored on augmented random crops, many of which are mostly background, while validation uses the full images, so it does not mean the model is doing better on unseen data.

Here are the validation loss and Dice of the 4-block U-Net with each learning rate:

![](lr_curves.png){width=6.5in}

Screenshots of each model's training and testing iterations are in the `screenshots/` folder.

# AI Usage and Reflection

<https://claude.ai/share/95808766-4360-485d-b3af-d603348dbe99>

After finishing the assignment, I used Claude to check my understanding of the U-Net and my results by asking how U-Net works, how a 512 x 512 image flows through a 4-block U-Net with the tensor shape at each step, how Dice and IoU are related, and why my training Dice was lower than my validation Dice. The explanation of the skip connections helped the most: the encoder gives up "where" information to learn "what" is in the image, and the skip connections bring the high-resolution "where" back to the decoder, which is why my models could still find vessels only a few pixels wide. The Dice and IoU answer also checked out against my own numbers, as the formula IoU = Dice / (2 − Dice) turns my test Dice of 0.8039 into 0.6721, which is almost exactly my measured IoU of 0.6723, so the two metrics are not really separate evidence. The answer about training Dice explained my curves, since my training Dice was measured on augmented random crops, many of them mostly background, with BatchNorm in training mode and averaged over the whole epoch, while validation used full images at the end of each epoch.

The main weakness of the answers was that they were general and not about my model. The tensor shape walkthrough assumed 64 starting channels and about 31M parameters, while my U-Net starts at 16 channels, so its 4-block version goes 16 x 512 x 512 down to a 256 x 32 x 32 bottleneck and has 1,942,577 parameters. I had to translate the shapes to my own code to check them. Similarly, one of the reasons it gave for a lower training Dice was dropout, which my model does not use, so not every reason applied to me. It is worth mentioning that it also suggested a useful check I did not do: running my validation code on the training images, without augmentation and with the model in eval mode, to confirm that the gap comes from how the training Dice is measured and not from the data. In the end, the answers were accurate, but I had to compare them against my own code and numbers to know which parts applied to my model.
