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

![](figs/data_examples.png){width=6in}

**How many percent of data will you use for training, validation, and testing?**

Of the 100 data samples, 64% (64 images) will be used for training, 16% (16 images) will be used for validation, and the remaining 20% (the 20 provided test images) will be used for testing. I split the 80 labelled training images 80/20 into training and validation with `random_state=67`, and used the provided test set as the test set, so that every model is compared on the same test images, as the hint says. The validation set was used to pick the best epoch and the best model, to keep the test set unbiased.

**What kind of data pre-processing will you use for your training dataset?**

I converted the masks to binary by thresholding at 127 (above is vessel), since the given masks are anti-aliased grayscale. The images were scaled to 0–1 and then standardized per RGB channel with the mean and standard deviation of the training split only, to prevent leakage from the validation and test sets. For data augmentation, every training step takes random 256 x 256 crops from the 512 x 512 training images (2 crops per image per epoch) with random horizontal and vertical flips and random 90° rotations. Flipping and rotating are fine here, unlike for digits in HW2, because blood vessels do not have a fixed orientation, and cropping gives the model many different patches out of only 64 training images while also making training faster on my hardware. Because the U-Net is fully convolutional, validation and testing are done on the full 512 x 512 images without cropping. I did not resize the images, because the thinnest vessels are only one or two pixels wide and would disappear when downscaling.

# Step 2: Model

STEP2_PLACEHOLDER

# Step 3: Objective

I trained every model with the sum of binary cross-entropy (BCE) and Dice loss, `loss = BCE(logits, mask) + (1 − soft Dice)`. BCE is the standard per-pixel loss for a binary task and gives smooth, stable gradients, but by itself it is dominated by the background, since about 91% of the pixels are background. The Dice loss uses the predicted probabilities directly, and since it measures overlap with the vessel pixels, the imbalance does not matter to it, and it directly optimizes the metric used by the Kaggle leaderboard. Combining them gave the stable start of BCE with the vessel focus of Dice. The model outputs one logit per pixel, and at evaluation time a sigmoid probability above 0.5 is counted as a vessel.

# Step 4: Optimization

I used the Adam optimizer with a learning rate of 0.001, a batch size of 8 crops, and a cosine annealing schedule that lowers the learning rate smoothly to almost 0 over the 40 epochs.

Adam keeps a running average of each weight's gradients (like momentum) and of their squared size, and uses it to give each weight its own step size. I chose it because it works well with the default learning rate of 0.001 without much tuning, and with only 8 training runs possible on my CPU I could not afford a big search over SGD learning rates and momentum like in HW2. The cosine schedule lets the model take bigger steps at the start and then fine-tune with small steps at the end, which made the validation Dice settle instead of bouncing around in the last epochs. For each run I kept the weights from the epoch with the best validation Dice.

# Step 5: Model Selection

STEP5_PLACEHOLDER

# Step 6: Model Demo

STEP6_PLACEHOLDER

# AI Usage and Reflection

<https://claude.ai/share/...>

<!-- Write this yourself: what you used Claude for, what you checked, and anything it got wrong.
One real example from this session: its first draft of the submission encoder used column-major RLE,
and only after you uploaded make_submission.py did it switch to the official row-major (C order) encoding.
The prompts themselves are in ChuKevin_HW3Prompts.docx. -->
