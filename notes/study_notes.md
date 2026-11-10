# CS5173/6073 Deep Learning — Study Notes (from lecture slides)

Source: `lectures.zip` holds 19 lecture PDFs plus `Notation.pdf`, which is the Goodfellow *Deep Learning* notation page.
Missing from the zip: Lecture 1. The zip also has only one version of some lectures (13(2), 15.1, 17.2, 20.1).
The course leans heavily on Goodfellow et al., *Deep Learning*, d2l.ai, Colah's blog (for LSTM), and Stanford CS231n-style CNN slides.
Homework 1 was due Sep 20. Homework slides show both Keras (`model.fit`) and PyTorch (L8 ConvNet); HW1 and HW2 were done in PyTorch on Kaggle. The course ends with a final project and presentations in late Nov/Dec.

---

## L2 — Intro to Deep Learning (terminology)
- AI (1956) ⊃ ML ⊃ ANN ⊃ Deep Learning ("deep" = many layers).
- ML algorithms listed: decision trees, SVM, regression, Bayesian nets, Gaussian processes, linear regression, KNN, K-means, ANN.
- **Learning types**
  - **Supervised:** labelled data (x, y). Two kinds:
    - **Classification:** finite labels.
    - **Regression:** real-valued target (stock price, temperature).
  - **Unsupervised:** find structure in data. Examples: clustering, dimensionality reduction, autoencoders, deep belief networks.
  - **Semi-supervised:** a small labelled set plus a large unlabelled set. Also called weakly supervised. Example: GNNs.
  - **Reinforcement learning:** an agent acts to maximize reward.
    - **Policy:** P(action | state).
    - **Value function:** expected return from a state when following a given policy.
    - Exploration vs exploitation trade-off.
- **Supervised model:** y = g(x; W). Learning means adjusting W to reduce the gap between the model's output and the target.
- **Approximation vs estimation error:** a larger hypothesis class gives lower approximation error but higher estimation error.
- **Bias–variance:**
  - Bias: the model oversimplifies and underfits. It is the gap between the average prediction and the true value.
  - Variance: the model fails to generalize and overfits. It is the variability of predictions for a given point.
- **ERM (empirical risk minimization):** R(g) = E[L(g(x), y)], and g* = argmin_{g∈G} R(g). Samples are assumed i.i.d., so the expected empirical error equals the generalization error.
- **SRM (structural risk minimization):** minimize E_train + β·H(W), where H is a regularizer. This trades complexity against fit.
- **Validation:**
  - Methods: residual diagnostics and cross-validation.
  - Cross-validation types: leave-p-out, leave-one-out, k-fold, holdout, repeated random sub-sampling.
  - Train set → learn parameters. Validation set → tune hyperparameters. Test set → final evaluation.
- **Components of an ML model:**
  - Data: sample complexity, distribution, noise.
  - Model: features, hypothesis class.
  - Objective: loss, uncertainty.
  - Optimization: algorithm, implementation.
  - Model selection: hyperparameters, bias–variance, metric.
  - Worked example (cat vs dog): CNN model, cross-entropy loss, SGD with backprop, AUC/ROC and confusion matrix.

## L3 — Math review
- **Matrix product:** C_ij = Σ_k A_ik B_kj.
- **Hadamard product:** A⊙B (element-wise).
- **Dot product:** xᵀy = yᵀx.
- **Properties:**
  - A(B+C) = AB + AC. (The slide has a typo and writes "BC".)
  - A(BC) = (AB)C.
  - (AB)ᵀ = BᵀAᵀ.
- **Lp norm:** ‖x‖_p = (Σ|x_i|^p)^{1/p} for p ≥ 1.
  - L2 is the Euclidean distance from the origin.
  - Squared L2 = xᵀx.
  - L1 is used when the difference between zero and nonzero elements matters.
- **Probability**
  - Sources of uncertainty: inherent stochasticity, incomplete observability, incomplete modeling.
  - Random variables can be discrete or continuous.
  - Distributions: PMF for discrete variables, PDF for continuous ones. A joint distribution covers several variables at once.
  - **Marginal:** P(x) = Σ_y P(x, y) = Σ_y P(x|y)P(y).
  - **Joint:** P(x, y) = P(x)P(y|x), which reduces to P(x)P(y) when x and y are independent.
  - **Conditional:** P(x|y) = P(x, y)/P(y), defined only when P(y) > 0. (The slide has a typo with /P(x).)
  - **Chain rule:** P(x₁…x_n) = P(x₁) Π_{i=2}^n P(x_i | x₁…x_{i−1}).
    - Example: P(a,b,c) = P(a|b,c) P(b|c) P(c).
  - **Common distributions:** Bernoulli, Multinoulli, Gaussian, Exponential/Laplace, Dirac/empirical, mixtures.

## L4 — Linear regression
- **Example:** predict house price from area and age, using ŷ = w_area·area + w_age·age + b.
  - This is an affine transform: a linear weighted sum plus a translation by the bias.
- **Assumptions:**
  - The relation between features and target is approximately linear.
  - Noise is independent of the predictors.
- **Vector form:** ŷ = Xw + b. The loss function measures the fit, and gradient descent improves it.
- **Gradient descent variants:** full-batch GD, SGD (one sample at a time), mini-batch SGD.
- **Mini-batch SGD update for squared loss:**
  - w ← w − (η/|B|) Σ_{i∈B} x⁽ⁱ⁾(wᵀx⁽ⁱ⁾ + b − y⁽ⁱ⁾)
  - b ← b − (η/|B|) Σ_{i∈B} (wᵀx⁽ⁱ⁾ + b − y⁽ⁱ⁾)
- The learning rate η and batch size |B| are hyperparameters.

## L5 — Deep feedforward networks (the slide title says "Lecture 4")
- **Purpose:** an MLP approximates a target function f*. It defines y = f(x; θ) and learns θ. Hidden layers learn new abstract representations when x→y is not linear.
- **Feedforward:**
  - There is no feedback. Information flows through the network and is never fed back into it.
  - The network is a composition of functions arranged as a DAG.
  - Hidden layers overcome the limits of linear models: L−1 layers produce representations, then the output layer.
- **Activations:**
  - ReLU = max(x, 0).
  - Sigmoid = 1/(1+e^{−x}).
  - Tanh = (1 − e^{−2x})/(1 + e^{−2x}).
  - Softmax_i = e^{x_i}/Σ_j e^{x_j}.
- **Forward propagation:** compute and store the intermediate variables.
- **Backpropagation:** compute gradients by traversing the network in reverse, using the stored partial derivatives.
- **Exercise:** a 3-input → 2-hidden → 1-output network with given weights is used for hand computation. Inputs are 0.1, 0.2 and 0.3; hidden→output weights are 0.2 and 0.1.

## L6 — Backpropagation & Regularization
- **Backprop:** the gradient needed is ∇_θ J(θ), computed with the chain rule.
  - ∂E/∂W^l = (δ^{l+1})ᵀ·W^{l+1} ⊙ ∂A^l/∂H^l ⊙ X^{l−1}
  - δ^L = ∂E/∂A^L ⊙ ∂A^L/∂H^L
- **Regularization:** strategies that reduce test error, possibly at the cost of higher training error.
  - **Parameter norm penalties:**
    - L2 (weight decay): L_new = L + λwᵀw.
    - L1: L + λ‖w‖₁. It drives weights to exactly zero, so it acts as feature selection.
  - **Data augmentation:** transform x to create new (x, y) pairs, especially for images. Injecting noise into the input also helps.
  - **Noise robustness:** add noise to hidden units (dropout), to the weights (used in RNNs to reflect model uncertainty), or to the labels.
  - **Early stopping:** keep the model with the best validation error. The validation loss curve is U-shaped.
  - **Dropout:** zero out hidden units with probability p.

## L7 — Optimization
- Training can take days to months.
- **Challenges:**
  - Local minima.
  - Vanishing gradients, the "most insidious" problem. The sigmoid derivative is at most 0.25.
  - Saddle points, where all gradients vanish without a minimum. They are one reason gradients vanish.
  - Is the optimization even aligned with the model's goal?
- **Learning rate on f(x) = x²:**
  - η = 0.2 converges well.
  - η = 0.05 is slow.
  - η = 1.1 diverges and oscillates.
- **Momentum:** like a ball rolling downhill. It accelerates learning, damps oscillation from noisy gradients, and can escape local minima and plateaus.
- **AdaGrad:** a per-dimension learning rate scaled by the accumulated squared gradients.
  - Advantage: no manual learning-rate tuning.
  - Disadvantage: the accumulation keeps growing, so the learning rate shrinks toward zero.
- **RMSProp:** uses an exponential moving average of squared gradients instead of a sum. The slides say it is "not good for non-convex problems" and that it "snuggles into the global minimum quickly".
- **Adam:** adaptive moment estimation. It keeps exponentially weighted moving averages of both the first moment (momentum) and the second moment of the gradient.
- **Final project advice:**
  - Use Google Scholar and good review papers.
  - Read papers by section: intro, related work, method, experiments, results, discussion.

## L8 — CNN basics
- **Tasks:** classification, detection, segmentation (including medical), 3D point clouds, face landmarks, pose.
- **Images as data:**
  - An image is an H×W grid of pixels; a colour image is H×W×3.
  - MNIST images are 28×28.
- **Convolution:** s(t) = (x*w)(t) = Σ_a x(a)w(t−a). In 2D: Σ Σ f[n₁,n₂]·g[x−n₁, y−n₂].
- **Motivation (three ideas):**
  - Sparse interactions.
  - Parameter sharing.
  - Translation equivariance.
- **Conv layer:**
  - Example: a 32×32×3 image and a 5×5×3 filter give a 28×28×1 map. Each output value is a 75-dimensional dot product plus a bias (x·W + b).
  - K filters give K stacked maps. With 6 filters the output is 28×28×6, i.e. 28·28·6 "neurons".
- **Output size:**
  - (N − F)/S + 1 without padding.
  - (N − F + 2P)/S + 1 with padding P.
  - Padding P = (F−1)/2 with stride 1 keeps the size the same.
  - Example: a 7×7 input with a 3×3 filter gives 5×5 at S=1 and 3×3 at S=2. S=3 doesn't fit.
- **Parameter count:** (F·F·C_in + 1)·K.
  - Example: 32×32×3 input, 10 filters of 5×5, S=1, P=2 → output 32×32×10, with (75+1)·10 = 760 parameters.
- **Homework ConvNet in PyTorch:**
  - Layers: Conv2d(1,32,3,1) → ReLU → Conv2d(32,64,3,1) → ReLU → max_pool2d(2) → Dropout(0.25) → flatten → Linear(9216,128) → ReLU → Dropout(0.5) → Linear(128,10) → log_softmax.
  - Training: nll_loss, zero_grad/backward/step.
  - API: `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros')`.
- **Visualization:** early layers learn edge/Gabor-like filters, and deeper layers learn more abstract features.

## L9 — Pooling, normalization, classic architectures
- **Pooling:**
  - Consolidates nearby features and shrinks the map. It operates on each channel independently.
  - Output size: W₂ = (W₁ − F)/S + 1 and D₂ = D₁. There are no parameters.
  - Common settings: F=2, S=2 or F=3, S=2.
- **Fully connected layer:** used at the end for class scores.
- **Matrix implementation:** convolution can be done as a matrix product (im2col).
- **Normalization types (on an N×C×H×W tensor):**
  - Batch norm normalizes over (N, H, W) for each C.
  - Layer norm normalizes over (C, H, W) for each N.
  - Instance norm normalizes over (H, W) for each (N, C).
  - Group norm normalizes over groups of C plus H, W.
- **LeNet-5 (LeCun 1998), 32×32 input:**
  - C1: 5×5 conv with 6 filters → 28×28×6. Params (25+1)·6 = 156; connections 122,304.
  - S2: 2×2 subsample, S=2 → 14×14×6. 12 params; 5,880 connections.
  - C3: 16 filters, partially connected → 10×10×16. 1,516 params; 151,600 connections.
  - S4: → 5×5×16. 32 params; 2,000 connections.
  - C5: 120 filters of 5×5×16 → 1×1×120. 120·(400+1) = 48,120 params.
  - F6: 84 units, 84·121 = 10,164 params. The output layer has 10 units.
- **AlexNet (Krizhevsky 2012, won ILSVRC 2012, trained on GTX 580 GPUs), 224×224×3 (really 227) input:**
  - L1: 96 filters of 11×11, S=4, P=0 → 55×55×96, ~35K params. Followed by response normalization, overlapping max-pool (3×3, S=2) and ReLU.
  - L2: 256 filters of 5×5×48, P=1 (sic).
  - L3: 384 filters of 3×3×256.
  - L4: 384 filters of 3×3×192.
  - L5: 256 filters of 3×3×192, then max-pool.
  - FC6 and FC7 have 4096 units each; FC8 has 1000.
- **VGG (Simonyan & Zisserman 2014):**
  - Only 3×3 convs with S=P=1 and 2×2 max-pool with S=2.
  - "Keep it deep, keep it simple." Comes in 11–19 layers (VGG16/19).
- **GoogLeNet / Inception:**
  - The Inception module runs 1×1, 3×3, 5×5 convs and 3×3 max-pool in parallel and concatenates them. 1×1 convs reduce dimensions.
  - 9 Inception modules, 22 layers (the slide says 19).
  - 12× fewer parameters than AlexNet. Multi-crop testing.
- **ResNet:**
  - Residual block: F(x) + x, with an identity shortcut.
  - 152 layers. A 1202-layer net did worse because of overfitting.
  - Training recipe: batch norm after every conv, Xavier/2 init, SGD + momentum, learning rate 0.1 divided by 10 on plateau, batch size 256, weight decay 1e-5, no dropout.
- **DenseNet:**
  - Each layer connects to all later layers within a dense block. Pooling between blocks.
  - Best paper at CVPR 2017. Matches ResNet accuracy with fewer parameters.
- **Xception and MobileNet:** depthwise separable convolution.
  - A per-channel (depthwise) conv, then a 1×1 pointwise conv.
  - Far fewer parameters at similar accuracy.
  - The MobileNetV2 block goes expand (×6) → depthwise → project, with a residual connection.

## L10 — CNN applications: detection & segmentation
- **Bounding box:** stored as (x1, y1, x2, y2) or (cx, cy, h, w), together with a class and a confidence.
- **Datasets:** PASCAL VOC (20 classes, 11,530 images, 27,450 objects), MS COCO, CMU Panoptic for pose (OpenPose).
- **Metrics:**
  - TP = a correct detection (IoU ≥ threshold).
  - FP = a wrong detection or IoU below threshold.
  - FN = a missed ground truth.
  - Precision = TP/(TP+FP). Recall = TP/(TP+FN).
  - IoU = overlap / union.
  - PR curve. AP = ∫₀¹ p(r) dr. mAP = (1/k) Σ AP_i over the classes.
- **NMS:** keep the highest-scoring box and suppress overlapping boxes.
- **Two-stage detectors:**
  - **R-CNN (Girshick 2014):**
    - Selective search gives about 2k region proposals. Each is warped (which distorts it), passed through a CNN, and classified with an SVM.
    - One CNN pass per region, so it is slow.
  - **SPPNet (He 2015):**
    - Runs the CNN once per image.
    - Spatial pyramid pooling (4×4 + 2×2 + 1×1 bins = 21×256) gives a fixed-length vector for any input size.
    - About 100× faster than R-CNN.
  - **Fast R-CNN (2015):** RoI pooling, then FC layers to a softmax classifier and a bbox regressor. Trained end-to-end with a multi-task loss.
  - **Faster R-CNN (Ren, He, Girshick, Sun 2016):**
    - Fast R-CNN plus a Region Proposal Network (RPN) that slides over the feature map with 9 anchor boxes per location. The RPN outputs 2k scores and 4k coordinates.
    - Loss: (1/N_cls)ΣL_cls + λ(1/N_reg)Σ p*·L_reg.
- **One-stage detector: YOLO (Redmon 2016):**
  - An S×S grid where each cell predicts B boxes (x, y, w, h, confidence) and C class probabilities, giving an S×S×(B·5+C) output.
  - Confidence = Pr(obj)·IoU.
  - Loss terms: coordinate loss using √w and √h, objectness loss for boxes with and without objects (λ_coord = 5, λ_noobj = 0.5), and class loss.
  - Post-processing: threshold, then NMS.
  - Limitations: small or close objects in the same cell, and unusual aspect ratios.
  - Speed vs mAP on VOC2007: R-CNN 66%/0.02 fps, Fast 70%/0.5 fps, Faster 73%/7 fps, YOLO 63%/45 fps, SSD300 77%/46 fps, SSD512 80%/19 fps.
- **Segmentation:**
  - Semantic segmentation labels every pixel with a class. Instance segmentation separates the individual objects.
  - **Mask R-CNN:** Faster R-CNN plus a mask branch, with RoIPool replaced by RoIAlign (bilinear sampling, no quantization). It also does pose estimation.
  - **U-Net:** an encoder–decoder with skip connections (copy and crop), 3×3 conv + ReLU, 2×2 max-pool, 2×2 up-conv, and a final 1×1 conv.

## L11 — Sequence modeling: RNN
- **Sequential data:** points depend on other points. Examples: time series, music, DNA, text, video.
- **Inputs:** one-hot word vectors.
- **RNN:** a distributed hidden state plus nonlinear dynamics. The update is:
  - a_t = b + W h_{t−1} + U x_t
  - h_t = tanh(a_t)
  - o_t = c + V h_t
  - ŷ_t = softmax(o_t)
- **Bidirectional RNN:** used for speech.
- **Types:**
  - One-to-many: image captioning.
  - Many-to-one: sentiment.
  - Many-to-many: translation, or per-frame video classification.
- **Backpropagation through time (BPTT):**
  - Unroll the network N steps into a feedforward net with shared weights.
  - The forward pass stacks the activations, and the backward pass computes the derivatives at each step.
  - The gradients for each shared weight are summed over time.
- **Gradient problems:** long chains of multiplications cause exploding or vanishing gradients.

## L12 — GRU & LSTM
- **Deep RNN:** stacked recurrent layers.
- **GRU:**
  - z_t = σ(W_z[h_{t−1}, x_t]) is the update gate.
  - r_t = σ(W_r[h_{t−1}, x_t]) is the reset gate.
  - h̃_t = tanh(W[r_t * h_{t−1}, x_t]).
  - h_t = (1 − z_t)*h_{t−1} + z_t*h̃_t.
  - It merges the forget and input gates into one update gate and merges the cell state with the hidden state. It is simpler than LSTM and slightly less accurate.
- **LSTM (Hochreiter & Schmidhuber 1997):** the cell state C is the key.
  - f_t = σ(W_f[h_{t−1}, x_t] + b_f) is the forget gate.
  - i_t = σ(W_i[·] + b_i) and C̃_t = tanh(W_C[·] + b_C).
  - C_t = f_t*C_{t−1} + i_t*C̃_t.
  - o_t = σ(W_o[·] + b_o) and h_t = o_t * tanh(C_t).
  - Variants: peephole connections (the gates also see C), and coupled gates (C_t = f*C + (1−f)*C̃).

## L13 — Practical methodology
- **Three steps:**
  1. Set the goal and metrics.
  2. Build a simple end-to-end system, using the state of the art from related papers.
  3. Make data-driven refinements.
- **Choosing metrics:**
  - Accuracy misleads on imbalanced data. Example: 1000 normal and 1 diseased case, where predicting "normal" gives 99.9% accuracy.
  - Hardware constraints matter too, e.g. a microcontroller with 258 KB flash and 64 KB SRAM.
- **Metrics by task:**
  - Classification: accuracy, precision, recall, F1, AUC.
  - Segmentation: IoU, pixel accuracy, Dice.
  - Detection: mAP, IoU.
  - Reconstruction: SSIM, SNR, MSE.
  - Language: perplexity, bits per character/word, WER, BLEU.
- **End-to-end:**
  - Pros: learns from the data with fewer hand-designed parts.
  - Cons: needs more data and may exclude useful hand-designed components.
- **Do you need a deep model?** With little structure and high noise, use LR, SVM, boosted trees or random forests. With complex structure, low noise and lots of data, go deep.
- **Data structure → model:**
  - No structure → FC.
  - Grid → CNN.
  - Sequence → RNN.
  - Spatial + temporal → CNN+RNN, or spatio-temporal convolution (WaveNet).
  - Graph → GNN.
- **Baselines:**
  - FC: 2–3 layer MLP, ReLU, batch norm, Adam, possibly dropout.
  - CNN: a pretrained ResNet, batch norm, Adam.
  - Sequence: LSTM, SGD, gradient clipping.
  - Graph: GNN with pooling.
- **Debugging:**
  - Underfitting: inspect the data, look for code bugs, tune the optimizer, increase capacity.
  - High test error: augmentation, dropout, more data, a bigger model with a regularizer.
- **More data?** Weigh test performance against the cost and decide how much to collect.
- **Hyperparameter → capacity increases when:**
  - Hidden units are increased.
  - The learning rate is tuned optimally.
  - The kernel size is increased.
  - Zero padding is increased.
  - Weight decay is decreased.
  - Dropout is decreased.
- **Automated tuning:** grid search, random search, model-based search.
  - Tuning tools: Ray Tune, Optuna, Hyperopt, scikit-optimize, Vizier, NNI, SageMaker, Azure ML.
  - Experiment tracking: Neptune, W&B, Comet, TensorBoard, HiPlot.
- **Initialization:**
  - Zero init. Random init (normal or uniform).
  - Xavier/Glorot uniform (for sigmoid/tanh): U[−x, x] with x = √(6/(fan_in+fan_out)).
  - Normalized Xavier: N(0, σ) with σ = √(2/(fan_in+fan_out)).
  - He uniform (for ReLU): U[±√(6/fan_in)].
  - He normal: σ = √(2/fan_in).

## L14 — Autoencoders
- **Structure:** an encoder f(w_f, x) → code x_f, then a decoder g(w_g, ·) → x̃.
  - Loss: min (1/n) Σ ½‖g(f(x)) − x‖².
  - Uses: compression, denoising, sparse representations, generation.
- **Avoiding the trivial identity:**
  - Undercomplete: dim(code) < dim(x), or f and g have low capacity. Linear autoencoders are related to PCA.
  - Overcomplete: dim(code) > dim(x), and it must be regularized.
- **Regularized autoencoders:**
  - **Sparse:**
    - Option 1: a k-sparse code that keeps only the top-k |activations|.
    - Option 2: add λ·L_sparsity to the loss.
    - Application: ASD-SAENet (autism detection from fMRI).
  - **Denoising:**
    - Corrupt x̃ ~ p(x̃|x), reconstruct x̂ from x̃, and compare x̂ with the clean x.
    - Uses: image denoising and anomaly detection (high reconstruction error = anomaly).
  - **Dropout on the hidden layer.**
  - **Contractive:** add λ‖∂f(x)/∂x‖²_F, the Frobenius norm of the encoder's Jacobian. This makes the code robust to small changes in the input.
- **VAE:** a variational Bayesian method. The latent is a distribution, not a fixed vector.
- **Applications:** dimensionality reduction (t-SNE-like visualization), image/audio compression, drug discovery (generating peptide analogs; the instructor's own BIBM 2024 paper), machine translation.

## L15 — Representation learning / transfer
- **Representation learning:** a good representation makes the downstream task easier. For example, information from unsupervised learning can be reused for a supervised task.
- **Unsupervised pretraining (greedy layer-wise):**
  - Acts as a regularizing initialization: it lands in a region of function space that supervised training alone can't reach, which reduces overfitting.
  - Learning about the input distribution helps learn the mapping. Example: reconstructing wheels and lights helps classify cars.
  - Cons: no clear knob for regularization strength, and two training phases with separate hyperparameters.
  - It is no longer popular; supervised pretraining and transfer learning have replaced it.
- **One-shot learning:**
  - Generalize from very few labels.
  - Methods: Siamese networks, matching networks, prototypical networks, memory-augmented networks, fine-tuning. FaceNet is an example.
- **Siamese losses:**
  - **Contrastive loss:** pulls similar pairs together and pushes dissimilar pairs apart, beyond a margin.
  - **Triplet loss:** (anchor, positive, negative), with max(d(a,p) − d(a,n) + margin, 0).
- **Transfer learning (Pan & Yang 2009 survey):**
  - Pretrain model C on dataset D.
  - Initialize the new model with C's weights.
  - Fine-tune on the new dataset N.
- **Domain adaptation:**
  - Source domain = labelled; target domain = a similar but different task. The difference between them is called domain shift.
  - Model φ = f∘g. Assume a shared g and minimize the classification loss L_c plus an alignment loss d(p(g(X_s)), p(g(X_t))). This aligns the feature distributions.
  - **MMD:** MMD² = sup|E f(X_s) − E f(X_t)|². It is estimated with a Gaussian kernel k = exp(−‖X_s − X_t‖²/2σ²) over the batch (Motiian 2017, unified supervised DA).

## L16 — Deep generative models; VAE
- **Goal:** learn p_model(x) ≈ p_data(x).
  - Explicit density: define p_model and solve for it.
  - Implicit density: only sample from it (GANs).
- **PixelRNN/PixelCNN (van den Oord 2016):**
  - Explicit, tractable density: p(x) = Π p(x_i | x_<i). Trained by maximizing likelihood.
  - PixelRNN uses an LSTM over pixels and is slow.
  - PixelCNN uses a masked kernel ([1 1 1; 1 0 0; 0 0 0]). It trains faster but still generates sequentially and slowly.
- **VAE:**
  - p_θ(x) = ∫ p_θ(z) p_θ(x|z) dz, which is intractable. So is the posterior p_θ(z|x).
  - Fix: an encoder q_φ(z|x) approximates the posterior.
  - The prior p(z) is Gaussian, and the decoder p_θ(x|z) is a neural network. Both encoder and decoder output a mean and covariance.
  - log p_θ(x) = E_z[log p_θ(x|z)] − D_KL(q_φ(z|x) ‖ p(z)) + D_KL(q_φ(z|x) ‖ p_θ(z|x)).
    - The first term is the reconstruction term, estimated by sampling.
    - The second term has a closed form for Gaussians.
    - The third term is ≥ 0 and intractable.
  - **ELBO** L(x, θ, φ) = reconstruction − KL ≤ log p(x). Train with θ*, φ* = argmax Σ L.
  - Sampling uses the reparameterization z = μ + σ·ε.
  - After training, an autoencoder's encoder can initialize a supervised model.

## L17 — GANs
- **Motivating examples:** thispersondoesnotexist, deepfakes, video generation, text-to-image, face aging, inpainting, 3D generation, TTS (HeyGen).
- **Goodfellow 2014:**
  - An implicit model with no explicit density, using a game-theoretic two-player setup.
  - Sample z from simple noise, and the generator G maps z → x.
- **Objective:** min_{θ_g} max_{θ_d} E_{x~p_data}[log D(x)] + E_{z~p(z)}[log(1 − D(G(z)))]. D outputs 1 for real and 0 for fake.
  - D maximizes, pushing D(x)→1 and D(G(z))→0.
  - G minimizes, pushing D(G(z))→1.
  - The slide swaps the θ labels, but the meaning is clear.
- **Training alternates:**
  - Gradient ascent on D.
  - Gradient descent on G with min log(1 − D(G(z))).
  - In practice G instead maximizes log D(G(z)) (the non-saturating loss), because log(1 − D) has weak gradients early on, when D easily rejects the samples. In words: "maximize likelihood of discriminator being wrong."
- **GAN Zoo:** a list of GAN variants on GitHub.

## L18 — Diffusion
- **Comparison:** VAE maximizes an ELBO, a GAN plays a minimax game, and diffusion adds Gaussian noise gradually and then reverses it.
- **History:**
  - Sohl-Dickstein 2015 introduced diffusion via nonequilibrium thermodynamics.
  - DDPM (Ho, Jain, Abbeel 2020) popularized it.
- **Components:** forward (noising) process, reverse (denoising) process, sampling. Families: DDPM, noise-conditioned score networks, SDEs.
- **Forward process:**
  - q(x_t | x_{t−1}) = N(x_t; √(1−β_t)·x_{t−1}, β_t·I). It is a Markov chain over T steps.
  - β_t follows a schedule between β_min and β_max.
  - Closed form: q(x_t | x_0) = N(√ᾱ_t·x_0, (1−ᾱ_t)I), with α_t = 1 − β_t and ᾱ_t = Πα_s.
- **Reverse process:**
  - Start from x_T ~ N(0, I). A network ε_θ predicts the noise.
  - p_θ(x_{t−1} | x_t) = N(μ_θ(x_t, t), Σ_θ(x_t, t)).
  - Sampling step: x_{t−1} = (1/√α_t)·(x_t − ((1−α_t)/√(1−ᾱ_t))·ε_θ(x_t, t)) + σ_t z, with σ_t² = β_t.
- **Loss:**
  - E[−log p_θ(x_0)] ≤ ELBO = L_T + Σ L_{t−1} + L_0.
  - L_T = KL(q(x_T|x_0) ‖ p(x_T)).
  - L_{t−1} = KL(q(x_{t−1}|x_t, x_0) ‖ p_θ(x_{t−1}|x_t)).
  - L_0 = −log p_θ(x_0|x_1).
  - In practice this simplifies to ‖ε − ε_θ(x_t, t)‖².
- **Versus GANs:** more stable training. A GAN generates in one step; diffusion uses many steps with a single model, and the dimensions stay the same throughout.
- **Well-known models:** DALL·E 2, Imagen, Stable Diffusion, and others.

## L19 — Attention & Transformer
- **Seq2seq encoder–decoder:** the fixed context vector is a bottleneck.
- **Attention (Bahdanau, "jointly learning to align and translate"):**
  - Score each encoder state s_i against the decoder state h_t.
  - Softmax the scores into weights, then take the weighted sum of the encoder states.
  - Score functions: dot product, bilinear sᵀWh, or an MLP.
- **Transformer ("Attention is all you need", Google, June 12 2017):**
  - Self-attention: Attention(Q, K, V) = softmax(QKᵀ/√d_k)·V, with Q = W_q X, K = W_k X, V = W_v X.
    - Query: seeks information.
    - Key: responds to a query.
    - Value: forms the output.
  - Multi-head: Concat(head_1…head_m)·W_O, where head_i = Attention(QW_Q^i, KW_K^i, VW_V^i). Each head focuses on a different relation.
  - Positional encoding (added to the token embedding):
    - PE(pos, 2i) = sin(pos / N^{2i/d}).
    - PE(pos, 2i+1) = cos(pos / N^{2i/d}).
    - N = 10000.
  - Blocks: Add & Norm (residual + LayerNorm) and feed-forward layers. The decoder uses masked self-attention over future tokens plus cross-attention, then linear + softmax.
- **Vision Transformer (ViT):** image patches are treated as tokens.

## L20 — Graph Neural Networks
- **Graph** G = (V, E, X_v):
  - n nodes, with an adjacency matrix A ∈ ℝ^{n×n}. Edges can be weighted or unweighted.
  - Node features X ∈ ℝ^{n×d}.
  - Examples: molecules and proteins (atoms = nodes, bonds = edges), gene–gene interactions, social networks.
- **Tasks:** graph-level (one label per graph), node-level, and edge-level (link prediction / structure).
- **Other uses:** representation learning (OhmNet + t-SNE) and anomaly detection (abnormal user, relation or group).
- **GNN architecture:**
  - Permutation-equivariant message-passing layers.
  - Local pooling, which coarsens the graph.
  - Global pooling, a readout to a fixed size.
  - Pipeline: Gconv → pool → Gconv → readout → MLP → softmax.
- **GCN (Kipf & Welling 2017):** G^l = σ(D^{−½} Â D^{−½} G^{l−1} W^{l−1}), where Â = A + I.
- **GAT (Veličković 2018):**
  - e_ij = a([W h_i ‖ W h_j]).
  - α_ij = softmax_j(LeakyReLU(e_ij)) over the neighbours N_i.
  - h'_i = σ(Σ_j α_ij W h_j).
  - Multi-head: concatenate over K heads.
- **Local pooling:**
  - Top-K pooling projects scores, keeps the top-k nodes, and gates them with a sigmoid.
  - Self-attention pooling (SAGPool) computes T = σ(D^{−½}ÂD^{−½} G W_s), then keeps the top nodes by indexing X and A.
- **Global pooling:** R = (1/N)Σ X_i ‖ max_i X_i, i.e. GAP concatenated with GMP. Readouts from each layer are summed, then fed to an FC layer.

---
### Course schedule (from slides)
- **Late semester (one version):**
  - Nov 4/6: Graph.
  - Nov 8: GenAI.
  - Nov 13: guest lecture.
  - Nov 15: GAN.
  - Nov 18: Diffusion.
  - Nov 20: Transformer.
  - Nov 22: federated learning.
  - Nov 25: trustworthy AI.
  - Nov 27: Deep Q-learning.
  - Dec 2/4/6: project presentations.
- **The L19 version:** GNN on 11/6, a guest lecture on optimization and RL on 11/8, then project presentations on 11/20–12/1.
- **Not yet in the provided slides:** federated learning, trustworthy AI, Deep Q-learning, guest lectures.
