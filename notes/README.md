# Lecture notes index

One file per Lecture, written from the slide PDFs in `lectures/` (rendered page by page, since many decks are
image-only). Each file follows the course's own framing and notation, cites slide pages as (p. N), records slide typos
under **Slide typos and gotchas**, and keeps anything not on the slides under **Beyond the slides**.

**How to use**: scan the Keywords and Use-when columns for the task's terms, open only the 1–3 matching files, and
answer in the course's framing and notation (`notation.md`). When nothing matches, skip the notes. When a new Lecture
PDF is added, write its file in the same format (any existing file is the model) and add its row here.

| Lecture | Title | Keywords | Use when |
|---|---|---|---|
| [L02](L02-intro-to-deep-learning.md) | Introduction to Deep Learning | AI/ML/DL, learning types, approximation/estimation error, bias-variance, ERM, SRM, cross-validation, train/val/test, ML pipeline | defining learning types and risk terms, ERM vs SRM, choosing a validation scheme, structuring a project write-up |
| [L03](L03-math-review.md) | Math Review | matrix product, Hadamard, dot product, Lp/L2 norm, random variables, PMF/PDF, joint/marginal/conditional, chain rule, distributions | checking matrix, norm and probability identities in course notation |
| [L04](L04-linear-regression.md) | Linear Regression | affine model, ŷ=Xw+b, squared loss, full-batch vs SGD vs minibatch, η, batch size | writing the linear model or minibatch SGD update, deriving squared-loss gradients |
| [L05](L05-deep-feedforward-networks.md) | Deep Feedforward Network | MLP, f(x;θ), DAG, hidden layers, ReLU/sigmoid/tanh/softmax, forward propagation, backpropagation, 3-2-1 exercise net | stating the MLP setup, activation formulas, forward vs backward pass, the small worked network |
| [L06](L06-backprop-regularization.md) | Backpropagation and Regularization for Deep Learning | backprop, chain rule, δ^L, Hadamard, weight decay, L1/L2, augmentation, noise, early stopping, dropout | deriving gradients by hand in course notation (H/A/δ), choosing or explaining regularizers |
| [L07](L07-optimization.md) | Optimization | gradient descent, learning rate cases, local minima, saddle points, vanishing gradient, momentum, AdaGrad, RMSProp, Adam, NaN loss, project literature review | choosing an optimizer or learning rate, diagnosing NaN or plateaued training curves, starting the project literature search |
| [L08](L08-cnn-basics.md) | Deep Convolutional Neural Network | convolution, filter, feature map, sparse interactions, parameter sharing, equivariance, stride, padding, (N-F)/S+1, nn.Conv2d, PyTorch MNIST Net | conv output sizes and parameter counts, the PyTorch homework ConvNet and its train/test loops |
| [L09](L09-pooling-normalization-cnn-architectures.md) | Deep Convolutional Neural Network - normalization, pooling layer | pooling output size, im2col, BN/LN/IN/GN, LeNet/AlexNet/VGG/GoogLeNet/ResNet/DenseNet/Xception/MobileNet, param counts | conv/pool size and parameter counting, choosing normalization or a CNN backbone |
| [L10](L10-object-detection-segmentation.md) | CNN application | IoU, precision/recall, AP/mAP, NMS, R-CNN/SPP/Fast/Faster R-CNN, RPN anchors, YOLO loss, Mask R-CNN, RoIAlign, U-Net | detection metrics and NMS, detector and segmentation architectures, nuScenes mAP/NDS evaluation |
| [L11](L11-rnn-bptt.md) | Sequence modeling (Object: recurrent neural network) | RNN, one-hot, BPTT, bidirectional RNN, RNN types, vanishing/exploding gradients, GRU | writing RNN forward equations, explaining BPTT or vanishing gradients, choosing an RNN input/output configuration |
| [L12](L12-gru-lstm.md) | Sequence modeling (Object: GRU and LSTM) | deep RNN, GRU update/reset gates, LSTM cell state, forget/input/output gates, peephole, coupled gates | writing GRU/LSTM gate equations, comparing GRU vs. LSTM, gating as a fusion mechanism |
| [L13](L13-practical-methodology.md) | Practical Methodology | goals/metrics, precision/F1, mAP/IoU, end-to-end, baselines, under/overfitting, capacity, grid/random search, Optuna/WandB, Xavier/He init | planning final-project experiments, choosing metrics and baselines, debugging, hyperparameter tuning, weight init |
| [L14](L14-autoencoders.md) | Autoencoders | encoder/decoder, undercomplete/overcomplete, sparse/k-sparse, denoising, contractive, VAE, anomaly detection, seq2seq | autoencoder variants and losses, reconstruction-based anomaly detection, encoder-decoder framing |
| [L15.1](L15.1-representation-transfer-learning.md) | Representation Learning | unsupervised pretraining, one-shot, Siamese, contrastive/triplet loss, transfer learning, fine-tuning, domain adaptation, MMD, CORAL, gradient reversal | explaining pretrain/fine-tune, writing contrastive/triplet losses, picking a domain-adaptation or MMD alignment loss, justifying pretrained backbones in the project |
| [L16](L16-deep-generative-models-vae.md) | Deep Generative Model | explicit/implicit density, PixelRNN, PixelCNN masked conv, autoencoder, VAE, ELBO, KL, reparameterization | deriving or explaining the VAE ELBO, comparing PixelCNN vs VAE vs GAN, autoencoder homework |
| [L17.2](L17.2-generative-adversarial-networks.md) | Generative Adversarial Network | GAN minimax, generator/discriminator, alternating updates, Algorithm 1, non-saturating loss, optimal D, JSD, -log 4, Theorem 1 proof | writing the GAN objective or training loop, deriving D* and the Theorem 1 proof, contrasting GANs with PixelCNN and VAE |
| [L18](L18-diffusion-models.md) | Diffusion | DDPM, forward/backward process, beta schedule, ELBO, L_{t-1} KL, vs GAN/VAE | explaining DDPM forward/backward processes, writing the sampling step or training loss, comparing diffusion with GANs/VAEs |
| [L19](L19-transformer-attention.md) | Transformer | attention, Q/K/V, scaled dot-product, multi-head, sinusoidal positional encoding, masked/cross-attention, ViT | writing attention/Transformer equations, Q/K/V shapes, positional encoding, ViT; understanding TransFusion/CMT object-query cross-attention fusion |
| [L20.1](L20.1-graph-neural-networks.md) | Graph Neural Network | GNN, message passing, GCN, GAT, Top-K/SAGPool, GAP+GMP readout, graph/node/edge tasks | writing GCN/GAT updates, choosing pooling and readout, graph vs node vs edge tasks, HW4 graph classification |

| File | What it is |
|---|---|
| [notation.md](notation.md) | Goodfellow notation tables (from `lectures/Notation.pdf`) and how the slides actually write things (f(x; θ), H/A per layer, δ) |

Handouts folded into Lecture files: `backpropgate Notes (1).pdf` (worked 2-2-2 backprop) → L06;
`GAN Theorem 1.pdf` (proof that the GAN optimum is p_g = p_data) → L17.2.
