# L09: Deep Convolutional Neural Network - normalization, pooling layer

Source: `lectures/CS5173_6073_Lecture9.pdf` (26 pages; image-only, read from rendered pages)
Keywords: pooling, max pooling, pooling output size, im2col, batch norm, layer norm, instance norm, group norm, LeNet, AlexNet, VGG, GoogLeNet, Inception, ResNet, DenseNet, Xception, MobileNet, depthwise separable convolution, parameter count
Use when: computing pooling/conv output sizes and parameter counts, choosing a normalization layer, picking or explaining a CNN backbone (ResNet, VGG, MobileNet) for homework or the project

Deck subtitle: "Object: Grid structured network" (p. 1).

## Pooling layer
- Pooling "consolidates the nearby features and reduces the feature map"; it operates on each feature map (channel) independently (p. 2).
- Example (p. 2): 28×28×6 → max pooling, 2×2 filters, stride 2 → 14×14×6. On a 4×4 slice
  `[[1,1,2,4],[5,6,7,8],[3,2,1,0],[1,2,3,4]]` the output is `[[6,8],[3,4]]`.
- Summary (p. 3): input $W_1\times H_1\times D_1$; two hyperparameters, filter size $F$ and stride $S$; output $W_2\times H_2\times D_2$ with
  $$W_2=\frac{W_1-F}{S}+1,\qquad H_2=\frac{H_1-F}{S}+1,\qquad D_2=D_1$$
  Common settings: $F=2,S=2$ and $F=3,S=2$ (overlapping). **No weights or bias.**

## Fully connected layer (p. 4)
- Figure: stack conv → ReLU → conv → ReLU → pooling (repeated 3 times), then an FC layer producing class scores (car, truck, airplane, ship, horse). The FC layer flattens the last feature volume into class scores.

## Matrix implementation of convolution (p. 5)
- Convolution is computed as one matrix product ("im2col" style): each receptive-field patch across all input channels is unrolled into a row of an input matrix; each kernel is unrolled into a column of a kernel matrix.
- Slide example: input 3 channels of 3×3; 2 kernels of 2×2×3; output 2 maps of 2×2. Input matrix 4×12 (4 output positions × 2·2·3 values), kernel matrix 12×2, product 4×2 = output features (columns `[14,20,15,24]` and `[12,24,17,26]`, i.e. maps `[[14,20],[15,24]]` and `[[12,24],[17,26]]`).

## Normalization layer (p. 6)
Figure only (axes N = batch, C = channels, H,W = spatial). The blue region is the set of values that share one mean/variance:
| Method | Statistics computed over | Per |
|---|---|---|
| Batch Norm | N, H, W | each channel |
| Layer Norm | C, H, W | each sample |
| Instance Norm | H, W | each sample and channel |
| Group Norm | a group of channels × H, W | each sample and group |

## LeNet-5 (LeCun et al. 1998) (pp. 7-12)
Pipeline: INPUT 32×32 → C1 6@28×28 → S2 6@14×14 → C3 16@10×10 → S4 16@5×5 → C5 120 → F6 84 → OUTPUT 10 (Gaussian connections).
| Layer | Config | Output | Trainable params | Connections |
|---|---|---|---|---|
| C1 conv | F=5×5, S=1, K=6 | 28×28×6 | $(5\cdot5+1)\cdot6=156$ | $28\cdot28\cdot(5\cdot5+1)\cdot6=122304$ |
| S2 subsampling | F=2×2, S=2 | 14×14×6 | $6\cdot2=12$ | $14\cdot14\cdot(2\cdot2+1)\cdot6=5880$ |
| C3 conv | F=5×5×n, S=1, K=16 | 10×10×16 | $5\cdot5\cdot60+16=1516$ | 151600 |
| S4 subsampling | F=2×2, S=2 | 5×5×16 | $16\cdot2=32$ | $5\cdot5\cdot(2\cdot2+1)\cdot16=2000$ |
| C5 conv | F=5×5×16, S=1, K=120 | 120×1×1 | $120\cdot(16\cdot5\cdot5+1)$ (=48120) | fully connected |
| F6 FC | 84 neurons | 84 | $84\cdot(120+1)=10164$ | 10164 |
| Output | 10 neurons (score per digit) | 10 | | |
- C1: each unit has a 5×5 receptive field: local and sparse connections, shared weights (p. 7). Slide asks "How many parameters will there be if it is fully connected?" (worked, not on slide: $(32\cdot32+1)\cdot28\cdot28\cdot6=4{,}821{,}600$).
- S2 unit (p. 8): $y_{i,j,k}=w_k\,(x_{2i,2j,k}+x_{2i+1,2j,k}+x_{2i,2j+1,k}+x_{2i+1,2j+1,k})/4+b_k$, $0\le k\le5$, $0\le i,j\le13$: one trainable coefficient and one bias per map.
- C3 (p. 9): each C3 map connects to only $n$ of the 6 S2 maps (connection table on slide: 6 maps use 3 inputs, 9 use 4, 1 uses all 6 → $6\cdot3+9\cdot4+6=60$ input-map connections, hence $5\cdot5\cdot60+16$). Connections $=10\cdot10\cdot1516=151600$.

## AlexNet (Krizhevsky et al. 2012) (pp. 13-16)
- Winner of ILSVRC 2012; trained on GTX 580 3GB GPU (two GPUs, split into two streams in the figure).
- Input 224×224×3 ("or 227×227×3?").
| Layer | Config | Followed by |
|---|---|---|
| 1 conv | 96 kernels 11×11×3, S=4, P=0 | Response normalization, overlapping max pool F=3×3 S=2, ReLU |
| 2 conv | 256 kernels 5×5×48, S=1, P=1 (slide) | Response normalization, overlapping max pool F=3×3 S=2, ReLU |
| 3 conv | 384 kernels 3×3×256, S=1, P=1 | ReLU |
| 4 conv | 384 kernels 3×3×192, S=1, P=1 | ReLU |
| 5 conv | 256 kernels 3×3×192, S=1, P=1 | ReLU, max pool F=3×3 S=2 |
| 6 FC | 4096 | |
| 7 FC | 4096 | |
| 8 FC | 1000 (class scores) | |
- Slide questions, worked (not on slide): Layer 1 params $(11\cdot11\cdot3+1)\cdot96=34{,}944$; output $(227-11)/4+1=55$ → 55×55×96; multiplies $55\cdot55\cdot96\cdot363\approx105.4$M. Layer-5 output size: 13×13×256 → pool $(13-3)/2+1=6$ → 6×6×256 = 9216 inputs to FC6.
- Kernel depths 48 / 192 reflect the 2-GPU split: each half only sees its own GPU's maps, except layer 3 (3×3×256) which connects across GPUs.

## VGG (Simonyan and Zisserman, 2014) (p. 17)
- Only 3×3 kernels with S=P=1; 2×2 max pooling with S=2. "Keep it deep. Keep it simple." Trained on 4 Nvidia Titan Black GPUs for 2-3 weeks.
- Configuration table (input 224×224 RGB):
| Block | A (11) | A-LRN (11) | B (13) | C (16) | D (16) | E (19) |
|---|---|---|---|---|---|---|
| 1 | conv3-64 | conv3-64, LRN | conv3-64 ×2 | conv3-64 ×2 | conv3-64 ×2 | conv3-64 ×2 |
| 2 | conv3-128 | conv3-128 | conv3-128 ×2 | conv3-128 ×2 | conv3-128 ×2 | conv3-128 ×2 |
| 3 | conv3-256 ×2 | conv3-256 ×2 | conv3-256 ×2 | conv3-256 ×2 + conv1-256 | conv3-256 ×3 | conv3-256 ×4 |
| 4 | conv3-512 ×2 | conv3-512 ×2 | conv3-512 ×2 | conv3-512 ×2 + conv1-512 | conv3-512 ×3 | conv3-512 ×4 |
| 5 | conv3-512 ×2 | conv3-512 ×2 | conv3-512 ×2 | conv3-512 ×2 + conv1-512 | conv3-512 ×3 | conv3-512 ×4 |
  Each block ends with maxpool; then FC-4096, FC-4096, FC-1000, soft-max. D = VGG16, E = VGG19.

## GoogLeNet (pp. 18-19)
- Inception module: parallel branches on the previous layer — 1×1 conv; 1×1 → 3×3 conv; 1×1 → 5×5 conv; 3×3 max pool → 1×1 conv — then filter concatenation. The 1×1 convs reduce channels before the expensive 3×3/5×5.
- "Automatically choose different type of kernels for different image region (mix & match and not increase the output size)."
- 9 Inception modules, "19 layers" (slide); 12× fewer parameters than AlexNet. Test time: multiple crops per image, softmax probabilities averaged. Trained on "a few high-end GPUs within a week". Figure also shows auxiliary softmax classifiers off intermediate modules.

## ResNet (p. 20)
- Residual block: $x \to$ weight layer → ReLU → weight layer $= \mathcal{F}(x)$; output $\mathcal{F}(x)+x$ (identity shortcut), then ReLU.
- Training recipe: batch normalization after each conv layer; Xavier/2 initialization; SGD + momentum; LR 0.1, divided by 10 when validation error plateaus; mini-batch 256; weight decay 1e-5; no dropout.
- "Ultra-deep" — 152 layers. After only the first 2 layers, 224×224 input is compressed to 56×56. A 1202-layer network gave lower test accuracy, "presumably due to overfitting". Trained on an 8-GPU machine for 2-3 weeks.
- Figure (34-layer style): 3×3 conv 64 stages, then 128 /2, 256 /2, 512 /2 (dashed shortcuts at downsampling), avg pool, FC, softmax.

## DenseNet (p. 21)
- "Densely connected convolutional networks", CVPR 2017 best paper. Extension of ResNet. Within a dense block every layer connects to all later layers (feature map sizes match within a block); conv + pooling between blocks reduces map sizes.
- Same accuracy as ResNet with fewer parameters.

## Xception & MobileNet: depthwise separable convolutions (pp. 22-25)
- A convolution performed over each channel of the input separately (depthwise), followed by a 1×1 (pointwise) convolution that combines the channels into the output layer. Reduces parameters, typically maintaining accuracy (p. 22).
- Slide figure: 16 input channels → general conv → 32; vs. 16 → depthwise → 16 → 1×1 conv → 32. Worked count for 3×3 kernels (not on slide): general $3\cdot3\cdot16\cdot32=4608$; separable $3\cdot3\cdot16+16\cdot32=656$ (biases ignored).
- Xception (p. 24): input 299×299×3. Entry flow: Conv 32 3×3 s2, Conv 64 3×3, then 3 residual blocks of SeparableConv (128, 256, 728) + MaxPool 3×3 s2 with 1×1 s2 conv shortcuts → 18×18×728 (as printed). Middle flow: [ReLU, SeparableConv 728 3×3] ×3 with residual, repeated 8 times. Exit flow: SepConv 728, 1024, MaxPool, residual; SepConv 1536, 2048; GlobalAveragePooling → 2048-d → optional FC → logistic regression.
- MobileNet structure (p. 25): block 56×56×24 → expansion 1×1 conv (factor 6) → 56×56×144 → depthwise conv → 56×56×144 → projection conv → 56×56×24, with a residual connection. Plot: ImageNet top-1 accuracy vs MACs — MobileNet variants reach ~70% at ~10^2.5-10^3 M MACs, comparable to GoogLeNet (~70%, ~1.5 G MACs) and near VGG16 (~71%, ~15 G MACs), far above AlexNet (~57%).

## Slide typos and gotchas
- AlexNet layer 2 is printed as P=1; to keep 27×27 the original uses P=2 ($(27-5+2\cdot2)/1+1=27$). Input 224 does not give an integer layer-1 output with F=11, S=4, P=0; 227 does (hence the slide's "or 227×227×3?").
- AlexNet slide order "Response Normalization, Max-Pooling, ReLU" — the paper applies ReLU after each conv, before normalization/pooling.
- VGG "only 3×3 kernel" — configuration C also contains 1×1 convs (conv1-256/512).
- GoogLeNet "19 layers": the paper counts 22 layers with parameters (27 including pooling).
- ResNet weight decay 1e-5 on the slide; the ResNet paper uses 1e-4. "Xavier/2" means He (Kaiming) initialization, variance $2/n_{in}$.
- The "MobileNet structure" figure is actually the MobileNetV2 inverted residual block (expand → depthwise → linear projection).
- LeNet C5 is a "convolution" but on a 5×5 input it is equivalent to a fully connected layer.

## Beyond the slides
- Normalization formula (all four variants): $\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}$, $y=\gamma\hat{x}+\beta$ with learned per-channel $\gamma,\beta$; they differ only in the axes used for $\mu,\sigma^2$ (table above). BN uses running averages at test time and degrades with small batches; LN/IN/GN are batch-size independent. GN with 1 group = LN, with C groups = IN.
- Approximate parameter totals: LeNet-5 ~60K, AlexNet ~60M, VGG16 ~138M, GoogLeNet ~6.8M, ResNet-50 ~25.6M, ResNet-152 ~60M, MobileNetV1 ~4.2M.
- ResNet-50/101/152 use bottleneck blocks (1×1 reduce → 3×3 → 1×1 expand); ResNet-18/34 use the basic two-3×3 block shown on the slide.

## Project relevance
- Backbones: camera branches of BEVFusion/TransFusion/CMT/DeepInteraction use ResNet-50/101, VoVNet or Swin-T with FPN; LiDAR branches (VoxelNet/SECOND/PointPillars) are sparse-3D or 2D conv stacks built from the same conv/BN/ReLU/residual blocks. (Beyond the slides)
- Normalization choice matters: 3D detection trains with small per-GPU batches (often 1-4 samples), so BN statistics are noisy — SyncBN or GN are common; transformer decoders (TransFusion, CMT queries) use LayerNorm. Freezing pretrained BN stats in the image backbone is a common transfer-learning trick. (Beyond the slides)
- Parameter/MAC accounting from this lecture is how to budget a fusion model on limited GPUs (multi-camera × 6 images per sample on nuScenes).
