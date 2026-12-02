# L08: Deep Convolutional Neural Network

Source: `lectures/CS5173_6073_Lecture8.pdf` (30 pages; image-only, read from rendered pages)
Keywords: CNN, ConvNet, convolution, kernel, filter, feature map, activation map, sparse interactions, parameter sharing, translation equivariance, stride, zero padding, output size (N-F)/stride+1, nn.Conv2d, PyTorch MNIST
Use when: computing conv output sizes and parameter counts, explaining parameter sharing/equivariance, writing or reading the PyTorch homework ConvNet and its train/test loops

## What computer "sees" (p. 2-7)
Motivating vision tasks shown as pictures:
- Classification ("CAT") vs object detection (boxes: CAT, DOG, DUCK) (p. 2).
- Street scene with 3D bounding boxes on cars/pedestrians, traffic-sign boxes, drivable-area mask (autonomous driving) (p. 3).
- Medical segmentation: liver tumor, lung tumor (CT), kidney cyst (ultrasound), lung mass (X-ray) (p. 4).
- Point-cloud part segmentation: bowl, chair, clock (p. 5).
- Facial landmarks and face mesh (p. 6); human pose skeletons (p. 7).

## Digital images (p. 8-10)
- A screen is a grid of RGB subpixels; colors are additive mixes of R, G, B (p. 8).
- "How many pixels does digit '7' contain?" MNIST sample on a 28x28 grid; image data can be represented as a **two-dimensional grid of pixels** (p. 9), unlike tabular data.
- Color image = 3 color channels, each a Height x Width grid of numbers (example 4x4x3) (p. 10). Bit depth comparison: 8, 16, 24 bit (p. 10).

## Convolution operation (p. 11-13)
- Convolution is an operation on two functions of a real-valued argument (p. 11).
- Spaceship example: get a less noisy estimate of position by a weighted average of positions around time $t$:
$$s_t = (x * w)_t = \sum_{a=-\infty}^{\infty} x(a)\,w(t-a)$$
- 1D animation (p. 12): a 3-tap kernel slides over the signal; each output = sum of elementwise products.
- 2D animation (p. 13): 7x7 input, 3x3 kernel $\begin{bmatrix}0&-1&0\\-1&5&-1\\0&-1&0\end{bmatrix}$ (a sharpen kernel), sliding to fill the output grid.

## Motivation (p. 14)
CNNs leverage three ideas: **sparse interactions, parameter sharing, equivariant representations**.
- MLP: every output unit interacts with every input unit; conv nets have **sparse interactions** (store fewer parameters).
- **Parameter sharing**: using the same parameters for more than one function in a model.
- Parameter sharing gives the layer the property of **equivariance to translation**.

## Convolution layer (p. 15-19)
- Convolutions on an RGB image (p. 15): input $6\times6\times3$ ($n_H \times n_W \times n_C$) convolved with a $3\times3\times3$ filter (27 numbers, $(3\times3)\times3$) gives a $4\times4$ output. **Filter depth = input channels.**
- 32x32x3 image, 5x5x3 filter $w$ (p. 16): "convolve the filter with the image, i.e. slide over the image spatially, computing dot products". Each position gives **1 number**: a dot product between the filter and a 5x5x3 chunk, i.e. a $5\cdot5\cdot3 = 75$-dimensional dot product + bias, $x\cdot W + b$. Result: a 28x28x1 **activation (feature) map**.
- Second filter -> second feature map (p. 17): two 5x5x3 filters -> two 28x28 activation maps. "Why called convolution?"
$$f[x,y] * g[x,y] = \sum_{n_1=-\infty}^{\infty}\sum_{n_2=-\infty}^{\infty} f[n_1,n_2]\cdot g[x-n_1,\,y-n_2]$$
- Multiple filters (p. 18): 6 filters -> "all the 6 feature maps stacked up as a 'new image' of size 28x28x6". Pseudocode of CONV (Listing 2 on slide, C-style, flattened arrays):
```c
for (m=0; m<M; m++){            //M: Output Feature Map (outFM)
  for (n=0; n<N; n++){          //N: Input FM (inFM)
    for (h=0; h<H; h++){        //H: height of outFM
      for (w=0; w<W; w++){      //W: width of outFM
        for (j=0; j<J; j++){    //J: kernel height
          for (i=0; i<I; i++){  //I: kernel width
            tmp=outFM[m*W*H+h*W+w];
            outFM[m*W*H+h*W+w]=tmp + \
            //STR:CONV Stride; WIN/HIN:inFM width/height
            inFM[n*WIN*HIN+(h*STR+j)*WIN+w*STR+i] \
            * W[(m*N+n)*I*J+j*I+j];
}}}}}}
```
- Neurons in a conv layer (p. 19): "The conv layer has 28x28x6 neurons"; each neuron computes $f(\sum_i w_i x_i + b)$ like a biological neuron, over its local receptive field; the 6 neurons at one spatial position (one per filter) look at the same input patch.

## Feature maps and learned weights (p. 20-22)
- Feature map (p. 20): a puppy image (~620x680) through 4 `Conv2d` filters gives 4 maps highlighting edges/eyes/nose/mouth differently.
- Visualizing first-layer weights (p. 21): grid of learned filters: oriented edge/stripe (Gabor-like) filters and color blobs.
- Features at different layers (p. 22, Keras MNIST "8"): `conv2d_34` -> `max_pooling2d_25` -> `conv2d_35` -> `max_pooling2d_26` -> `conv2d_36`. Early maps still look like the digit; deeper maps become smaller, sparser, more abstract.

## ConvNet: homework model (p. 23, 26-28)
- Architecture sketch (p. 23): 32x32x3 -> CONV, ReLU (e.g. 6 5x5x3 filters) -> 28x28x6 -> CONV, ReLU (e.g. 10 5x5x**6** filters) -> 24x24x10 -> CONV, ReLU -> ... "ConvNet is a sequence of convolution layers followed by activation functions and pooling layers."
- Homework network (p. 26), **PyTorch** (the official PyTorch MNIST example; `F` = `torch.nn.functional`):
```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output
```
- Signature shown (p. 26): `torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode='zeros', device=None, dtype=None)`.
- Training loop (p. 27):
```python
def train(args, model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
```
- Test loop (p. 28):
```python
def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
```
- References (p. 28): https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html and https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html

## Stride (p. 24)
- 7x7 input, 3x3 filter: what is the output size for stride 1? 2? 3?
- Output size: $\dfrac{N - F}{\text{stride}} + 1$.
- "What about the size of the activation map after several layers?" (it shrinks each layer).

## Zero padding (p. 25)
- Common to zero-pad the border. Question: input 7x7, 3x3 filter, 1-pixel zero padding, what is the output?
- Conv layers with stride 1, filter $F\times F$, and zero padding $(F-1)/2$: **output size = input size**.

## Size calculation (p. 29)
- Input volume 32x32x3, ten 5x5x3 filters, stride 1, pad 2: what is the output volume size? What is the number of parameters in this layer? (answers below, not on slide)

Next class (p. 30): pooling layer, matrix implementation, LeNet, AlexNet, VGG, GoogLeNet, ResNet, DenseNet, Xception & MobileNet.

## Slide typos and gotchas
- Pseudocode (p. 18) weight index ends in `j*I+j`; it should be `j*I+i` (kernel width index). Comment typo "Feture".
- The p. 23 "homework model" sketch (32x32x3 RGB, 5x5 filters) does not match the homework code (p. 26), which is for 1-channel 28x28 MNIST with 3x3 filters.
- `fc1 = nn.Linear(9216, 128)` hard-codes the MNIST shape: 28 -> 26 (conv1) -> 24 (conv2) -> 12 (max_pool 2); $12\cdot12\cdot64 = 9216$. A different input size (e.g. 32x32x3 CIFAR) requires changing both `conv1` in_channels and this 9216.
- Model outputs `log_softmax`, so the loss is `F.nll_loss`; do not pair it with `CrossEntropyLoss` (which applies log-softmax itself).
- "Convolution" in DL layers is actually cross-correlation (no kernel flip); the flipped-index formulas on p. 11 and p. 17 are the math definition.
- The general output formula with padding $P$ is $(N - F + 2P)/S + 1$; the p. 24 formula assumes $P=0$.

## Beyond the slides
*(Answers and facts not shown on the slides.)*
- Stride questions (p. 24): stride 1 -> 5x5; stride 2 -> 3x3; stride 3 -> $(7-3)/3+1 = 2.33$, does not fit (invalid without padding/cropping).
- Zero padding (p. 25): 7x7, F=3, P=1, S=1 -> 7x7.
- Size calculation (p. 29): $(32 + 2\cdot2 - 5)/1 + 1 = 32$ -> output **32x32x10**. Parameters: each filter $5\cdot5\cdot3 + 1 = 76$, times 10 = **760**.
- General parameter count of `Conv2d(C_in, C_out, k)`: $C_{out}(C_{in}k^2 + 1)$. Homework Net: conv1 $32(1\cdot9+1)=320$; conv2 $64(32\cdot9+1)=18{,}496$; fc1 $9216\cdot128+128=1{,}179{,}776$; fc2 $128\cdot10+10=1{,}290$; total **1,199,882** (fc1 is ~98% of the weights).
- Tensor layout: PyTorch uses NCHW (`[batch, channels, H, W]`); Keras/TensorFlow default NHWC.

## Project relevance
- Image backbones in BEVFusion/TransFusion/PointPainting (ResNet, Swin, etc.) are deep stacks of these conv layers; output-size arithmetic determines feature-map strides (e.g. 1/8, 1/16) that must align with camera-to-BEV projection.
- LiDAR branches use the same idea in 3D/BEV: sparse 3D convolutions (VoxelNet/SECOND) and 2D convs on the BEV grid; parameter sharing gives translation equivariance over the BEV plane.
- p. 3's 3D boxes on a street scene and p. 5's point clouds preview the exact task (3D detection from camera + point cloud).
