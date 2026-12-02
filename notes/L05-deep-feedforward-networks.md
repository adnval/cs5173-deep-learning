# L05: Deep Feedforward Network

Source: `lectures/CS5173_6073_Lecture5.pdf` (12 pages; image-only, read from rendered pages)
Keywords: deep feedforward network, multilayer perceptron (MLP), f(x; θ), hidden layers, directed acyclic graph (DAG), fully connected layer, activation function, ReLU, sigmoid, tanh, softmax, forward propagation, backpropagation
Use when: stating the feedforward/MLP setup in course notation, listing activation formulas, explaining forward vs backward propagation, working the small 3-2-1 network exercise

Objective (p. 1): fully connected layer, activation layer.

## Deep feedforward networks (p. 2)
- When $\boldsymbol{x} \to y$ is not linear, use **hidden layers** to learn a new abstract representation.
- Also called feedforward neural networks or **multilayer perceptrons (MLPs)**.
- Goal: approximate a function $f^*$ mapping $\boldsymbol{x} \to y$: $y = f^*(\boldsymbol{x})$. The network defines a mapping
$$y = f(\boldsymbol{x}; \theta)$$
and we learn the parameters $\theta$ that give the best function approximation.

## Feedforward (pp. 3-4)
- Information flows through the function from $\boldsymbol{x}$ to the output.
- **No feedback**: no outputs of the model are fed back into itself (contrast with RNNs, L11).
- Application: convolutional networks (CNN).
- Networks are represented by composing together many different functions.
- Associated with a **directed acyclic graph** (DAG) describing how the functions are composed.
- p. 4 figures: undirected vs directed graph (4 nodes); acyclic graph (0→1, 0→2, 1→2) vs cyclic graph (0→1→2→0).

## Hidden layers (p. 5)
- Overcome the limitations of linear models.
- Structure: representation ($L-1$ layers), then output. So an $L$-layer network has $L-1$ hidden (representation) layers and one output layer.

## From linear to nonlinear (p. 6)
- Section-title slide only; the point is that stacking affine layers without a nonlinearity stays affine, so activations are needed (see Beyond the slides).

## Activation functions (p. 7)
Decide "whether a node should be activated or not."

| Name | Formula (corrected where needed) | Range |
|---|---|---|
| ReLU | $\mathrm{ReLU}(x) = \max(x, 0)$ | $[0, \infty)$ |
| Sigmoid | $\mathrm{Sigmoid}(x) = \dfrac{1}{1+\exp(-x)}$ | $(0, 1)$ |
| Tanh | $\tanh(x) = \dfrac{1-\exp(-2x)}{1+\exp(-2x)}$ | $(-1, 1)$ |
| Softmax | $\mathrm{Softmax}(\boldsymbol{x})_i = \dfrac{\exp(x_i)}{\sum_j \exp(x_j)}$ | probabilities summing to 1 |

Plots of sigmoid (0 to 1) and tanh (-1 to 1) over $x \in [-8, 8]$ are shown.

## Forward propagation (p. 8)
- Refers to the **calculation and storage of intermediate variables** (layer outputs), in order from input to output.

## Backpropagation (p. 9)
- The method of calculating the gradient of the network's parameters.
- Traverses the network in **reverse order**.
- Stores any intermediate variables (partial derivatives) needed while computing the gradient with respect to some parameters.
- The worked derivation is not in this deck; see `lectures/backpropgate Notes (1).pdf` (pre-activation $a$, activation $h$, $dh/da$).

## Recap and next week (pp. 10-11)
- "This week" recap (p. 10) covers L03-L04: matrix multiplication; dot product (inner/projection product, measures how closely two vectors align); norms ($L^2$ = Euclidean distance from origin); probability (discrete/continuous random variables, joint, conditional, chain rule); linear regression.
- Next week (p. 11): no class Monday; regularization for deep learning; optimization for training deep learning.

## Exercise network (p. 12)
A 3-2-1 fully connected network, no biases or activation stated:
- Inputs: $x_1 = 0.1,\ x_2 = 0.2,\ x_3 = 0.3$.
- Hidden unit 1 incoming weights (labels near its arrowheads, top to bottom): $0.2, 0.3, 0.1$, read as $w_{11}=0.2$ ($x_1$), $w_{21}=0.3$ ($x_2$), $w_{31}=0.1$ ($x_3$).
- Hidden unit 2 incoming weights: $-0.1, -0.1, -0.1$ from $x_1, x_2, x_3$.
- Output weights: $0.2$ from $h_1$, $0.1$ from $h_2$.
- Edge-to-label assignment for $h_1$'s $0.3$ vs $0.1$ is a best reading of crossing lines; confirm against the class exercise if it matters.

## Slide typos and gotchas
- The deck's own title slide says **"Lecture 4: Deep Feedforward Network"** even though the file is Lecture 5 (and L03/L04 decks announce it as "Lecture 5: Deep Feedforward Networks"). Treat it as L05.
- Title slide says "Object:" for "Objective:".
- Tanh is misprinted as $\frac{1-\exp(-2x)}{1+\exp(-x)}$; the denominator must be $1+\exp(-2x)$. Equivalently $\tanh(x) = 2\,\mathrm{sigmoid}(2x) - 1$.
- Softmax is written $\mathrm{Softmax}(x) = \exp(x_i)/\sum_j\exp(x_j)$; it is a vector function, output component $i$.
- Softmax is listed as an activation, but it is used on the output layer (it couples all units), not as a hidden activation.

## Beyond the slides
- (Not on slides) Why nonlinearity: $W_2(W_1\boldsymbol{x}+b_1)+b_2 = (W_2W_1)\boldsymbol{x} + (W_2b_1+b_2)$ is still affine; without activations depth adds nothing.
- (Not on slides) Layer equations in the $a$/$h$ (pre-activation/activation) convention of the backprop notes, matrix form: $A^{(l)} = H^{(l-1)}W^{(l)} + b^{(l)}$, $H^{(l)} = \sigma(A^{(l)})$, $H^{(0)} = X$.
- (Not on slides) Derivatives: $\mathrm{ReLU}'(x) = \mathbb{1}[x>0]$; $\sigma'(x) = \sigma(x)(1-\sigma(x))$; $\tanh'(x) = 1-\tanh^2(x)$.
- (Not on slides) Worked forward pass of p. 12 with the weight reading above: pre-activations $a_1 = 0.02+0.06+0.03 = 0.11$, $a_2 = -0.01-0.02-0.03 = -0.06$.
  - Linear (no activation): $\hat y = 0.2(0.11) + 0.1(-0.06) = 0.016$.
  - ReLU hidden: $h = (0.11, 0)$, $\hat y = 0.022$.
  - Sigmoid hidden: $h \approx (0.5275, 0.4850)$, $\hat y \approx 0.1540$.

## Project relevance
- MLPs with ReLU are everywhere in fusion detectors: point-feature encoders (PointNet-style), FFN blocks in transformer decoders (TransFusion, CMT), and detection heads; softmax produces class scores / attention weights, sigmoid produces per-class heatmap scores in CenterPoint-style heads.
