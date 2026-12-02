# L06: Backpropagation and Regularization for Deep Learning

Source: `lectures/CS5173_6073_Lecture6.pdf` (10 pages; image-only, read from rendered pages) + `lectures/backpropgate Notes (1).pdf` (3 handwritten pages; read from rendered pages)
Keywords: backpropagation, chain rule, delta, δ^L, gradient of cost, Hadamard product, weight decay, L2 regularization, L1 regularization, data augmentation, noise robustness, early stopping, dropout, generalization
Use when: deriving gradients by hand in course notation (H = pre-activation, A = activation, δ), explaining or choosing regularizers (weight decay, dropout, early stopping, augmentation)

Deck objective (p. 1): "update model weights and improve model generalizability".

## Backpropagation (p. 2-3)
- Backpropagation "refers to the method of calculating the gradient of neural network parameters" (p. 2).
- It traverses the network **in reverse order** and **stores intermediate variables (partial derivatives)** needed for the gradient w.r.t. some parameters (p. 2).
- The gradient most often required is the gradient of the cost w.r.t. the parameters, $\nabla_\theta J(\theta)$ (p. 3). Computed with the chain rule: "find the change in the error with respect to weights" (p. 3).
- Slide formulas (p. 3), with $H^l$ = linear (pre-activation) output of layer $l$, $A^l$ = its activation, $X^{l-1}$ = input to layer $l$, $\odot$ = elementwise product:
$$\frac{\partial E}{\partial W^l} = (\delta^{l-1})^T \cdot W^{l-1} \odot \frac{\partial A^l}{\partial H^l} \odot X^{l-1}$$
$$\delta^L = \frac{\partial E}{\partial A^L} \odot \frac{\partial A^L}{\partial H^L}$$
  ($\delta^L$ is the output-layer "error signal"; see the superscript gotcha below.)

## Worked example: backprop by hand (backpropgate Notes)
Network (notes p. 1): inputs $x_1, x_2$ -> hidden layer 1 (nodes $h^1_1|a^1_1$, $h^1_2|a^1_2$) -> output layer 2 ($h^2_1|a^2_1$, $h^2_2|a^2_2$) -> per-output errors $e_1, e_2$ -> total error $E$. Each node is split into $h$ (linear sum) and $a$ (activation of $h$).

Weight index convention (notes p. 1 legend): $W^l_{jk}$, superscript = layer, first subscript $j$ = **connected node** (the node in layer $l$ it feeds), second subscript $k$ = **previous node**. So $W^2_{12}$ connects $a^1_2 \to h^2_1$, and
$$h^l_j = \sum_k W^l_{jk}\, a^{l-1}_k \quad(\text{with } a^0 = x),\qquad a^l_j = \sigma(h^l_j).$$
(The notes take $\partial E/\partial e_i = 1$, i.e. $E = e_1 + e_2$, and write the chain starting at $\partial e_i/\partial a^2_i$. No biases.)

### Step 1: output-layer weights $W^2$ (notes p. 1)
Each $W^2_{jk}$ reaches $E$ only through $h^2_j \to a^2_j \to e_j$:
$$\frac{\partial E}{\partial W^2_{11}} = \frac{\partial e_1}{\partial a^2_1}\frac{\partial a^2_1}{\partial h^2_1}\frac{\partial h^2_1}{\partial W^2_{11}},\qquad
\frac{\partial E}{\partial W^2_{12}} = \frac{\partial e_1}{\partial a^2_1}\frac{\partial a^2_1}{\partial h^2_1}\frac{\partial h^2_1}{\partial W^2_{12}}$$
$$\frac{\partial E}{\partial W^2_{21}} = \frac{\partial e_2}{\partial a^2_2}\frac{\partial a^2_2}{\partial h^2_2}\frac{\partial h^2_2}{\partial W^2_{21}},\qquad
\frac{\partial E}{\partial W^2_{22}} = \frac{\partial e_2}{\partial a^2_2}\frac{\partial a^2_2}{\partial h^2_2}\frac{\partial h^2_2}{\partial W^2_{22}}$$
Stack into matrices (row = connected node, column = previous node):
$$\begin{bmatrix}\frac{\partial E}{\partial W^2_{11}} & \frac{\partial E}{\partial W^2_{12}}\\ \frac{\partial E}{\partial W^2_{21}} & \frac{\partial E}{\partial W^2_{22}}\end{bmatrix}
= \begin{bmatrix}\frac{\partial e_1}{\partial a^2_1}\\ \frac{\partial e_2}{\partial a^2_2}\end{bmatrix}
\odot \begin{bmatrix}\frac{\partial a^2_1}{\partial h^2_1}\\ \frac{\partial a^2_2}{\partial h^2_2}\end{bmatrix}
\odot \begin{bmatrix}\frac{\partial h^2_1}{\partial W^2_{11}} & \frac{\partial h^2_1}{\partial W^2_{12}}\\ \frac{\partial h^2_2}{\partial W^2_{21}} & \frac{\partial h^2_2}{\partial W^2_{22}}\end{bmatrix}$$
i.e. $\frac{\partial E}{\partial W^2} = \frac{\partial E}{\partial A^2} \odot \frac{\partial A^2}{\partial H^2} \odot \frac{\partial H^2}{\partial W^2}$ (column vectors broadcast across columns). The first two factors are $\delta^L$ — "we will need it repeatedly":
$$\delta^L = \frac{\partial E}{\partial A^2}\odot\frac{\partial A^2}{\partial H^2},\qquad \boxed{\frac{\partial E}{\partial W^2} = \delta^L \odot \frac{\partial H^2}{\partial W^2}}$$
with $\partial h^2_j/\partial W^2_{jk} = a^1_k$.

### Step 2: hidden-layer weights $W^1$ (notes p. 2)
$W^1_{11}$ affects $h^1_1 \to a^1_1$, and $a^1_1$ feeds **both** outputs, so sum the two paths:
$$\frac{\partial E}{\partial W^1_{11}} = \left(\frac{\partial e_1}{\partial a^2_1}\frac{\partial a^2_1}{\partial h^2_1}\frac{\partial h^2_1}{\partial a^1_1} + \frac{\partial e_2}{\partial a^2_2}\frac{\partial a^2_2}{\partial h^2_2}\frac{\partial h^2_2}{\partial a^1_1}\right)\frac{\partial a^1_1}{\partial h^1_1}\frac{\partial h^1_1}{\partial W^1_{11}}$$
The first two factors of each path are $\delta^L_1$ and $\delta^L_2$:
$$\frac{\partial E}{\partial W^1_{11}} = \left(\delta^L_1\frac{\partial h^2_1}{\partial a^1_1} + \delta^L_2\frac{\partial h^2_2}{\partial a^1_1}\right)\frac{\partial a^1_1}{\partial h^1_1}\frac{\partial h^1_1}{\partial W^1_{11}}$$
For all weights at layer 1:
$$\begin{bmatrix}\frac{\partial E}{\partial W^1_{11}} & \frac{\partial E}{\partial W^1_{12}}\\ \frac{\partial E}{\partial W^1_{21}} & \frac{\partial E}{\partial W^1_{22}}\end{bmatrix}
= \begin{bmatrix}\delta^L_1\\ \delta^L_2\end{bmatrix}^T \cdot
\begin{bmatrix}\frac{\partial h^2_1}{\partial a^1_1} & \frac{\partial h^2_1}{\partial a^1_2}\\ \frac{\partial h^2_2}{\partial a^1_1} & \frac{\partial h^2_2}{\partial a^1_2}\end{bmatrix}
\odot \begin{bmatrix}\frac{\partial a^1_1}{\partial h^1_1}\\ \frac{\partial a^1_2}{\partial h^1_2}\end{bmatrix}
\odot \begin{bmatrix}\frac{\partial h^1_1}{\partial W^1_{11}} & \frac{\partial h^1_1}{\partial W^1_{12}}\\ \frac{\partial h^1_2}{\partial W^1_{21}} & \frac{\partial h^1_2}{\partial W^1_{22}}\end{bmatrix}$$
$$\frac{\partial E}{\partial W^1} = (\delta^L)^T\cdot\frac{\partial H^2}{\partial A^1}\odot\frac{\partial A^1}{\partial H^1}\odot\frac{\partial H^1}{\partial W^1}$$

### Step 3: plug in the linear-layer derivatives (notes p. 3)
- $\partial h/\partial a$: nodes are connected by weights that produce a **linear** output; the only way $a^1_1$ changes $h^2_1$ is through the weight, so $\partial h^2_j/\partial a^1_k = W^2_{jk}$ (notes: "dh/da = w11").
- $\partial h/\partial W$: $\partial h^1_j/\partial W^1_{jk} = x_k$, giving the matrix $\begin{bmatrix}x_1 & x_2\\ x_1 & x_2\end{bmatrix}$.

As written on notes p. 3:
$$\begin{bmatrix}\frac{\partial E}{\partial W^1_{11}} & \frac{\partial E}{\partial W^1_{12}}\\ \frac{\partial E}{\partial W^1_{21}} & \frac{\partial E}{\partial W^1_{22}}\end{bmatrix}
= \begin{bmatrix}\delta^L_1\\ \delta^L_2\end{bmatrix}^T \cdot
\begin{bmatrix}W^2_{11} & W^2_{21}\\ W^2_{12} & W^2_{22}\end{bmatrix}
\odot \begin{bmatrix}\frac{\partial a^1_1}{\partial h^1_1}\\ \frac{\partial a^1_2}{\partial h^1_2}\end{bmatrix}
\odot \begin{bmatrix}x_1 & x_2\\ x_1 & x_2\end{bmatrix}$$
Final result (notes p. 3, "the equation for the final layer"):
$$\boxed{\frac{\partial E}{\partial W^1} = (\delta^L)^T\cdot W^2 \odot \frac{\partial A^1}{\partial H^1}\odot X},\qquad \delta^L = \frac{\partial E}{\partial A^2}\odot\frac{\partial A^2}{\partial H^2}$$
This is the lecture's general formula (p. 3) instantiated with $l = 1$, $W^{l+1} = W^2$, $X^{0} = X$.

Unambiguous scalar form of the same result (follows from the step-2 sum, not a separate claim):
$$\frac{\partial E}{\partial W^1_{jk}} = \Big(\sum_i \delta^L_i\, W^2_{ij}\Big)\,\sigma'(h^1_j)\, x_k .$$

## Regularization (p. 4)
- "Many strategies used in machine learning are explicitly designed to reduce the test error, possibly at the expense of increased training error" (p. 4).
- Strategies listed: parameter norm penalties, dataset augmentation, noise robustness, early stopping, dropout (p. 4).
- **Parameter norm penalties**: "methods that apply a penalty to the norm of parameters in the objective function of a neural network" (p. 4).

## Parameter norm penalties: weight decay (p. 5)
- $L^2$ regularization (weight decay):
$$L_{new}(W) = L_{origin} + \lambda w^T w$$
- $L^1$ regularization, "feature selection":
$$L_{new}(W) = L_{origin} + \lambda \lVert w \rVert_1$$

## Data augmentation (p. 6)
- Best way to generalize a model is to enlarge the training dataset; create fake/simulated training points.
- Generate new pairs $(x, y)$ by transforming $x$ (label unchanged); particularly useful for images (figure: crops/flips of a kitten, "Enlarge your Dataset").
- Injecting noise into the input improves model robustness.

## Noise robustness (p. 7)
- Noise on the **hidden layer** -> dropout layer.
- Noise on the **weights** -> used in recurrent neural networks; the noise reflects model uncertainty.
- Noise on the **target label**.

## Early stopping (p. 8)
- Keep the model with the **best validation error**.
- Figure (Goodfellow Fig. 7.3, maxout network on MNIST): training NLL loss falls steadily toward 0 over ~250 epochs, while validation loss bottoms out early (~0.06) and then slowly rises, an asymmetric U-shaped curve.

## Dropout (p. 9)
- Zero out each hidden unit with probability $p$.
- Figure: MLP with $x_1..x_4$ -> $h_1..h_5$ -> $o_1..o_3$; after dropout, $h_2$ and $h_5$ are removed and the output no longer depends on them.

Next class (p. 10): optimization for training deep learning (L07).

## Slide typos and gotchas
- **Superscripts on p. 3**: $(\delta^{l-1})^T \cdot W^{l-1}$ should be the layer **after** $l$, i.e. $(\delta^{l+1})^T\cdot W^{l+1}$ (the handwritten example uses $\delta^L$ and $W^2$ for $\partial E/\partial W^1$). $X^{l-1}$ (input to layer $l$, $=A^{l-1}$) is correct.
- **Shapes in the matrix form are loose.** $(\delta^L)^T\cdot W^2$ is a 1x2 row whose entry $j$ is $\sum_i \delta_i W^2_{ij}$, but $j$ indexes **rows** of $\partial E/\partial W^1$. Read it as a column broadcast across columns. The clean matrix version is $\frac{\partial E}{\partial W^1} = \big[(W^2)^T\delta^L \odot \sigma'(H^1)\big]\, X^T$ (outer product).
- **Transposed matrix on notes p. 3**: the $W^2$ matrix is written $\begin{bmatrix}W^2_{11}&W^2_{21}\\W^2_{12}&W^2_{22}\end{bmatrix}$, which is $(W^2)^T$ under the "connected, previous" index convention and does not match the $\partial H^2/\partial A^1$ matrix of notes p. 2 (which equals $W^2$). Only $(\delta^L)^T W^2$ with $W^2_{jk}$ = connected $j$, previous $k$ gives the correct $\sum_i \delta_i W^2_{ij}$.
- $\delta^L$ here includes $\partial A/\partial H$ (it is $\partial E/\partial H^L$), not just $\partial E/\partial A^L$.
- Notes drop $\partial E/\partial e_i$ (implicitly 1) and use "$\partial a_1/\partial h_1$" without layer superscripts on p. 2.
- p. 5 typo "L_orgin" = $L_{origin}$. The $L^2$ penalty is written without the 1/2 factor ($\lambda w^Tw$), so its gradient is $2\lambda w$.
- Dropout slide says "zero out each hidden layer"; it means each hidden **unit**.

## Beyond the slides
- *(Not on slides)* Gradient-descent view of weight decay: with $J = L + \frac{\lambda}{2}w^Tw$, the update $w \leftarrow (1-\eta\lambda)w - \eta\nabla L$ shrinks weights each step, hence "decay". In PyTorch, `weight_decay` in SGD adds $\lambda w$ to the gradient; AdamW decouples it.
- *(Not on slides)* Inverted dropout (PyTorch `nn.Dropout(p)`): during training kept units are scaled by $1/(1-p)$; at eval (`model.eval()`) dropout is the identity. $p$ is the **drop** probability in PyTorch, the **keep** probability in some older texts.
- *(Not on slides)* $L^1$ is called "feature selection" because its constant-magnitude gradient $\lambda\,\mathrm{sign}(w)$ pushes many weights to exactly zero (sparse solution); $L^2$ shrinks weights but rarely zeroes them.
- *(Not on slides)* Sigmoid: $\sigma'(h) = \sigma(h)(1-\sigma(h))$; ReLU: $\mathbb{1}[h>0]$; with MSE $E = \tfrac12\sum (a_i - y_i)^2$, $\partial E/\partial a_i = a_i - y_i$.

## Project relevance
- Data augmentation for 3D detection must transform $x$ **and** $y$ consistently (global rotation/scale/flip of LiDAR points and boxes; BEVFusion/TransFusion also use GT-sampling copy-paste); camera-LiDAR fusion needs augmentations that keep the camera-LiDAR calibration consistent.
- Weight decay, dropout in transformer heads (TransFusion/CMT), and early stopping on validation mAP/NDS are the standard regularizers in fusion training configs.
