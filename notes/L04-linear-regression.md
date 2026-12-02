# L04: Linear Regression

Source: `lectures/CS5173_6073_Lecture4.pdf` (9 pages; text-extractable but equations missing, read from rendered pages)
Keywords: linear regression, house price example, weights, bias, affine transformation, design matrix, loss function, gradient descent, full-batch gradient descent, stochastic gradient descent (SGD), minibatch SGD, learning rate, batch size, hyperparameters
Use when: writing the linear model or minibatch SGD update in course notation, explaining batch vs stochastic vs minibatch gradient descent, deriving gradients for squared loss

Objective (p. 1): linear regression.

## Running example (p. 2)
- Estimate the price of a house from its **area** and **age**.
- Training dataset = features + label.

## Assumptions (p. 3)
1. The relation between features and target is approximately linear.
2. Noise is independent of all measured predictors.

## Model (pp. 4-5)
- Transform the features into an estimated target: $\hat{y} = f(\boldsymbol{x})$.
- Weighted sum for the example:
$$\hat{y} = w_{area}\cdot area + w_{age}\cdot age + b$$
- Weights $w$ determine each feature's influence on the prediction. Bias $b$ is the value of the estimate when all features are zero.
- This is an **affine transformation** of the input features: a linear transformation via the weighted sum, plus a translation via the added bias.
- Goal (p. 5): choose weights and bias so the model's predictions fit the true price as closely as possible, and predict new data with the smallest error.
- General (higher-dimensional) form, over a whole dataset:
$$\hat{\boldsymbol{y}} = \boldsymbol{X}\boldsymbol{w} + b$$
($\boldsymbol{X}$ is the design matrix, one example per row; $b$ is broadcast.)

## Measure and improve (p. 6)
- **Measure**: a loss function.
- **Improve (optimize)**: gradient descent, in three variants:
  1. Full-batch gradient descent (all examples per step).
  2. Per-sample gradient descent = **stochastic gradient descent (SGD)**.
  3. **Minibatch** gradient descent.
- Generic minibatch update:
$$(\boldsymbol{w}, b) \leftarrow (\boldsymbol{w}, b) - \frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}_t} \partial_{(\boldsymbol{w},b)}\, l^{(i)}(\boldsymbol{w}, b)$$

## Minibatch SGD (p. 7)
Procedure:
1. Initialize the model parameters.
2. Iteratively sample minibatches $\mathcal{B}_t$ from the data and update the parameters in the direction of the negative gradient.

For linear regression with squared loss:
$$\boldsymbol{w} \leftarrow \boldsymbol{w} - \frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}_t}\partial_{\boldsymbol{w}} l^{(i)}(\boldsymbol{w}, b) = \boldsymbol{w} - \frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}_t}\boldsymbol{x}^{(i)}\left(\boldsymbol{w}^\top\boldsymbol{x}^{(i)} + b - y^{(i)}\right)$$
$$b \leftarrow b - \frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}_t}\partial_b l^{(i)}(\boldsymbol{w}, b) = b - \frac{\eta}{|\mathcal{B}|}\sum_{i\in\mathcal{B}_t}\left(\boldsymbol{w}^\top\boldsymbol{x}^{(i)} + b - y^{(i)}\right)$$
- $\eta$ (learning rate) and $|\mathcal{B}|$ (batch size) are **hyperparameters** the user fine-tunes.

## SGD picture (p. 8)
- Plot of cost $J(w)$ vs $w$: a convex bowl; start at an "initial weight", the gradient is the tangent slope, steps move downhill to the "global cost minimum $J_{min}(w)$".

Page 9 is the L05 (Deep Feedforward Networks) title slide.

## Slide typos and gotchas
- The loss $l^{(i)}$ is never written on the slides. The closed-form gradients on p. 7 imply $l^{(i)}(\boldsymbol{w},b) = \frac12\left(\boldsymbol{w}^\top\boldsymbol{x}^{(i)} + b - y^{(i)}\right)^2$ (the $\frac12$ cancels the 2 from differentiation).
- Mixed notation: p. 4 uses $f(\boldsymbol{x})$, p. 5 uses matrix form $\boldsymbol{X}\boldsymbol{w}$, p. 7 uses per-example $\boldsymbol{w}^\top\boldsymbol{x}^{(i)}$, p. 8 calls the cost $J(w)$. They are the same model; $J$ is the average of $l^{(i)}$ over the data.
- The update equations (p. 6-7) follow the d2l.ai "Dive into Deep Learning" book's notation ($\partial_{\boldsymbol{w}}$, $\mathcal{B}_t$, $l^{(i)}$).
- "$\eta$ and $\mathcal{B}$ are hyperparameters" means the batch **size** $|\mathcal{B}|$, not the batch set.

## Beyond the slides
- (Not on slides) Full loss: $L(\boldsymbol{w},b) = \frac1n\sum_{i=1}^n \frac12(\boldsymbol{w}^\top\boldsymbol{x}^{(i)} + b - y^{(i)})^2$. Closed form (bias absorbed into $\boldsymbol{X}$ via a column of ones): $\boldsymbol{w}^* = (\boldsymbol{X}^\top\boldsymbol{X})^{-1}\boldsymbol{X}^\top\boldsymbol{y}$.
- (Not on slides) Under Gaussian noise $y = \boldsymbol{w}^\top\boldsymbol{x} + b + \epsilon$, $\epsilon\sim\mathcal{N}(0,\sigma^2)$, minimizing squared error equals maximum likelihood.
- (Not on slides) PyTorch equivalent of the p. 7 loop:
```python
# PyTorch
model = torch.nn.Linear(d, 1)
opt = torch.optim.SGD(model.parameters(), lr=eta)
for X, y in loader:              # loader yields minibatches of size |B|
    loss = 0.5 * ((model(X).squeeze(-1) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
```

## Project relevance
- Minibatch SGD with tuned $\eta$ and batch size is the training loop underlying every fusion detector; batch size on nuScenes is usually tiny (GPU memory), so learning rate is scaled accordingly.
