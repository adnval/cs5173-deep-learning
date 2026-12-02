# L16: Deep Generative Model

Source: `lectures/CS5173_6073_Lecture16.pdf` (19 pages; text-extractable but the math is garbled, so equations were read from rendered pages)
Keywords: generative model, density estimation, explicit vs implicit density, PixelRNN, PixelCNN, masked convolution, autoencoder, variational autoencoder, VAE, ELBO, variational lower bound, KL divergence, reparameterization trick, latent variable
Use when: deriving or explaining the VAE ELBO, comparing PixelRNN/CNN vs VAE vs GAN, choosing the generative-model taxonomy terms, answering homework questions on autoencoders

Slide objective (p. 1): "generate data."

## Unsupervised learning (p. 2)
- Data: $x$ only, with no labels.
- Goal: learn some underlying hidden structure or patterns of the data.
- Examples: clustering, dimensionality reduction, some representation learning (autoencoders).

## Generative models (p. 3-4)
- Training data $\sim p_{data}(x)$. We want to learn $p_{model}(x)$ similar to $p_{data}(x)$. Generated samples are $\sim p_{model}(x)$ (p. 3).
- Generative modeling addresses **density estimation**, i.e., estimating the underlying distribution of the training data:
  - **Explicit density estimation**: explicitly define and solve for $p_{model}(x)$.
  - **Implicit density estimation**: learn a model that can sample from $p_{model}(x)$ without defining it.
- Taxonomy (p. 4):
  - Explicit density:
    - Tractable density: **PixelRNN/CNN**.
    - Approximate density, variational: **Variational autoencoder**.
    - Approximate density, Markov chain: Boltzmann machine.
  - Implicit density:
    - Markov chain: GSN.
    - Direct: **GAN** (see L17.2).

## PixelRNN/CNN (p. 5-7)
- A fully visible belief network and an explicit density model (p. 5).
- Use the chain rule to decompose the likelihood of an image $x$ into a product of 1-D distributions:
  $$p(x) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1})$$
  The left side is the likelihood of image $x$. Each factor is the probability of the $i$-th pixel value given all previous pixels, and a neural network models this complex distribution.
- Then **maximize the likelihood of the training data**.
- **PixelRNN** (van den Oord et al. 2016, p. 6):
  - Generates image pixels starting from the corner.
  - Models the dependency on previous pixels with an RNN (LSTM).
  - Sequential generation is **slow**.
- **PixelCNN** (van den Oord et al. 2016, p. 7):
  - Also generates pixels starting from the corner.
  - Models the dependency on previous pixels with a CNN over a context region, using a **mask kernel**.
  - Training maximizes the likelihood of the training images.
  - Faster than PixelRNN, but still slow (generation is still sequential).
  - 3x3 mask example on the slide (the center is the current pixel):
    ```
    1 1 1
    1 0 0
    0 0 0
    ```

## Variational autoencoder (VAE)
### Motivation (p. 8)
- PixelCNNs define a **tractable** density function and optimize the likelihood of the training data: $p_\theta(x) = \prod_{i=1}^{n} p_\theta(x_i \mid x_1, \dots, x_{i-1})$.
- VAEs define an **intractable** density function with a latent $z$:
  $$p_\theta(x) = \int p_\theta(z)\, p_\theta(x \mid z)\, dz$$
- This cannot be optimized directly, so we derive and optimize a **lower bound** on the likelihood instead.

### Autoencoder (p. 9-10)
- Training: $x \to$ encoder $\to$ latent $z \to$ decoder $\to \hat{x}$, with a reconstruction loss on $x - \hat{x}$.
- To use the learned representation: the encoder initializes a supervised model $x \to z \to \hat{y}$ with loss $y - \hat{y}$, and the encoder is fine-tuned jointly with the classifier (this links back to L15.1 pretraining).
- The latent captures factors of variation in the training data. Can we generate new images from an autoencoder? (p. 10). A plain AE has no distribution over $z$ to sample from, which motivates the VAE.

### Probabilistic model (p. 11-14)
- The VAE is a probabilistic spin on autoencoders that lets us sample from the model to generate data (p. 11).
- Assume the training data $\{x^{(i)}\}_{i=1}^{N}$ is generated from an underlying unobserved (latent) representation $z$.
  - First sample $z$ from the true prior $p_\theta(z)$, then sample $x$ from the true conditional $p_\theta(x \mid z^{(i)})$.
  - Intuition: $x$ is an image and $z$ is the latent factors used to generate $x$.
- We want to estimate the true parameters $\theta$ (p. 12). Representation choices:
  - The prior $p(z)$ is simple: a **Gaussian** (reasonable for latent attributes).
  - The conditional $p(x \mid z)$ is complex, so it is represented with a **neural network** (the decoder).
- Training by maximum likelihood is the problem (p. 13-14):
  - The data likelihood $p_\theta(x) = \int p_\theta(z)\, p_\theta(x \mid z)\, dz$ is intractable, because $p(x \mid z)$ cannot be computed for every $z$.
  - The posterior $p_\theta(z \mid x) = p_\theta(x \mid z)\, p_\theta(z) / p_\theta(x)$ is also intractable, because it needs $p_\theta(x)$.
  - **Solution**: define an encoder network $q_\phi(z \mid x)$ that approximates $p_\theta(z \mid x)$. This allows a tractable lower bound on the data likelihood that we can optimize.

### Encoder and decoder are probabilistic (p. 15)
- Encoder network $q_\phi(z \mid x)$: maps $x$ to $\mu_{z|x}$ and $\Sigma_{z|x}$, then $z$ is sampled from $z \mid x \sim \mathcal{N}(\mu_{z|x}, \Sigma_{z|x})$.
- Decoder network $p_\theta(x \mid z)$: maps $z$ to $\mu_{x|z}$ and $\Sigma_{x|z}$, then $x$ is sampled from $x \mid z \sim \mathcal{N}(\mu_{x|z}, \Sigma_{x|z})$.

### Deriving the ELBO (p. 16)
$$
\begin{aligned}
\log p_\theta(x^{(i)}) &= \mathbb{E}_{z \sim q_\phi(z|x^{(i)})}\big[\log p_\theta(x^{(i)})\big] \quad (p_\theta(x^{(i)}) \text{ does not depend on } z)\\
&= \mathbb{E}_z\left[\log \frac{p_\theta(x^{(i)} \mid z)\, p_\theta(z)}{p_\theta(z \mid x^{(i)})}\right] \quad \text{(Bayes' rule)}\\
&= \mathbb{E}_z\left[\log \frac{p_\theta(x^{(i)} \mid z)\, p_\theta(z)}{p_\theta(z \mid x^{(i)})} \cdot \frac{q_\phi(z \mid x^{(i)})}{q_\phi(z \mid x^{(i)})}\right] \quad \text{(multiply by 1)}\\
&= \mathbb{E}_z\big[\log p_\theta(x^{(i)} \mid z)\big] - \mathbb{E}_z\left[\log \frac{q_\phi(z \mid x^{(i)})}{p_\theta(z)}\right] + \mathbb{E}_z\left[\log \frac{q_\phi(z \mid x^{(i)})}{p_\theta(z \mid x^{(i)})}\right]\\
&= \mathbb{E}_z\big[\log p_\theta(x^{(i)} \mid z)\big] - D_{KL}\big(q_\phi(z \mid x^{(i)}) \,\|\, p_\theta(z)\big) + D_{KL}\big(q_\phi(z \mid x^{(i)}) \,\|\, p_\theta(z \mid x^{(i)})\big)
\end{aligned}
$$
- Term 1: the decoder network gives $p_\theta(x^{(i)} \mid z)$, so this term can be estimated **through sampling**.
- Term 2: the KL between Gaussians (encoder vs. $z$ prior) has a **nice closed-form solution**.
- Term 3: $p_\theta(z \mid x^{(i)})$ is intractable, so this term **cannot be computed**. It is $\ge 0$ because it is a KL divergence.

### ELBO and training objective (p. 17-18)
- Dropping term 3 ($\ge 0$) gives the **tractable lower bound** $\mathcal{L}(x^{(i)}, \theta, \phi)$:
  $$\mathcal{L}(x^{(i)}, \theta, \phi) = \underbrace{\mathbb{E}_z\big[\log p_\theta(x^{(i)} \mid z)\big]}_{\text{reconstruct input data}} - \underbrace{D_{KL}\big(q_\phi(z \mid x^{(i)}) \,\|\, p_\theta(z)\big)}_{\text{make approx. posterior close to prior}}$$
- **Variational lower bound (ELBO)**: $\log p_\theta(x^{(i)}) \ge \mathcal{L}(x^{(i)}, \theta, \phi)$.
- **Training**: maximize the likelihood lower bound, $\theta^*, \phi^* = \arg\max_{\theta, \phi} \sum_i \mathcal{L}(x^{(i)}, \theta, \phi)$.
- p. 18 maps the terms onto the networks:
  - The first term means "maximize likelihood of original input data / reconstruct". It uses the decoder output $\hat{x}$.
  - The KL term uses the encoder outputs $\mu_{z|x}, \Sigma_{z|x}$.

### Computation graph (p. 19)
- $x \to q$ (encoder, params $\varphi$) $\to \mu_x, \Sigma_x$.
- The **reparameterization trick for differentiability** combines noise $\varepsilon$ with $\mu_x, \Sigma_x$ to form $z$.
- $z \to p$ (decoder, params $\theta$) $\to x_r$.
- Loss $L$ = **MSE**$(x, x_r)$ plus a $-\mathrm{KL}$ term **computed analytically** from $\mu_x, \Sigma_x$.

## Slide typos and gotchas
- p. 17: "$\theta^*, \phi^* \ge \arg\max$" should be "$=$". The slide also omits the sum over training examples $i$.
- p. 18: the decoder $p_\theta(x \mid z)$ is mislabeled "Encoder network". Only $q_\phi(z \mid x)$ is the encoder.
- p. 11-13: the prior is written $p_\theta(z)$, but it is a fixed $\mathcal{N}(0, I)$ with no learned parameters. The $\theta$ subscript is just carried notation.
- p. 16 notation: $\mathbb{E}_z$ always means $\mathbb{E}_{z \sim q_\phi(z|x^{(i)})}$. Superscripts $x^i$ on the slides are example indices $x^{(i)}$ (Goodfellow notation), not powers.
- p. 19 labels the loss "MSE" and "$-$KL". The MSE corresponds to $-\log p_\theta(x \mid z)$ under a fixed-variance Gaussian decoder. Since training **minimizes** loss $= -\mathcal{L}$, the KL enters the minimized loss with a plus sign.

## Beyond the slides
- (Not on slides) Reparameterization: $z = \mu + \sigma \odot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$, so gradients flow to $\phi$ through $\mu, \sigma$.
- (Not on slides) Closed-form KL for a diagonal Gaussian vs. $\mathcal{N}(0, I)$, with latent dimension $J$:
  $$D_{KL} = -\tfrac{1}{2} \sum_{j=1}^{J} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$
  - In practice the encoder outputs $\log \sigma^2$ for numerical stability.
- (Not on slides) To generate at test time, sample $z \sim \mathcal{N}(0, I)$ and run only the decoder.
