# L18: Diffusion

Source: `lectures/CS5173_6073_Lecture18.pdf` (13 pages; text-extractable except equations, which were read from rendered pages)
Keywords: diffusion model, DDPM, denoising, forward process, reverse process, backward process, Markov chain, noise schedule, beta schedule, ELBO, KL divergence, generative model, VAE vs GAN vs diffusion, noise prediction
Use when: explaining DDPM forward/backward processes, writing the sampling step or training loss, comparing diffusion with GANs/VAEs

## Generative models (p. 1-3)
- Objective of the lecture: generate data (p. 1).
- Three generative families (p. 2):
  - VAE: maximize a variational lower bound.
  - GAN: minmax two-player game.
  - Diffusion models: gradually add Gaussian noise, then reverse.
- Physical analogy (p. 3): diffusion is "the movement of particles or molecules from an area of high concentration to an area of low concentration, driven by a gradient in concentration" (figure: clustered dye spreads uniformly through water).

## Diffusion models (p. 4-5)
- A class of probabilistic generative models that turn noise into a representative data sample (p. 4).
- History (p. 4): first introduced by Sohl-Dickstein et al., 2015, "Deep Unsupervised Learning using Nonequilibrium Thermodynamics"; popularized by Ho et al., 2020, "Denoising Diffusion Probabilistic Models"; many follow-ups after 2020.
- Goal: learn a diffusion process that generates the probability distribution of a given dataset (p. 5).
- Three major components (p. 5):
  1. Forward process: slowly destroys the structure in the data distribution.
  2. Reverse process: reverses the diffusion to restore structure in the data.
  3. Sampling procedure: generates new data.
- Examples (p. 5): denoising diffusion probabilistic models, noise-conditioned score networks, stochastic differential equations.

## DDPM (p. 6)
- Ho, Jain, Abbeel, NeurIPS 2020.
- Figure (paper's Fig. 2): directed graphical model $x_T \to \cdots \to x_t \to x_{t-1} \to \cdots \to x_0$. The learned reverse step is $p_\theta(x_{t-1} \mid x_t)$ (solid arrow, pure noise toward a face image); the fixed forward step is $q(x_t \mid x_{t-1})$ (dashed arrow, back toward noise).
- Note: this figure uses the paper's $t-1 / t$ indexing; the following slides switch to $t / t+1$ (see gotchas).

## DDPM forward process (p. 7)
- Noise is sampled from a Gaussian distribution and added to a sample image at each timestep of a Markov chain.
- Given an image $x$ and noise $\epsilon \sim \mathcal{N}(\mu, I)$ (as written on the slide), with a Markov chain of $T$ timesteps:
$$q(x_{t+1} \mid x_t) = \mathcal{N}\!\left(x_{t+1};\ \sqrt{1-\beta_{t+1}}\,x_t,\ \beta_{t+1} I\right)$$
- $\beta$ is a sequence of scheduled values defined by two hyperparameters, $\beta_{min}$ and $\beta_{max}$.
- Markov property: the next timestep depends only on the immediately previous timestep.

## DDPM backward (reverse) process (p. 8-9)
- The opposite of the forward process (p. 8). Start from $x_{T-1} \sim \mathcal{N}(\mu, I)$ and convert it to $x_0$.
- A neural network predicts the noise; the predicted noise is removed from the image at the given timestep.
- Reverse transition:
$$p(x_t \mid x_{t+1}) = \mathcal{N}\!\left(x_t;\ \mu(x_{t+1}, t+1),\ \Sigma(x_{t+1}, t+1)^2\right)$$
  where $\mu(x_{t+1}, t+1)$ and $\sigma(x_{t+1}, t+1)^2$ are called "mean and variance of the predicted noise".
- Sampling step, i.e. $x_t$ given $x_{t+1}$ (p. 9). The noise being removed is the noise the model predicts, $\epsilon(x_{t+1}, t+1)$:
$$x_t = \frac{1}{\sqrt{\alpha_{t+1}}}\left(x_{t+1} - \frac{1-\alpha_{t+1}}{\sqrt{1-\hat{\alpha}_{t+1}}}\,\epsilon(x_{t+1}, t+1)\right) + \sigma_{t+1} Z$$
  where $\sigma_t = \sqrt{\beta_t}$ (standard deviation of the noise) and $Z \sim \mathcal{N}(\mu, I)$.

## Training objective and loss (p. 10-11)
- Maximize the log-likelihood that the sample produced at the end of the reverse process, $x_0$, belongs to the original data distribution (p. 10):
$$p_\theta(x_0) := \int p_\theta(x_{0:T})\,dx_{1:T}$$
- This integral is intractable, so minimize the negative evidence lower bound (ELBO):
$$\mathbb{E}[-\log p_\theta(x_0)] \le \mathbb{E}_q\!\left[-\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\right] = \mathbb{E}_q\!\left[-\log p(x_T) - \sum_{t \ge 1} \log \frac{p_\theta(x_{t-1} \mid x_t)}{q(x_t \mid x_{t-1})}\right]$$
  (The slide shows an Andrew Ng "don't worry about it if you don't understand" meme here: the derivation is not examined in detail.)
- The bound decomposes into three terms (p. 11):
$$\mathbb{E}_q\!\left[L_T + \sum_{t>1} L_{t-1} + L_0\right]$$
  - $L_T = D_{KL}\big(q(x_T \mid x_0) \,\|\, p(x_T)\big)$: **struck out on the slide**. It has no learnable parameters ($q$ is fixed, $p(x_T)$ is a standard Gaussian), so it is a constant.
  - $L_0 = -\log p_\theta(x_0 \mid x_1)$: **struck out on the slide** (dropped/ignored in practice).
  - $L_{t-1} = D_{KL}\big(q(x_{t-1} \mid x_t, x_0) \,\|\, p_\theta(x_{t-1} \mid x_t)\big)$: **highlighted in red**; this is the term actually trained. The network's reverse step is matched to the tractable forward posterior conditioned on $x_0$.
- The loss slide reverts to the paper's $t-1 / t$ indexing.

## Comparison with GANs (p. 12)
- Training and generation are generally more stable than GANs.
- A GAN generator produces an image from pure noise in a single step; diffusion denoises over many steps.
- Diffusion has just one model (no separate discriminator).
- The dimension of the image stays the same throughout the diffusion process (no latent bottleneck as in a VAE).

## Well-known diffusion image generators (p. 13)
- Text-to-image examples: "Cyberpunk world, neon lights, rainy weather, acrylic"; "A man walking on a rainy night with back to the camera, reflections in a water puddle, fog, 80mm".

## Slide typos and gotchas
- Indexing: p. 6 and p. 10-11 use the paper's $x_{t-1} / x_t$; p. 7-9 use $x_t / x_{t+1}$ (forward $q(x_{t+1} \mid x_t)$, reverse $p(x_t \mid x_{t+1})$, network input $(x_{t+1}, t+1)$). Same model, shifted index. When following course notation for forward/sampling equations, keep $t+1$.
- $\epsilon \sim \mathcal{N}(\mu, I)$ and $Z \sim \mathcal{N}(\mu, I)$ on the slides should be $\mathcal{N}(0, I)$.
- p. 8 says the reverse chain starts at $x_{T-1}$; with the DDPM figure (p. 6) it starts at $x_T \sim \mathcal{N}(0, I)$ (with $T$ steps indexed $0..T-1$ the slide's version is self-consistent; just be explicit).
- p. 8 writes the covariance as $\Sigma(\cdot)^2$ then calls it $\sigma(\cdot)^2$; and $\mu, \sigma$ are the mean/variance of the reverse distribution $p(x_t \mid x_{t+1})$, not "of the predicted noise".
- $\alpha$ and $\hat{\alpha}$ (p. 9) are never defined on the slides: $\alpha_t = 1-\beta_t$ and $\hat{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ (usually written $\bar{\alpha}_t$). So $1-\alpha_{t+1} = \beta_{t+1}$.
- p. 10 writes $q_\theta(x_{1:T} \mid x_0)$; the forward process has no learnable parameters, so it is just $q$. "$x_0{:}T$" means $x_{0:T}$.
- p. 11 writes $L_T$ with lowercase $X_t$ and the sum as $t>1$ while p. 10 uses $t \ge 1$; the $t=1$ term is $L_0$, so $t>1$ in the decomposition is correct.

## Beyond the slides
- (Not on slides) Closed-form forward marginal, which lets training jump straight to any timestep without simulating the chain:
$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t) I\right), \qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ \epsilon \sim \mathcal{N}(0, I)$$
- (Not on slides) Simplified DDPM loss (Ho et al.): with the Gaussian parameterization, $L_{t-1}$ reduces (up to weighting) to noise-prediction MSE, and DDPM trains on
$$L_{simple}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\left[\left\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\right)\right\|^2\right], \quad t \sim \text{Uniform}\{1..T\}$$
- (Not on slides) DDPM defaults: $T = 1000$, linear schedule $\beta_1 = 10^{-4}$ to $\beta_T = 0.02$; $\epsilon_\theta$ is a U-Net with a timestep embedding. $\sigma_t^2 = \beta_t$ is one of two choices in the paper (the other is the posterior variance $\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$).
