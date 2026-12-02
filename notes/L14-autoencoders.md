# L14: Autoencoders

Source: `lectures/CS5173_6073_Lecture14.pdf` (16 pages; text-extractable but formulas lost, read from rendered pages)
Keywords: autoencoder, encoder, decoder, latent code, reconstruction loss, undercomplete, overcomplete, trivial identity, sparse autoencoder, k-sparse, denoising autoencoder, contractive autoencoder, Jacobian Frobenius norm, variational autoencoder, VAE, anomaly detection, dimensionality reduction, PCA, seq2seq
Use when: explaining autoencoder variants and their losses, choosing a regularizer for an AE, using reconstruction error for anomaly detection, encoder-decoder framing

Object (p. 1): unsupervised learning, underlying features.

## Structure of an autoencoder (p. 2)
- Can be used for unsupervised learning; goal is to learn efficient representations and structure in data.
- Two components: **encoder** $f(w_f, x)$ producing code $x_f$, and **decoder** $g(w_g, \cdot)$ producing reconstruction $\tilde{x}$, compared with $x$.
- Loss as on the slide (linear encoder/decoder):
$$\min_{w} \frac{1}{2} \sum_n \| w_f w_g x - x \|_2^2$$

## Uses (p. 3)
- Data compression, data denoising, sparse representation, data generation.

## Compression and trivial identity (p. 4-5)
- Encoder/decoder can be linear or non-linear; the AE can be undercomplete or overcomplete. Danger: learning the **trivial identity** (p. 4).
- **Undercomplete** (p. 5): $x_f$ has lower dimension than $x$; $f$ and $g$ have low capacity (e.g. linear); must discard some information in $x_f$.
- **Overcomplete** (p. 5): $x_f$ has higher dimension than $x$; must be regularized.

## Regularized autoencoders (p. 6)
- Sparse autoencoders, denoising autoencoders, autoencoders with dropout on the hidden layer, contractive autoencoders.

## Sparse autoencoder (p. 7-8)
- Limit capacity by adding a term that regularizes the code, restricting the number of activations (p. 7).
- **k-sparse autoencoder**: keep only the top-k activations by magnitude:
$$f(x_1, \dots, x_n) = (x_1 b_1, \dots, x_n b_n), \quad b_i = 1 \text{ if } |x_i| \text{ ranks in top } k, \text{ else } 0$$
- Or add a regularization term to the loss ($\theta$ encoder, $\phi$ decoder parameters):
$$\min_{\theta, \phi} L(\theta, \phi) + \lambda L_{\text{sparsity}}(\theta, \phi)$$
  where $\lambda$ sets how much sparsity to enforce.
- Application (p. 8): ASD-SAENet (Almuqhim & Saeed, 2021), sparse AE on fMRI brain connectivity; the bottleneck code $z_1 \dots z_m$ feeds a DNN classifier (ASD vs. typical control) or is used for clustering.

## Denoising autoencoder (p. 9-10)
- Feed a noisy version of $x$: the representation should be robust to noise (p. 9).
  - Noise process $p(\tilde{x} \mid x)$ produces corrupted $\tilde{x}$.
  - Reconstruction $\hat{x}$ is computed from $\tilde{x}$.
  - **Loss compares $\hat{x}$ with the clean $x$.**
  - Adding noise forces the model to learn the structure of the input distribution and a meaningful representation.
  - Figure: noisy MNIST "4" -> encoder -> latent space -> decoder -> clean "4".
- Applications (p. 10): image denoising (brain MRI); **anomaly detection**: reconstruct inputs and flag those with significant reconstruction error.

## Contractive autoencoder (p. 11)
- Make the AE robust to small changes in the training data by adding a contractive loss:
$$\min_{\theta, \phi} L(\theta, \phi) + \lambda L_{\text{contractive}}(\theta, \phi), \qquad L_{\text{contractive}}(\theta, \phi) = \left\| \frac{\partial f(x)}{\partial x} \right\|_F^2$$
  the (expected) squared Frobenius norm of the Jacobian of the encoder activations w.r.t. the input; $\lambda$ sets how much contractiveness to enforce.

## Variational autoencoder (p. 12)
- Belongs to the family of variational Bayesian methods.
- Architecture similar to a basic AE but with different goals.
- The latent space is a mixture of distributions instead of a fixed vector.

## Applications (p. 13-16)
- Dimensionality reduction (p. 13): 2-D projections, PCA vs. linear autoencoder, side by side (similar class separation).
- Image and audio compression (p. 14): encoder -> compressed data -> decoder.
- Drug discovery (p. 15): Liang, ..., Jun Bai, BIBM 2024: encode a protein sequence $x_i$ with $f(\cdot)$ to an embedding, add noise $\delta$ (random shift $+\beta$, scaled by $\alpha + \lfloor \tau / \tau_{\text{thresh}} \rfloor$), decode with $g(\cdot)$ into an analogue sequence $\hat{y}$; if the sequence is a duplicate, increase $\tau$ and retry.
- Machine translator (p. 16): seq2seq encoder RNN over embedded "He loved to eat ." -> context vector S -> decoder RNN with softmax outputs "Er liebte zu essen ." (decoder input starts with NULL and then the previous output word).

## Slide typos and gotchas
- p. 2 loss $\| w_f w_g x - x \|$ applies the decoder weights first in product order; with column vectors the reconstruction is $w_g w_f x$. It is the linear AE case only.
- p. 2 and p. 4 write the decoder as $g(w_g, x)$; its input is actually the code $x_f$.
- p. 9 uses $\hat{x}$ for the reconstruction while p. 2 and p. 4 use $\tilde{x}$; in the denoising slide $\tilde{x}$ is the corrupted input.
- p. 7 says "regularize the code for being larger"; meaning penalize large/many activations.

## Beyond the slides
- (Not on slides) Common $L_{\text{sparsity}}$: L1 on the code, $\sum_j |h_j|$, or the KL penalty $\sum_j \mathrm{KL}(\rho \| \hat{\rho}_j)$ between a target activation rate $\rho$ and the mean activation $\hat{\rho}_j$.
- (Not on slides) A linear AE with MSE loss spans the same subspace as PCA, which is why p. 13's plots look alike.
- (Not on slides) VAE loss (ELBO): $\mathbb{E}_{q_\phi(z|x)}[-\log p_\theta(x|z)] + \mathrm{KL}(q_\phi(z|x) \| p(z))$, with $q_\phi(z|x) = N(\mu, \sigma^2 I)$ and the reparameterization $z = \mu + \sigma \odot \epsilon$, $\epsilon \sim N(0, I)$. Technically each latent is a single Gaussian per input; the aggregate over the dataset is the "mixture".

## Project relevance
- The encoder-decoder pattern (p. 2, p. 16) is how fusion detectors are built: modality-specific encoders (image backbone, LiDAR voxel/pillar encoder) produce latent features that a shared decoder/head consumes; masked/denoising reconstruction is also a common self-supervised pretraining objective for LiDAR and camera backbones.
