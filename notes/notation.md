# Course notation (Goodfellow)

Source: `lectures/Notation.pdf` (1 page; image-only, read from rendered page). Condensed version of the notation section of Goodfellow, Bengio, Courville, "Deep Learning" (2016).

## 1. Numbers and arrays
| Symbol | Meaning |
|---|---|
| $a$ | scalar (integer or real) |
| $\mathrm{A}$ (upright) | scalar constant |
| $\boldsymbol{a}$ | vector |
| $\boldsymbol{A}$ | matrix |
| $\mathsf{A}$ (bold sans) | tensor |
| $\boldsymbol{I}_n$ | $n\times n$ identity matrix |
| $\boldsymbol{D}$ | diagonal matrix |
| $\mathrm{diag}(\boldsymbol{a})$ | square diagonal matrix with diagonal $\boldsymbol{a}$ |
| $\mathrm{a}$, $\mathbf{a}$, $\mathbf{A}$ (upright) | scalar / vector / matrix-valued random variable |

## 2. Sets and graphs
| Symbol | Meaning |
|---|---|
| $\mathbb{A}$ | a set |
| $\mathbb{R}$ | real numbers |
| $\{0,1\}$; $\{0,1,\ldots,n\}$ | set of 0 and 1; integers 0 to $n$ |
| $[a,b]$ | real interval including $a$ and $b$ |
| $(a,b]$ | real interval excluding $a$, including $b$ |
| $\mathbb{A}\setminus\mathbb{B}$ | set subtraction (elements of $\mathbb{A}$ not in $\mathbb{B}$) |
| $\mathcal{G}$ | graph; vertex $\mathbf{x}^{(i)}$ is a random variable, edge = conditional dependency (directed) or correlation (undirected) |
| $Pa(\mathbf{x}^{(i)})$ | parents of vertex $\mathbf{x}^{(i)}$ in $\mathcal{G}$ |

## 3. Indexing
| Symbol | Meaning |
|---|---|
| $a_i$ | element $i$ of vector $\boldsymbol{a}$ (indexing starts at **1**) |
| $a_{-i}$ | all elements of $\boldsymbol{a}$ except $i$ |
| $A_{i,j}$ | element $(i,j)$ of $\boldsymbol{A}$ |
| $\boldsymbol{A}_{i,:}$ | row $i$ of $\boldsymbol{A}$ |
| $\boldsymbol{A}_{:,i}$ | column $i$ of $\boldsymbol{A}$ |
| $\mathsf{A}_{i,j,k}$ | element $(i,j,k)$ of a 3-D tensor |
| $\mathsf{A}_{:,:,i}$ | 2-D slice of a 3-D tensor |
| $\mathrm{a}_i$ | element $i$ of random vector $\mathbf{a}$ |

## 4. Linear algebra
| Symbol | Meaning |
|---|---|
| $\boldsymbol{A}^\top$ | transpose |
| $\boldsymbol{A}^+$ | Moore-Penrose pseudo-inverse |
| $\boldsymbol{A}\odot\boldsymbol{B}$ | element-wise (Hadamard) product |
| $\det(\boldsymbol{A})$ | determinant |
| $\mathrm{tr}(\boldsymbol{A})$ | trace |
| $\boldsymbol{e}^{(i)}$ | $i$-th standard basis vector (one-hot) |

## 5. Calculus
| Symbol | Meaning |
|---|---|
| $f'(a)$ or $\frac{df}{dx}(a)$ | derivative of $f:\mathbb{R}\to\mathbb{R}$ at $a$ |
| $\frac{\partial f}{\partial x_i}(\boldsymbol{a})$ | partial derivative of $f:\mathbb{R}^n\to\mathbb{R}$ w.r.t. $x_i$ at $\boldsymbol{a}$ |
| $\nabla f(\boldsymbol{a})\in\mathbb{R}^n$ | gradient of $f:\mathbb{R}^n\to\mathbb{R}$ at $\boldsymbol{a}$ |
| $\nabla f(\boldsymbol{A})\in\mathbb{R}^{m\times n}$ | matrix derivative of $f:\mathbb{R}^{m\times n}\to\mathbb{R}$ |
| $\nabla f(\mathsf{A})$ | tensor derivative of $f$ at $\mathsf{A}$ |
| $\boldsymbol{J}(\boldsymbol{f})(\boldsymbol{a})\in\mathbb{R}^{m\times n}$ | Jacobian of $\boldsymbol{f}:\mathbb{R}^n\to\mathbb{R}^m$ at $\boldsymbol{a}$ |
| $\nabla^2 f(\boldsymbol{a})$ or $\boldsymbol{H}(f)(\boldsymbol{a})\in\mathbb{R}^{n\times n}$ | Hessian of $f:\mathbb{R}^n\to\mathbb{R}$ at $\boldsymbol{a}$ |
| $\int f(\boldsymbol{x})d\boldsymbol{x}$; $\int_{\mathbb{S}} f(\boldsymbol{x})d\boldsymbol{x}$ | definite integral over the whole domain; over set $\mathbb{S}$ |

## 6. Probability and information theory
| Symbol | Meaning |
|---|---|
| $\mathrm{a}\perp\mathrm{b}$; $\mathrm{a}\perp\mathrm{b}\mid\mathrm{c}$ | independent; conditionally independent given c |
| $\Pr(\mathrm{a}\mid\mathrm{b})$ | shorthand for $\Pr(\mathrm{a}=a\mid\mathrm{b}=b)$ |
| $P_{\mathrm{a}}(a)$ | PMF of discrete random variable a |
| $p_{\mathrm{a}}(a)$ | PDF of continuous random variable a |
| $P(\mathrm{a}=a)$ | either $P_{\mathrm{a}}(a)$ or $p_{\mathrm{a}}(a)$ |
| $P(\theta)$ | distribution parametrized by $\theta$ |
| $\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\Sigma})$ | Gaussian with mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ |
| $\mathrm{x}\sim P(\theta)$ | x has distribution $P$ |
| $\mathbb{E}_{\mathrm{x}\sim P}[f(x)]$ | expectation of $f(x)$ w.r.t. $P$ |
| $\mathrm{Var}[f(x)]$; $\mathrm{Cov}[f(x),g(x)]$ | variance; covariance |
| $H(\mathrm{x})$ | Shannon entropy |
| $D_{\mathrm{KL}}(P\Vert Q)$ | KL divergence from $Q$ to $P$ |

## 7. Functions
| Symbol | Meaning |
|---|---|
| $f:\mathbb{A}\to\mathbb{B}$ | function with domain $\mathbb{A}$, range $\mathbb{B}$ |
| $f\circ g$ | composition |
| $f(\boldsymbol{x};\theta)$ | function of $\boldsymbol{x}$ parametrized by $\theta$ ($\theta$ sometimes omitted) |
| $\ln x$ | natural log |
| $\sigma(x)$ | logistic sigmoid $(1+\exp(-x))^{-1}$ |
| $\zeta(x)$ | softplus $\ln(1+\exp(x))$ |
| $\Vert\boldsymbol{x}\Vert_p$; $\Vert\boldsymbol{x}\Vert$ | $L^p$ norm; $L^2$ norm |
| $x^+$ | positive part, $\max(0,x)$ (= ReLU) |
| $\mathbf{1}(x;\text{cond})$ | indicator: 1 if condition true, else 0 |
| $g[f;x]$ | functional mapping $f$ to $f(x)$ |

Scalar functions applied to arrays act element-wise: if $\mathsf{C}=\sigma(\mathsf{X})$ then $\mathsf{C}_{i,j,k}=\sigma(\mathsf{X}_{i,j,k})$.

## 8. Datasets and machine learning
| Symbol | Meaning |
|---|---|
| $\mathbb{X}$ | set of training examples |
| $N$ | size of $\mathbb{X}$ |
| $(\boldsymbol{x}^{(i)}, \boldsymbol{y}^{(i)})$ | $i$-th example pair (supervised) |
| $\boldsymbol{x}^{(i)}$ | $i$-th example (unsupervised) |
| $D$ | dimension of a data point $\boldsymbol{x}^{(i)}$ |
| $K$ | dimension of a label $\boldsymbol{y}^{(i)}$ |
| $\boldsymbol{X}\in\mathbb{R}^{N\times D}$ | design matrix; row $\boldsymbol{X}_{i,:}$ is $\boldsymbol{x}^{(i)}$ |
| $P(\mathbf{x},\mathbf{y})$ | data-generating distribution |
| $\mathbb{F}$ | hypothesis space of functions to be learnt (a model) |
| $C[f]$ | cost functional of $f\in\mathbb{F}$ |
| $C(\theta)$ | cost function of $\theta$ parametrizing $f\in\mathbb{F}$ |
| $(\boldsymbol{x}', \boldsymbol{y}')$ | a testing pair |
| $\hat{\boldsymbol{y}}$ | label predicted by $f$: $\hat{\boldsymbol{y}}=f(\boldsymbol{x}')$ |

## How the slides actually write it (L02-L05)
| Concept | Slides write | Where | Goodfellow-sheet equivalent |
|---|---|---|---|
| Model / hypothesis | $y = g(\boldsymbol{x};\boldsymbol{W})$ | L02 p. 9 | $f(\boldsymbol{x};\theta)$ |
| Network as approximator | $y=f^*(\boldsymbol{x})$, learned $y=f(\boldsymbol{x};\theta)$ | L05 p. 2 | same |
| Hypothesis class | $\mathcal{H}$ with $\hat h, h^*, c$ (L02 p. 10); $G$ in $\arg\min_{g\in G}$ (L02 p. 13) | L02 | $\mathbb{F}$ |
| Risk | $R(g)=E[L(g(\boldsymbol{x}),y)]$ | L02 p. 13 | $C[f]$, $\mathbb{E}_{P(\mathbf{x},\mathbf{y})}$ |
| SRM objective | $E_{train}+\beta H(\boldsymbol{W})$ | L02 p. 14 | $J(\theta)+\lambda\Omega(\theta)$ (book body) |
| Linear model | $\hat y = \boldsymbol{X}\boldsymbol{w}+b$; per-example $\boldsymbol{w}^\top\boldsymbol{x}^{(i)}+b$ | L04 pp. 5, 7 | same, $\boldsymbol{X}\in\mathbb{R}^{N\times D}$ |
| Per-example loss / cost | $l^{(i)}(\boldsymbol{w},b)$; cost $J(w)$ | L04 pp. 6-8 | $C(\theta)$ |
| Minibatch, learning rate | $\mathcal{B}_t$, $\vert\mathcal{B}\vert$, $\eta$; gradient as $\partial_{\boldsymbol{w}}$ | L04 pp. 6-7 | $\nabla_\theta$ (book body uses $\epsilon$ for LR) |
| Probability | $P(x)$, $P(x,y)$, $P(x\mid y)$ for both PMF and PDF, plain italic $x$ | L03 pp. 9-12 | $P$ (mass) vs $p$ (density), upright $\mathrm{x}$ for random variables |
| Norms, products | $\Vert\boldsymbol{x}\Vert_p$, $\boldsymbol{x}^T\boldsymbol{y}$, $A\odot B$, $C_{i,j}=\sum_k A_{i,k}B_{k,j}$ | L03 pp. 2-4 | same |
| Depth | $L$ layers = $L-1$ representation (hidden) layers + output | L05 p. 5 | — |
| Activations | $\mathrm{ReLU}(x)=\max(x,0)$, $\mathrm{Sigmoid}(x)$, $\mathrm{Tanh}(x)$, $\mathrm{Softmax}(x)$ | L05 p. 7 | $x^+$, $\sigma(x)$ |
| Backprop quantities | pre-activation $a$, activation $h$, $dh/da$ | `lectures/backpropgate Notes (1).pdf` | — |

Notes:
- L02-L05 never write per-layer $H^{(l)}/A^{(l)}$ matrices or error terms $\delta^{(l)}$ / $\delta^L$; those come with the backprop treatment outside these decks. If you use them, define them: $A^{(l)} = H^{(l-1)}W^{(l)}+b^{(l)}$, $H^{(l)}=\sigma(A^{(l)})$, $\delta^{(l)} = \partial J/\partial A^{(l)}$, with $\delta^{L}$ at the output layer.
- Symbol collisions: $H$ is a regularizer in L02 (SRM), entropy on this sheet, the Hessian $\boldsymbol{H}(f)$ on this sheet, and a hidden-layer activation in backprop. $L$ is the loss in L02 but the number of layers in L05. Always say which one.
