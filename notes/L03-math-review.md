# L03: Math Review

Source: `lectures/CS5173_6073_Lecture3.pdf` (15 pages; text-extractable but equations missing, read from rendered pages)
Keywords: matrix multiplication, Hadamard product, element-wise product, dot product, transpose, Lp norm, L2 norm, Euclidean norm, random variable, PMF, PDF, joint probability, marginal probability, conditional probability, chain rule of probability, Bernoulli, Gaussian
Use when: checking matrix/vector identities or norm definitions in course notation, writing joint/marginal/conditional probabilities or the chain rule, recalling which distributions the course lists

Objective (p. 1): matrix and probability.

## Matrices (pp. 2-3)
- Objects listed: scalar ("Scatter" on slide), vector, matrix.
- Matrix multiplication: $C = AB$ with
$$C_{i,j} = \sum_k A_{i,k} B_{k,j}$$
- Element-wise (Hadamard) product: $C = A \odot B$, i.e. $C_{i,j} = A_{i,j} B_{i,j}$.
- Dot product of two same-dimension vectors $\boldsymbol{x}, \boldsymbol{y}$ is the matrix product $\boldsymbol{x}^T\boldsymbol{y} = \boldsymbol{y}^T\boldsymbol{x}$.
- Properties (p. 3), as printed:
  - $A(B + C) = AB + BC$ (typo; correct is $AB + AC$, see gotchas)
  - $A(BC) = (AB)C$
  - $(AB)^T = B^T A^T$

## Norms (p. 4)
- A norm measures the size of a vector. The $L^p$ norm:
$$\|\boldsymbol{x}\|_p = \left(\sum_i |x_i|^p\right)^{1/p}, \quad p \in \mathbb{R},\ p \ge 1$$
- Norms map vectors to non-negative values; the norm of $\boldsymbol{x}$ measures the distance from the origin to the point $\boldsymbol{x}$.
- $L^2$ is the Euclidean distance from the origin to $\boldsymbol{x}$.
- Squared $L^2$ is often used to measure vector size and is computed as $\boldsymbol{x}^T\boldsymbol{x}$.
- Recap (L05 p. 10): dot product = "inner product or projection product", measures how closely two vectors align.

## Probability (pp. 5-8)
- Probability handles uncertainty and stochastic (non-deterministic) quantities (p. 5). Sources of uncertainty: inherent stochasticity of the system being modeled, incomplete observability, incomplete modeling.
- **Random variable** (p. 6): a variable that can take on different values randomly. Discrete: finite or countably infinite number of states. Continuous: associated with a real value. (Die image; "x?")
- Discrete vs continuous table (p. 7):

| Basis | Discrete | Continuous |
|---|---|---|
| Meaning | assumes a finite number of isolated values | assumes infinitely many different values |
| Range of specified number | complete | incomplete |
| Values | obtained by counting | obtained by measuring |
| Classification | non-overlapping | overlapping |
| Assumes | distinct or separate values | any value between two values |
| Represented by | isolated points | connected points |

- **Probability distribution** (p. 8): description of how likely a random variable (or set of them) is to take each of its possible states.
  - Discrete variables: **probability mass function (PMF)**. A PMF can act on many variables at once; a distribution over many variables is a **joint probability distribution**.
  - Continuous variables: **probability density function (PDF)**.

## Marginal, joint, conditional (pp. 9-11)
- **Marginal** (p. 9): distribution over a subset of the variables; describes that single event only. For discrete $x, y$ with known $P(x, y)$:
$$P(x) = \sum_y P(x, y) = \sum_y P(x \mid y) P(y)$$
- **Joint** (p. 10): $P(x, y)$, probability of $x$ and $y$ both occurring (intersection of events).
  - Independent: $P(x, y) = P(x)P(y)$
  - Dependent: $P(x, y) = P(x)P(y \mid x)$
- **Conditional** (p. 11): $P(x \mid y)$, probability of $x$ given that $y$ occurs. Correct form:
$$P(x \mid y) = \frac{P(x, y)}{P(y)}, \quad \text{defined only when } P(y) > 0$$
(the slide prints a wrong version; see gotchas).

## Chain rule of conditional probability (p. 12)
- Any joint distribution over many random variables decomposes into conditional distributions over one variable each.
- $P(a, b, c) = P(a \mid b, c)\,P(b, c)$; $P(b, c) = P(b \mid c)\,P(c)$; so $P(a, b, c) = ?$ (in-class exercise; answer: $P(a \mid b, c)\,P(b \mid c)\,P(c)$).
- General form (corrected):
$$P(x_1, \ldots, x_n) = P(x_1) \prod_{i=2}^{n} P(x_i \mid x_1, \ldots, x_{i-1})$$

## Common probability distributions (p. 13)
Listed only (no formulas on the slide): Bernoulli (discrete), Multinoulli (discrete), Gaussian (continuous), Exponential and Laplace (continuous), Dirac and empirical distribution, mixtures of distributions.

Pages 14-15 are the title slides of L04 (Linear Regression) and L05 (Deep Feedforward Networks).

## Slide typos and gotchas
- p. 3: $A(B+C) = AB + BC$ is wrong; distributivity is $A(B+C) = AB + AC$.
- p. 4: "$L^2$ is commonly used in ML when the difference between zero and nonzero elements is very important" is wrong; in Goodfellow (sec. 2.5) that sentence is about the **$L^1$** norm. $L^2$ (squared) grows very slowly near zero, so it does not separate zero from small nonzero values.
- p. 11: slide prints $P(x \mid y) = \frac{P(y, x)}{P(x)}$, "defined only when $P(x) > 0$". The denominator and the condition must be $P(y)$.
- p. 12: slide prints $P(x_i \mid x_i, \ldots, x_{n-1})$; the conditioning set must be $x_1, \ldots, x_{i-1}$.
- p. 2: "Scatter" means scalar; "Eelement-wise" is a typo.
- Course uses $P(\cdot)$ for both PMF and PDF; Goodfellow distinguishes $P$ (mass) and $p$ (density).

## Beyond the slides
- (Not on slides) Formulas for the listed distributions: Bernoulli $P(x=1)=\phi$, $P(x)=\phi^x(1-\phi)^{1-x}$; Gaussian $\mathcal{N}(x;\mu,\sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$; Laplace $\frac{1}{2b}\exp(-|x-\mu|/b)$; empirical $\hat p(\boldsymbol{x}) = \frac1m\sum_i \delta(\boldsymbol{x}-\boldsymbol{x}^{(i)})$.
- (Not on slides) $L^1$: $\|\boldsymbol{x}\|_1=\sum_i|x_i|$; max norm $\|\boldsymbol{x}\|_\infty = \max_i |x_i|$; Frobenius $\|A\|_F=\sqrt{\sum_{i,j}A_{i,j}^2}$.
- (Not on slides) Bayes' rule: $P(x \mid y) = \frac{P(y \mid x)P(x)}{P(y)}$.

## Project relevance
- Hadamard product and matrix multiply are the core of attention/fusion blocks (e.g. element-wise gating of camera and LiDAR BEV features); $L^1$/$L^2$ norms appear as box-regression losses in 3D detection heads.
