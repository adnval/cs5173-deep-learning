# L07: Optimization

Source: `lectures/CS5173_6073_Lecture7.pdf` (14 pages; image-only, read from rendered pages)
Keywords: optimization, gradient descent, learning rate, η, local minimum, global minimum, saddle point, vanishing gradient, sigmoid derivative, momentum, AdaGrad, RMSProp, Adam, NaN loss, final project literature review
Use when: choosing an optimizer or learning rate, diagnosing NaN/diverging or plateaued training curves, explaining local minima/saddle points/vanishing gradients, starting the final-project literature search

Deck objective (p. 1): "Find the parameters of a neural network".

## Homework 1 (p. 2)
- "Follow the homework description."
- Screenshot (Keras): `model.fit(x_train, y_train, verbose=1, epochs=10)` printing `1875/1875 ... loss: nan - accuracy: 0.0987` for **every** epoch 1-10. This is a diverged run: loss is NaN from the start and accuracy is stuck at ~10% (chance for a 10-class dataset; 1875 steps = 60,000 samples / batch 32).
```python
model.fit(x_train, y_train, verbose=1, epochs=10)
# Epoch 1/10
# 1875/1875 [====] - 6s 3ms/step - loss: nan - accuracy: 0.0987
# ... identical through Epoch 10/10
```
- Two example "Loss" plots (train vs validation):
  - 100 epochs: large early oscillations (validation spikes to ~3.2), then validation plateaus at ~1.0 while training keeps falling to ~0.5: a growing generalization gap.
  - 500 epochs: both drop fast from ~1.0; validation flattens at ~0.42 and creeps up while training continues down to ~0.37 (mild overfitting; early stopping point is early).

## Final project topic selection and related study (p. 3)
- Google Scholar: search key words and **review papers**.
- A good review paper gives: journal impact factor, datasets, recent studies, future challenges, open problems.
- Pick a problem you are interested in; start reading related study articles, section by section:
  - Introduction: problems and contribution
  - Related study: the state-of-the-art models
  - Method: details of the methodology, maybe baseline models
  - Experimental: dataset, evaluation, training and testing, maybe baseline models
  - Results: how they evaluate their method
  - Discussion: what they discovered, next steps, remaining challenges

## Optimization (p. 4)
- Training a neural network is difficult: can take days to months on hundreds of machines; a specialized set of optimization techniques was developed for it.
- Goal: find parameters $\theta$ that significantly reduce the training loss over the data points.
- Open question posed: "Is optimization aligning with model's goal?" (minimizing training loss is a proxy for low test error).

## Challenges in neural network optimization (p. 5-7)
- **Local minima** (p. 5): $f(x)$ smaller than at all points in the vicinity of $x$ -> local minimum; smaller than at all points in the entire domain -> global minimum. Figure on $x\in[-1,2]$: local minimum near $x\approx-0.3$, global minimum near $x\approx1.1$ ($f\approx-1$).
- **Vanishing gradients** (p. 6): "most insidious problem". Plot of sigmoid and its derivative: the derivative peaks at **0.25** at $x=0$ and is ~0 for $|x| \gtrsim 4$, so gradients through saturated sigmoids vanish.
- **Saddle points** (p. 7): one reason gradients vanish; a location where all gradients of a function vanish but which is neither a global nor a local minimum. Figures: $f(x)=x^3$ (saddle at 0) and a 2D saddle surface.

## Gradient descent (p. 8)
Example $f(x) = x^2$, starting at $x = 10$ (update $x \leftarrow x - \eta f'(x)$), three learning rates:

| $\eta$ | Behavior on slide |
|---|---|
| 0.2 | converges smoothly to the minimum at 0 in ~10 steps |
| 0.05 | too small: after 10 steps still around $x\approx3.5$ |
| 1.1 | too large: overshoots, oscillates across the minimum with growing amplitude ($|x|$ up to ~60, $f$ up to ~3800), diverges |

## Momentum (p. 9)
- Designed to **accelerate learning**; to overcome local minima and oscillation from noisy gradients.
- Analogy: a ball rolling downhill gathers enough momentum to cross a plateau and reach the global minimum.
- Figure: SGD **without** momentum stops at the local minimum near $x\approx-1.7$; SGD **with** momentum rolls over the bump and stops at the global minimum near $x\approx2$.

## AdaGrad (p. 10)
- Adaptively scales the learning rate by the **accumulated squared gradient**, at each iteration, in **each dimension**. (Plain GD uses the same learning rate at every iteration in all dimensions.)
- Advantage: eliminates the need to manually tune the learning rate.
- Disadvantage: the accumulation of squared gradients (it keeps growing, so the effective step shrinks).
- Animation stills (p. 11): SGD, Momentum, NAG, Adagrad, Adadelta, Rmsprop on a saddle surface and on a contour plot (Ruder-style optimizer comparison).

## RMSProp (p. 12)
- "Not good for non-convex problems" and "snuggle into the global minimum quickly" (as written on the slide).

## Adam (p. 13)
- Adaptive Moment Estimation: uses exponentially weighted moving averages to estimate both the momentum (first moment) and the second moment of the gradient.

Next class (p. 14): RMSprop and Adam optimization, and CNN; guest speaker on Friday.

## Slide typos and gotchas
- p. 5 writes "$f(x) < x_{i\in \text{vicinity of } x}$"; intended meaning is $f(x) < f(x_i)$ for all $x_i$ in the vicinity (local) / entire domain (global). Strictly, $\le$.
- p. 8 writes "E.g. $f(x^2)$"; means $f(x) = x^2$.
- p. 12's RMSProp bullets are odd: RMSProp is routinely used on non-convex deep nets. Treat them as the instructor's informal remarks from the comparison animation, not a rule.
- No update equations are given on the slides for momentum, AdaGrad, RMSProp, or Adam; see below.

## Beyond the slides
*(Not on slides; standard formulations, Goodfellow ch. 8 notation, $g = \nabla_\theta J(\theta)$ on a minibatch.)*
- SGD: $\theta \leftarrow \theta - \eta g$. For $f=x^2$: $x \leftarrow (1-2\eta)x$, so it converges iff $0<\eta<1$; $\eta=1.1$ gives factor $-1.2$ (divergent oscillation), matching p. 8.
- Momentum: $v \leftarrow \alpha v - \eta g$, $\theta \leftarrow \theta + v$ ($\alpha\approx0.9$).
- AdaGrad: $r \leftarrow r + g\odot g$, $\theta \leftarrow \theta - \frac{\eta}{\epsilon+\sqrt{r}}\odot g$.
- RMSProp: $r \leftarrow \rho r + (1-\rho) g\odot g$, same update; the decay $\rho$ fixes AdaGrad's ever-growing $r$.
- Adam: $s \leftarrow \beta_1 s + (1-\beta_1)g$, $r \leftarrow \beta_2 r + (1-\beta_2)g\odot g$, bias-correct $\hat s = s/(1-\beta_1^t)$, $\hat r = r/(1-\beta_2^t)$, $\theta \leftarrow \theta - \eta\,\hat s/(\sqrt{\hat r}+\epsilon)$; defaults $\eta=10^{-3}$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.
- NaN loss (p. 2) usual causes: learning rate too high, unnormalized inputs (e.g. raw 0-255 pixels), log of 0 in a hand-written loss, wrong loss/label pairing. Fixes: scale inputs to [0,1], lower LR, use built-in `SparseCategoricalCrossentropy`, gradient clipping.

## Project relevance
- Fusion detectors (BEVFusion, TransFusion, CMT) are trained with AdamW plus a one-cycle/cosine LR schedule and gradient clipping; the LR cases on p. 8 explain why warmup and clipping matter for stability.
- The p. 3 reading checklist (problem, SOTA, method, dataset/evaluation, results, discussion) is the template for the project's related-work study of the five fusion papers.
