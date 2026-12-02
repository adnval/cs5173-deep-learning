# L11: Sequence modeling (Object: recurrent neural network)

Source: `lectures/CS5173_6073_Lecture11.pdf` (12 pages; image-only, read from rendered pages)
Keywords: sequential data, one-hot word vector, RNN, recurrent neural network, hidden state, unfolding, BPTT, backpropagation through time, bidirectional RNN, one-to-many, many-to-one, many-to-many, vanishing gradient, exploding gradient, GRU
Use when: writing RNN forward equations in course notation, explaining BPTT or vanishing/exploding gradients, picking an RNN input/output configuration

## Sequential data (p. 2-3)
- Sequential data: "when the points in the sample are **dependent** on the other points in the dataset" (p. 2).
- Examples on the slide: temperature over time, tree-ring width vs. ring number, satellite signal magnitude vs. frequency, music, DNA -> RNA -> protein, sentences ("I went to Nepal in 2009."), video (p. 2).
- Words are fed in as **one-hot word vectors** of length V (vocabulary size): Rome = [1,0,0,...,0], Paris = [0,1,0,...,0], Italy = [0,0,1,...], France = [0,0,0,1,...] (p. 3).

## Recurrent neural network (p. 4-5)
- RNNs are powerful because they combine two properties (p. 4):
  - **Distributed hidden state** that stores a lot of information about the past efficiently; the state is the *combination* of the status of the hidden neurons.
  - **Non-linear dynamics** that update the hidden state in complicated ways.
- Diagram: input -> hidden -> output at each step, with hidden -> hidden arrows along time (p. 4).
- RNN vs. feedforward (Goodfellow Fig. 10.3): the folded graph x -> h (self-loop W) -> o -> L <- y unfolds into a chain over time with **the same U, V, W at every step** (p. 5).
- Forward equations (p. 5), Goodfellow notation:

$$a^{(t)} = b + W h^{(t-1)} + U x^{(t)}$$
$$h^{(t)} = \tanh(a^{(t)})$$
$$o^{(t)} = c + V h^{(t)}$$
$$\hat{y}^{(t)} = \mathrm{softmax}(o^{(t)})$$

  - $U$: input-to-hidden, $W$: hidden-to-hidden (recurrent), $V$: hidden-to-output; $b, c$ biases. Loss $L^{(t)}$ compares $\hat{y}^{(t)}$ with target $y^{(t)}$.

## Bidirectional RNNs (p. 6)
- Titled "for speech recognition" (Goodfellow Fig. 10.11). A forward chain $h^{(t)}$ (left to right) and a backward chain $g^{(t)}$ (right to left); each output $o^{(t)}$ receives both $h^{(t)}$ and $g^{(t)}$, so the prediction at $t$ sees past and future inputs.

## Types of RNNs (p. 7)
| Type | Example on slide |
|---|---|
| one to many | Image captioning (image -> words) |
| many to one | Sentiment classification (words -> sentiment) |
| many to many (encoder then decoder, delayed outputs) | Translation (words -> words) |
| many to many (synced, output every step) | Video frame classification (frames -> classes) |

## Backpropagation through time (p. 8)
- Unroll the RNN for up to **N** steps.
- The unrolled net is a layered feedforward net with **shared weights**; train with weight constraints.
- In the time domain:
  - Forward pass builds up a stack of the activities of all units at each time step for N steps.
  - Backward pass peels activities off the stack to compute error derivatives at each time step.
  - After the backward pass, **add together the derivatives at all the different times for each weight** (because the weight is shared).

## Gradient explosion and vanishing (p. 9)
- Figure (Colah's blog): with a short gap, $h_3$ depends on $x_0, x_1$ and the dependency is learnable; with a long gap, $h_{t+1}$ depending on $x_0, x_1$ suffers gradient explosion and gradient vanishing, so long-term dependencies are hard to learn.

## Gated Recurrent Unit (p. 10-11)
- Incorporate a "forget gate" and learn its values, to remember or forget long-term dependencies; "the currently most effective way to overcome gradient vanishing problem" (p. 10).
- Many gated variants: LSTM (Hochreiter & Schmidhuber, 1997), GRU, others (p. 10).
- GRU equations (p. 11), $*$ = element-wise product, $[\cdot,\cdot]$ = concatenation:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t])$$
$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t])$$
$$\tilde{h}_t = \tanh(W \cdot [r_t * h_{t-1}, x_t])$$
$$h_t = (1 - z_t) * h_{t-1} + z_t * \tilde{h}_t$$

- Next class: LSTM (p. 12). Full GRU/LSTM treatment is in L12.

## Slide typos and gotchas
- Two notations mix in this deck: Goodfellow-style superscripts ($h^{(t)}$, matrices $U,V,W$) on p. 5-6 and Colah-style subscripts ($h_t$, $W_z$ on concatenated $[h_{t-1}, x_t]$) on p. 9-11. GRU slide omits biases.
- p. 10 is titled "Gated Recurrent Unit (GRU)" but the content is about gated RNNs in general (LSTM and GRU).

## Beyond the slides
- (Not on slides) Why gradients vanish/explode: $\partial h^{(t)}/\partial h^{(k)} = \prod_{i=k+1}^{t} \mathrm{diag}(\tanh'(a^{(i)}))\, W$; repeated multiplication by $W$ shrinks or blows up with the spectral radius of $W$. Exploding gradients are usually handled by gradient-norm clipping (L13 lists "gradient clipping" in the sequential baseline).
- (Not on slides) Truncated BPTT: backpropagate only through the last N steps, which is what "unroll for up to N steps" amounts to in practice.

## Project relevance
- Temporal fusion across nuScenes sweeps/frames is usually done with BEV feature concatenation or attention rather than RNNs, but the shared-weights-over-time idea and gradient clipping carry over.
