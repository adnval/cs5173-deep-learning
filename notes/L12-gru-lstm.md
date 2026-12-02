# L12: Sequence modeling (Object: GRU and LSTM)

Source: `lectures/CS5173_6073_Lecture12.pdf` (10 pages; image-only, read from rendered pages)
Keywords: deep RNN, stacked RNN, GRU, update gate, reset gate, LSTM, cell state, forget gate, input gate, output gate, peephole connections, coupled forget/input gates, long-term dependencies, Colah's blog
Use when: writing GRU or LSTM gate equations, comparing GRU vs. LSTM, explaining how the cell state fixes vanishing gradients

Notation throughout (from Colah's blog): $[h_{t-1}, x_t]$ = concatenation, $*$ = element-wise product, $\sigma$ = logistic sigmoid.

## Deep RNN (p. 2)
- Stack recurrent layers vertically: each layer's hidden sequence is the input sequence of the layer above; each layer also has its own recurrence over time. Folded view (3 cells with self-loops) and unrolled view $X_{(0)} \dots X_{(t)} \to Y_{(0)} \dots Y_{(t)}$.

## GRU (p. 3)
- Same equations as L11 p. 11:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t]) \quad \text{(update gate)}$$
$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t]) \quad \text{(reset gate)}$$
$$\tilde{h}_t = \tanh(W \cdot [r_t * h_{t-1}, x_t]) \quad \text{(candidate)}$$
$$h_t = (1 - z_t) * h_{t-1} + z_t * \tilde{h}_t$$

## LSTM overview (p. 4-5)
- "The most successful RNN structure of learning long-term dependencies."
- Standard RNN: the repeating module contains a single tanh layer (p. 4).
- LSTM: the repeating module contains **four interacting layers** (three $\sigma$ gates + one tanh), and passes two states along time: cell state $C_t$ and hidden state $h_t$ (p. 5).

## Cell state and forget gate (p. 6)
- "The key to LSTMs is the cell state," a horizontal line running through the cell with only element-wise multiply (x) and add (+) operations; it is manipulated by the gates.
- The forget gate learns to forget old states:

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

## Input gate and cell update (p. 7)
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$
$$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$$

## Output gate (p. 8)
- "Again non-linear transformations":

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t * \tanh(C_t)$$

## LSTM variants (p. 9-10)
- **Peephole connections**: gate layers also look at the cell state (p. 9):

$$f_t = \sigma(W_f \cdot [C_{t-1}, h_{t-1}, x_t] + b_f)$$
$$i_t = \sigma(W_i \cdot [C_{t-1}, h_{t-1}, x_t] + b_i)$$
$$o_t = \sigma(W_o \cdot [C_t, h_{t-1}, x_t] + b_o)$$

  (note the output gate peeks at the *new* $C_t$, the other two at $C_{t-1}$).
- **Coupled forget and input gates**: decide together what to forget and what to add; new values are written only where old ones are forgotten (p. 9):

$$C_t = f_t * C_{t-1} + (1 - f_t) * \tilde{C}_t$$

- **GRU** as "a slightly more dramatic variation on the LSTM" (p. 10):
  - Combines the forget and input gates into a single **update gate** ($z_t$).
  - Merges the cell state and hidden state.
  - Simpler than standard LSTM, "with slightly lower accuracy" (the slide's claim).
  - Equations repeated as in the GRU section above.

## Slide typos and gotchas
- GRU equations on the slides have no bias terms; LSTM equations do. Frameworks include biases in both.
- In the GRU, $z_t$ weights the **new** candidate ($h_t = (1-z_t) * h_{t-1} + z_t * \tilde{h}_t$). PyTorch's `nn.GRU` uses the opposite convention, $h_t = (1-z_t) * \tilde{h}_t + z_t * h_{t-1}$; same model, gate meaning flipped.
- Mapping to the L11 analogy: GRU $z_t$ plays the role of LSTM $i_t$ and $1-z_t$ plays $f_t$ (that is the coupled-gate variant with $C$ and $h$ merged).

## Beyond the slides
- (Not on slides) Why the cell state helps: $\partial C_t / \partial C_{t-1} = \mathrm{diag}(f_t)$ (ignoring the paths through gates), so when $f_t \approx 1$ gradients pass through many steps without repeated multiplication by $W$ and tanh derivatives. Initializing $b_f$ to a positive value (e.g. 1) is a common trick.
- (Not on slides) Parameter count per layer with input size $d$ and hidden size $n$: LSTM $4(n(n+d)+n)$, GRU $3(n(n+d)+n)$ (single-bias form; PyTorch keeps two bias vectors, giving $4(n(n+d)+2n)$ and $3(n(n+d)+2n)$).
- (Not on slides) PyTorch: `nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=False)` returns `output, (h_n, c_n)`; `nn.GRU` returns `output, h_n`. `num_layers > 1` is the deep RNN of p. 2.

## Project relevance
- Gating (a sigmoid-weighted blend of two feature sources, as in $h_t = (1-z_t) h_{t-1} + z_t \tilde{h}_t$) is the same mechanism used by gated camera-LiDAR fusion modules that learn per-channel or per-location weights for each modality.
