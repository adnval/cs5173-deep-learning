# L19: Transformer

Source: `lectures/CS5173_6073_Lecture19.pdf` (15 pages; text-extractable except equations and figures, which were read from rendered pages)
Keywords: attention, self-attention, cross-attention, query key value, Q K V, scaled dot-product attention, multi-head attention, positional encoding, sinusoidal, encoder-decoder, seq2seq, masked attention, residual connection, Add & Norm, Vision Transformer, ViT
Use when: writing or explaining attention/Transformer equations, Q/K/V shapes, positional encoding, ViT patch embedding; understanding transformer-based fusion detectors (TransFusion, CMT)

## Seq2seq encoder-decoder (p. 2)
- Objective of the lecture: attention (p. 1).
- RNN encoder reads the source sequence $x_1, \dots, x_n$, producing hidden states $s_1, s_2, s_3, \dots$; the final state is a single fixed **context vector** (the "representation") passed to the decoder.
- RNN decoder produces the target sequence $\hat{y}_1, \dots, \hat{y}_n$ with states $h_1, h_2, h_3, \dots$, feeding each output back as the next input.
- Problem: the whole source must be squeezed into one fixed-size representation.

## Attention (p. 3-8)
- Introduced in "Neural machine translation by jointly learning to align and translate" (Bahdanau et al.) to address the **fixed representation problem** (p. 3).
- Idea: at different decoding steps, let the model "focus" on different parts of the input (p. 3).
- Computation (p. 4):
  1. Take all encoder states $(s_1, \dots, s_n)$ and the current decoder state $h_t$.
  2. For each encoder state, compute an attention **score** between it and the decoder state.
  3. Compute attention **weights**: a probability distribution (softmax over scores).
  4. Compute the attention **output**: weighted sum of encoder states with the attention weights.
- Ways to compute the attention score (p. 4, 8): dot product, bilinear function, multi-layer perceptron.
- Worked figure (p. 5-8): translating Russian "Я видел котю на мате <eos>" ("I saw cat on mat") into English. At each decoder step the softmax bars shift: emitting "I" attends mostly to "Я", "saw" to "видел", "a" spreads out, "cat" to "котю". The attention output (green vector) is combined with the decoder state to produce $p^{(1)}, p^{(2)}, \dots$.

## Transformer (p. 9)
- Google, 12 June 2017, "Attention is all you need".
- Operates using **only attention** (no recurrence, no convolution).

## Self-attention (p. 10)
- Self-attention-based vector representation of a word (scaled dot-product attention):
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- Q (query): "seeking information to understand it better": $W_q X$.
- K (key): "responding to a query's request": $W_k X$.
- V (value): used to compute the attention output: $W_v X$.
- In self-attention Q, K, V all come from the same input $X$; $d_k$ is the key dimension.

## Multi-head attention (p. 11)
- Heads independently focus on different things; understanding a word's role requires understanding how it relates to different parts of the sentence.
$$\text{multihead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_m)\,W_o$$
$$\text{head}_i = \text{attention}(QW_Q^i,\ KW_K^i,\ VW_V^i)$$

## Positional encoding (p. 12)
- Attention is permutation-invariant, so the model does not know the order of the input sequence.
- Input representation = token embedding + positional embedding (summed, not concatenated).
- Fixed (non-learned) sinusoidal encoding:
$$PE_{pos,2i} = \sin\!\left(\frac{pos}{N^{2i/d}}\right), \qquad PE_{pos,2i+1} = \cos\!\left(\frac{pos}{N^{2i/d}}\right)$$
  - $pos$: position of the object in the input sequence; $i$: vector dimension index; $d$: dimension of the output embedding space; $N$: user-defined scalar, set to 10,000 by the authors.

## Transformer architecture (p. 13)
- Figure from the paper: encoder stack (N×: Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm) and decoder stack (N×: Masked Multi-Head Attention → Add & Norm → Multi-Head Attention over encoder output → Add & Norm → Feed Forward → Add & Norm), then Linear → Softmax → output probabilities. Positional encoding is added to both input and output embeddings; decoder input is the outputs shifted right.
- Components called out: feed-forward (per position), residual connections (the "Add" in Add & Norm), and decoder multi-head attention that **masks future tokens**.
- The middle decoder attention block is encoder-decoder (cross) attention: queries from the decoder, keys/values from the encoder output.

## Vision Transformer (p. 14)
- ViT figure (Dosovitskiy et al.): split an image into fixed-size patches, flatten and linearly project each (linear projection of flattened patches), add position embeddings, prepend an extra learnable `[class]` embedding (position 0*), and feed the sequence to a standard Transformer encoder. Classification uses an MLP head on the class-token output.
- ViT encoder block (L×): Norm → Multi-Head Attention → residual add → Norm → MLP → residual add (pre-norm, unlike the post-norm "Add & Norm" of the original Transformer).

## Slide typos and gotchas
- p. 10 writes $Q = W_q X$ (column-vector convention) but $\text{softmax}(QK^T)$ assumes tokens are **rows**. In code (PyTorch), use row form: $Q = XW_Q$ with $X \in \mathbb{R}^{n \times d}$, so $QK^T \in \mathbb{R}^{n \times n}$ and softmax is over the last (key) dimension.
- p. 11: "multhead" is a typo for multihead; the head index is $m$ heads. In p. 11, $Q, K, V$ are the raw inputs to the block (projected per head by $W^i$), not the already-projected $W_q X$ of p. 10.
- p. 12: $i$ indexes dimension **pairs** ($2i$ = even dims get sin, $2i+1$ = odd dims get cos), not "the vector dimension" itself; $i$ runs $0..d/2-1$.
- The $\sqrt{d_k}$ scaling keeps dot products from growing with dimension and saturating the softmax.

## Beyond the slides
- (Not on slides) Shapes: with $n$ queries, $m$ keys, per-head dim $d_k = d/h$, attention weights are $n \times m$; cost is $O(nm\,d)$. Cross-attention simply has $n \neq m$ (queries from one source, keys/values from another).
- (Not on slides) Each feed-forward block is $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$ with inner dim $4d$ in the original paper; "Norm" is LayerNorm.
- (Not on slides) PyTorch: `torch.nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)`, `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`; `F.scaled_dot_product_attention(q, k, v, attn_mask=...)`. Masks use `True`/`-inf` for disallowed positions.
- (Not on slides) DETR-style decoders replace word tokens with a fixed set of learned **object queries**; each query attends to image (or BEV) features via cross-attention and is decoded by an FFN into one box + class, trained with Hungarian matching; no NMS needed.

## Project relevance
- **TransFusion** (LiDAR-camera): a transformer decoder whose object queries are initialized from LiDAR BEV heatmap peaks (input-dependent queries, not purely learned). Layer 1 cross-attends queries (Q) to LiDAR BEV features (K, V) to predict initial boxes; layer 2 cross-attends those queries to **image features** with a spatially modulated mask, i.e. camera features are the K/V and fusion happens in the attention weights. Mapping: query = candidate object, key/value = sensor feature map tokens, positional encoding = encoded BEV/box location.
- **CMT** (Cross-Modal Transformer): camera image tokens and LiDAR BEV tokens are concatenated as one K/V set; position-guided queries attend to both at once. Instead of sinusoidal PE over sequence index, CMT encodes **3D coordinates** (camera rays / BEV grid points) into the positional embedding, which is how the model aligns modalities without explicit projection. This is the p. 12 idea (order/position must be injected because attention is permutation-invariant) applied to 3D space.
- Practical: multi-head cross-attention cost scales with (#queries × #feature tokens), which is why these detectors use a few hundred queries and BEV/feature-map downsampling; masked attention (p. 13) is the same mechanism TransFusion uses to restrict image attention to a Gaussian region around each query's projected center.
