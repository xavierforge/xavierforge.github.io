---
title: "Stanford CME 295 Notes (1): Transformers via Attention"
description: "Reading notes for Lecture 1 of Stanford CME 295: the BPE tokenizer and special tokens, the bottlenecks of word2vec and RNNs, Q/K/V in attention and self-attention, the Decoder's three sub-layers, and the tricks that make the Transformer trainable: residual connections, layer norm, masking, multi-head attention, dropout, and label smoothing."
publishDate: 2026-10-28
coverImage:
  src: ./assets/cme295-lecture-1-transformers/cover.png
  alt: "Stanford CME 295 Lecture 1: Transformers cover"
tags: [Stanford CME 295, Transformer, LLM, 讀書筆記]
draft: false
sourceHash: 42ea48a6608887dd
---
:::caution[AI-translated]
This article was machine-translated from the original Chinese with AI assistance.

If anything reads oddly or looks wrong, please [leave a comment](#comments) and I'll fix it.
:::

> [!NOTE] Stanford CME 295 Notes Series
> 1. **Rethinking the Transformer from Attention (this post)**
> 2. [LLM Architecture Choices, from BERT and GPT to MoE and RoPE](/en/posts/cme295-lecture-2-large-language-models/)
> 3. [How LLMs Are Trained, from Pre-training to RLHF and GRPO](/en/posts/cme295-lecture-3-llm-training/)
> 4. [Training LLMs with RL, from REINFORCE and PPO to GRPO](/en/posts/cme295-lecture-4-rl-with-llms/)
> 5. [LLM Systems, from FlashAttention to MTP](/en/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
> 7. [LLM Evaluation, from LaaJ to Benchmarks](/en/posts/cme295-lecture-7-llm-evaluation/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## The BPE Tokenizer and Special Tokens

- BPE ([Byte Pair Encoding](https://arxiv.org/abs/1508.07909)) Tokenizer - start with a vocabulary, then through training merge tokens that frequently appear together in the training data into new tokens, until the vocabulary reaches a preset size. The benefit of this method is that sequences get shorter, which improves model efficiency.
- Common special tokens (spelled in many different ways depending on the model):
    - `[UNK]` - Unknown ("out of vocabulary")
    - `[BOS]` - Beginning of sequence
    - `[EOS]` - End of sequence
    - `[PAD]` - Padding, used to fill in when sequences have a fixed length.

## From word2vec and RNNs to Attention

The main problems with word2vec are that the same word can have many meanings, and that the embedding is independent of the order in which words appear. RNNs (memory too short, because vanishing gradients keep an RNN from "learning" to remember distant information) and LSTMs (longer memory, but the entire preceding context still has to be squeezed into a fixed-size state) did try to solve these problems, but they must compute sequentially word by word and cannot be parallelized, so they could not scale models and data up with GPU parallelism the way the Transformer does.

[Attention](https://arxiv.org/pdf/1409.0473) was proposed in 2014, mainly to solve seq2seq's inability to remember the input sequence, so it lets the model connect directly to past token embeddings when predicting a token:

![693](assets/cme295-lecture-1-transformers/file-20261004223011245.png)

## Self-attention and Q, K, V

The self-attention mechanism used by the Transformer considers all tokens in the sequence; that is, a token's representation is a function of all tokens, including itself.
In self-attention, each token is transformed into three vectors: a query (Q, meaning "what I'm looking for"), a key (K, meaning "what I can offer"), and a value (V, meaning "my actual content"). To compute a token's representation, the model compares its query against the key of every token (including itself) for similarity, works out how much attention to give each token, and then sums the values of all tokens weighted by those proportions.
Because these proportions are computed dynamically from the content, the same word gets different representations in different contexts.

## The Decoder's Three Sub-layers

The Transformer's Decoder is a stack of identical layers, and each layer contains three sub-layers.
The first is masked multi-head attention, whose input is `[BOS]` plus the tokens generated so far (during training it is the whole target sentence shifted right by one, with a mask so that each position can only see itself and the tokens before it, allowing parallel computation. Although this right shift looks a lot like making room for `[BOS]`, its actual purpose is to offset each position's "input" and its "answer to predict" by one. Take translating into "I love you" as an example. The target sequence (i.e. the answer) is "I love you `[EOS]`", and the right-shifted decoder input is "`[BOS]` I love you". After aligning the two position by position, position 1 sees `[BOS]` and must predict "I"; position 2 sees "`[BOS]` I" and must predict "love"; position 3 sees "`[BOS]` I love" and must predict "you"; position 4 sees "`[BOS]` I love you" and must predict `[EOS]`).
The second is encoder-decoder attention, i.e. cross-attention. Because the original Transformer was designed for machine translation, the purpose of this sub-layer is to let tokens on the target-language side interact with tokens of the source language.
Of the three arrows pointing to it in the original paper's figure, one comes from the output of the previous sub-layer and provides the query; the other two come from the output of the encoder's last layer and provide the key and value.
Conceptually, each decoder token uses its own query to "ask" the source text: which tokens in the source are most relevant to what I'm about to generate? The model computes weights from the query and the keys of each source token, sums the values of the source tokens with those weights, and adds this information retrieved from the source back onto the token's original representation.
The third sub-layer is a feed-forward network.

## Computational Tricks in the Transformer

The Transformer also has a few small computational tricks:

### Residual connection (the Add in the architecture diagram)

The output of each sub-layer is $x + \text{Sublayer}(x)$, i.e. the input is added directly to the output element-wise.
This lets gradients flow straight back along this "shortcut" without passing through each layer's weights, so deep networks are less likely to fail to train; at the same time, each sub-layer only has to learn "what to add on top of the existing representation", and information from lower layers is not lost through the layer-by-layer transformations.

### Layer normalization (the Norm in the architecture diagram)

For each token's vector, subtract the mean and divide by the standard deviation along the feature dimension, then multiply by a learnable scale and add a learnable shift. The original paper writes it as $\text{LayerNorm}(x + \text{Sublayer}(x))$.
It keeps the numerical scale of each layer's output stable, so training converges faster and more stably; and because it is computed only within a single token, without depending on other samples in the batch or on sequence length, it suits text sequences of varying lengths.

### Masking

Before the softmax in attention, the scores of positions that should not be seen are set to $-\infty$, so after the softmax the weights of those positions become 0.
The Decoder's self-attention uses a causal mask, an upper-triangular matrix that lets position $i$ see only itself and the tokens before it:

![](assets/cme295-lecture-1-transformers/file-20261006135551309.png)

The benefit is that during training the whole target sentence can be computed in parallel in one go with matrix operations, while guaranteeing that no position peeks at the answers after it. (There is also a padding mask, used to ignore the blank tokens added to a batch to align lengths.)

### Multi-head attention

Project Q, K, and V with different projection matrices into $h$ sets of smaller vectors ($h = 8$ in the original paper, 64 dimensions each), run attention on each independently, then concatenate the results and multiply by an output matrix.
Because each head has a smaller dimension, the total computation is about the same as using one full-dimension head. A single head's softmax can produce only one attention distribution, whereas multiple heads let the model attend to different positions and different kinds of relationships at once (e.g. one head looks at syntactic dependencies, another at coreference), conceptually similar to a CNN using multiple filters to capture different features.

### Dropout

During training, randomly set the outputs of some neurons to 0 with probability $p$ ($p = 0.1$ in the original paper), applied to the output of each sub-layer (before it is added back to the residual), and after the embedding plus positional encoding.
This forces the model not to rely on a few specific neurons, an effect similar to training many sub-networks at once and averaging them, so it generalizes better. Dropout is turned off at inference.

### Label smoothing

Change the training target from a one-hot distribution to a slightly "softened" one, $q(k|x) = \delta_{k,y} \rightarrow q'(k|x) = (1-\epsilon)\,\delta_{k,y} + \epsilon\,u(k)$, where $u(k)$ is the uniform distribution and $\epsilon = 0.1$ in the original paper.
That is, the target probability of the correct answer drops from 1 to about 0.9, and the remaining probability is spread evenly over the other words.
This keeps the model from blowing the logits up without bound and becoming overconfident in order to push the correct answer's probability to 1. It is a form of regularization, and it also brings the model's output probabilities closer to its actual accuracy (i.e. better calibration).
The original paper notes that it makes perplexity worse (because the model learns to be less certain), but accuracy and BLEU scores improve.
