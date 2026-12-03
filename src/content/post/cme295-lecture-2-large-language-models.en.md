---
title: "Stanford CME 295 Notes (2): LLM Architectures, BERT to MoE"
description: "Study notes on Stanford CME 295 Lecture 2: the split between BERT and GPT, the Chinchilla scaling law, MoE and DeepSeekMoE load balancing, from the original Positional Encoding to RoPE, attention variants such as SWA/MHA/GQA, Pre-Norm and RMSNorm, plus generation-side details on temperature, guided decoding, the context window and in-context learning."
publishDate: 2026-10-29
coverImage:
  src: ./assets/cme295-lecture-2-large-language-models/cover.png
  alt: "Stanford CME 295 Lecture 2: Large Language Models cover"
tags: [Stanford CME 295, Transformer, LLM, 讀書筆記]
draft: false
sourceHash: 03536cb37a9583cf
---
:::caution[AI-translated]
This article was machine-translated from the original Chinese with AI assistance.

If anything reads oddly or looks wrong, please [leave a comment](#comments) and I'll fix it.
:::

> [!NOTE] Stanford CME 295 Notes Series
> 1. [Rethinking the Transformer from Attention](/en/posts/cme295-lecture-1-transformers/)
> 2. **LLM Architecture Choices, from BERT and GPT to MoE and RoPE (this post)**
> 3. [How LLMs Are Trained, from Pre-training to RLHF and GRPO](/en/posts/cme295-lecture-3-llm-training/)
> 4. [Training LLMs with RL, from REINFORCE and PPO to GRPO](/en/posts/cme295-lecture-4-rl-with-llms/)
> 5. [LLM Systems, from FlashAttention to MTP](/en/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
> 7. [LLM Evaluation, from LaaJ to Benchmarks](/en/posts/cme295-lecture-7-llm-evaluation/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## From BERT to GPT

[BERT](https://arxiv.org/abs/1810.04805) (Bidirectional Encoder Representation from Transformers): encoder-only, making predictions from the encoded embeddings.

![425](assets/cme295-lecture-2-large-language-models/file-20261020105546186.png)

- Training steps:
    1. Pre-training: pre-train on proxy tasks, with the goal of having the model understand text. BERT tried two proxy tasks:
        - MLM (Masked Language Model), at the sentence scale: through a fill-in-the-blank (cloze) task, the model learns how tokens are ordered; the embeddings used come from the `[MASK]` token.
        - NSP (Next Sentence Prediction), at the document scale: by answering whether two sentences are consecutive, the model learns how sentences are ordered; the embeddings used come from the `[CLS]` token.
    2. Fine-tuning: fine-tune on the final task.
- The upside is strong performance and fine-tuning that doesn't need a lot of data; the downside is that fine-tuning is a mandatory step and some tasks are out of reach (e.g. text generation, until Lecture 8 ).

[GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (Generative Pre-trained Transformer): decoder-only, generating one token at a time in an auto-regressive way.

![413](assets/cme295-lecture-2-large-language-models/file-20261020110002909.png)

- **GPT-1**: first does language modeling pre-training on large amounts of unlabeled text, then fine-tunes for downstream tasks.
  Different tasks are rewritten into a single sequence via input transformation, followed by a task-specific linear head.
- **GPT-2 / GPT-3**: treat every task as a language modeling problem and describe the task with a prompt, so zero-shot or few-shot becomes possible and fine-tuning is no longer a required step.
  For example, to do classification, you describe the task in the prompt and let the model generate the class name directly. This unified "text in, text out" interface conceptually arrives at the same place as T5's text-to-text.

## Chinchilla: The Sweet Spot Between Model Size and Training Tokens

The paper [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla) finds that the sweet spot between model size and the number of training tokens is roughly 20 tokens per parameter:

![386](assets/cme295-lecture-2-large-language-models/file-20261020112951104.png)

## Mixture of Experts (MoE)

### Dense vs. Sparse MoE

The idea behind MoE (Mixture of Experts) starts from this question: do I really need all of an LLM's weights to answer my question? What if I only activate a portion of them? It's like asking: should I ask the experts, or ask everyone?

- Dense MoE: the output is a weighted average over "all" experts, $\hat{y}=\sum^n_{i=1}G(x)_i E_i(x)$, where $G$ is the gate and $E$ are the experts.
- Sparse MoE: cheaper, hence the mainstream choice; the output is a weighted average over the "selected (top-k)" experts, $\hat{y}=\sum_{i \in I_k}G(x)_i E_i(x)$.

Bringing the MoE idea into LLMs means that at the FFN layer, a router does routing for each token, picking the few experts best suited to handle it:

![508](assets/cme295-lecture-2-large-language-models/file-20261020115321972.png)

### Routing Collapse and the Auxiliary Loss

But once the model introduces routing, training easily runs into routing collapse: the router gradually favors a few experts, those experts get more training and become stronger, making them even more likely to be chosen, while the other experts barely get trained at all.
The common fix is to add an auxiliary loss (load balancing loss) that penalizes tokens being overly concentrated on a few experts, encouraging the router to distribute tokens more evenly so the other experts also get a chance to "play" and be trained.
Taking Switch Transformer as an example, this loss is defined as:

![561](assets/cme295-lecture-2-large-language-models/file-20261020120126168.png)

where $N$ is the number of experts, $f_i$ is the fraction of tokens in this batch actually dispatched to expert $i$, and $P_i$ is the average probability the router assigns to expert $i$.

> [!NOTE] What's interesting about the auxiliary loss
>  - **Why use both $f_i$ and $P_i$?** $f_i$ is "counted" from the top-k selection results; this operation is not differentiable, so gradients can't flow back through it. $P_i$ is the softmax probability output by the router, which is differentiable.
>    Once multiplied, $f_i$ reflects "how unevenly things are actually distributed", and $P_i$ supplies the gradient so the router can actually be adjusted.
>  - **Why is the loss minimized under an even distribution?** When tokens are perfectly evenly distributed, every $f_i$ and $P_i$ is $1/N$, and the sum is $N \times (1/N)^2 = 1/N$. Multiplying by the leading $N$ gives exactly 1, so the loss is just $\alpha$.
>    Once the distribution is uneven, the favored experts have both larger $f_i$ and larger $P_i$, and their product makes the sum larger. The role of the leading $N$ is to pin the minimum at $\alpha$, so the scale of this loss doesn't change as the number of experts changes.
>  - **How to choose α?** This is where the trade-off sits: an α that's too small can't suppress collapse, and one that's too large interferes with the model's main learning objective. The Switch Transformer paper uses $\alpha = 10^{-2}$.

### DeepSeekMoE: Making Experts Truly Specialize

[DeepSeekMoE](https://arxiv.org/abs/2401.06066) is concerned with a different question: even if tokens are evenly distributed, do the experts actually "specialize"?
Traditional MoE (e.g. GShard) picks the top-$K$ out of $N$ experts; with few experts that are each large, a single expert is forced to learn several unrelated kinds of knowledge at once (knowledge hybridity), while different experts redundantly learn the same common knowledge (knowledge redundancy).
DeepSeekMoE addresses this with two architectural changes:

- **Fine-grained expert segmentation**: split each expert into $m$ smaller experts (the FFN hidden dimension shrinks to $1/m$), and activate $mK$ out of $mN$. Compute stays the same, but the number of possible expert combinations grows dramatically, letting knowledge be partitioned more finely.
  For example, $N=16, K=2$ gives only $\binom{16}{2}=120$ combinations; with $m=4$ it becomes $\binom{64}{8}$, about 4.4 billion.
- **Shared expert isolation**: additionally isolate $K_s$ shared experts that every token always passes through, dedicated to absorbing common knowledge so the routed experts don't each have to learn it redundantly. To keep compute the same, the number of activated routed experts is reduced by $K_s$ accordingly.

The output therefore becomes the sum of a shared part and a routed part: $h = \sum_{i \in \text{shared}} E_i(u) + \sum_{i \in \text{routed}} G(u)_i E_i(u) + u$, where the final $u$ is the residual connection.
Notably, DeepSeekMoE still keeps an auxiliary loss, split into two kinds, expert-level and device-level: the former is a variant of the Switch Transformer formula, while the latter balances the compute load across GPUs.

## Positional Encoding: From Sinusoidal to RoPE

### The Original Position Encoding

The purpose of the original Position Encoding is to express a token's position in the sentence, such that two tokens close in position have higher similarity than two tokens far apart.

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

The mathematical intuition is that the smaller the dimension index, the higher the P.E. frequency (sin or cos changes faster with position), and each pair of adjacent dimensions $(2i, 2i+1)$ shares the same frequency, one using sin and one using cos.
In other words, each position has a $d$-dimensional P.E., where the values across dimensions alternate between sin and cos, and on top of that, **the frequency drops once every two dimensions**.

![305](assets/cme295-lecture-2-large-language-models/file-20261020142336535.png)

In the figure above, the vertical axis Timestep is the position $pos$, and the horizontal axis Dimension is the dimension index.
The leftmost column has the highest frequency, alternating blue and red between adjacent positions; moving right, the frequency drops and the color changes more slowly, until at the far right nearly the whole column is a single color.
That is, each dimension is responsible for distinguishing a different distance scale: high-frequency dimensions distinguish differences of a few steps, low-frequency dimensions distinguish long-range differences, and together they give every position a unique encoding.
As for why nearby positions have higher similarity, you can take the inner product of the P.E.s of two positions directly; each sin/cos pair contributes $\sin a \sin b + \cos a \cos b = \cos(a-b)$, so:

$$
PE(pos) \cdot PE(pos+k) = \sum_i \cos(k \cdot \omega_i), \quad \omega_i = \frac{1}{10000^{2i/d}}
$$

The result depends only on the distance $k$, not on absolute position.
When $k$ is small, all the $\cos(k\omega_i)$ terms are close to 1 and the inner product is large; as $k$ grows, the high-frequency terms start canceling each other out, leaving only the low-frequency terms near 1, so the inner product roughly decreases with distance (not strictly monotonically, with some oscillation).
In addition, the benefit of pairing sin/cos is that the encoding of position $pos+k$ can be obtained by multiplying the encoding of $pos$ by a rotation matrix that depends only on $k$.
In other words, a relative offset is a rotation by a fixed angle at each frequency, which makes it easier for the model to learn relative positional relationships from it.
This idea of "treating position as rotation" was later applied directly by [RoPE](https://arxiv.org/abs/2104.09864) to the queries and keys in attention.

> [!NOTE] Why each sin/cos pair contributes $\sin a \sin b + \cos a \cos b = \cos(a-b)$ to the inner product
> Because an inner product is "multiply matching dimensions, then add everything up", and the P.E. dimensions happen to come in pairs; this "happen to" is in fact a deliberate design, so that the sin and cos of the same frequency can be grouped together.
> First expand the inner product by dimension: the inner product of $d$-dimensional vectors is $\sum_{j=0}^{d-1} PE(pos)_j \cdot PE(pos+k)_j$. We group these $d$ terms two at a time, where group $i$ consists of dimensions $2i$ and $2i+1$.
> Now look at what's inside group $i$. Let $a = pos \cdot \omega_i$ and $b = (pos+k) \cdot \omega_i$; then:
> - The values of position $pos$ on these two dimensions are $(\sin a, \cos a)$
> - The values of position $pos+k$ on these two dimensions are $(\sin b, \cos b)$
>   
> Multiplying matching dimensions and adding, this group's contribution is $\sin a \sin b + \cos a \cos b$.
> Next apply a trigonometric identity, the cosine angle-difference formula: $\cos(a-b) = \cos a \cos b + \sin a \sin b$
> The right-hand side is exactly the group's contribution above, so it equals $\cos(a-b)$. And $a - b = -k\omega_i$; since cos is an even function the sign doesn't matter, giving $\cos(k\omega_i)$. $pos$ cancels out in the subtraction, which is why the result depends only on the distance $k$.
> Finally, summing over all groups gives $\sum_i \cos(k\omega_i)$.
> **It's more intuitive geometrically.**
> $(\sin a, \cos a)$ is the point at angle $a$ on the unit circle and $(\sin b, \cos b)$ is the point at angle $b$; both are vectors of length 1.
> The inner product of two unit vectors is the cos of the angle between them, and that angle is $a - b$. So each sin/cos pair is really a hand rotating at frequency $\omega_i$; a position difference of $k$ puts the two hands $k\omega_i$ apart in angle, and the inner product just measures that angle difference.
> This is the same thing as saying earlier that "a relative offset is a rotation by a fixed angle".

### RoPE: Turning Position into Rotation

The original PE **adds** the position vector to the token embedding, so the relative-position property only lives in "the inner product of PE with PE". Once it's added to the embedding and then projected through $W_Q$ and $W_K$, this clean structure gets scrambled. RoPE instead directly **rotates** each pair of dimensions of the query and key by an angle of $pos \cdot \theta_i$, with frequency $\theta_i = 10000^{-2i/d}$, exactly the same as the original.
This way, when computing $q \cdot k$, the two rotation angles subtract, absolute position cancels out, and the attention score depends only on relative distance. It's the same thing we just derived with the angle-difference formula, only moved from the PE itself into attention.

![479](assets/cme295-lecture-2-large-language-models/file-20261020150227914.png)

## Attention Variants

### Sliding Window Attention (SWA)

Although SWA (Sliding Window Attention) only looks at a fixed-size window in each layer, it doesn't forget distant information as badly as an RNN does, for the same reason as stacking multiple convolutional layers in a CNN: after stacking multiple attention blocks, the range a token in an upper layer can indirectly see effectively grows, and after stacking $L$ layers the theoretical receptive field is about $W \times L$, as shown below.

![304](assets/cme295-lecture-2-large-language-models/file-20261021103118646.png)

This ability has its limits, though: tokens beyond $W \times L$ are completely invisible, and long-range information must be relayed layer by layer through intermediate tokens, so it still gets diluted. That's why in practice SWA is often interleaved with global attention layers.

### MHA, MQA and GQA: Sharing K and V

In MHA (Multi-Head Attention), each head has its own Q, K and V projections.
To reduce the memory and bandwidth cost of the KV cache during decoding, MQA (Multi-Query Attention) has all heads share a single set of K and V, while GQA (Group-Query Attention) splits the heads into groups that share within a group.  
Sharing K and V works because each head still keeps its own Q: different queries matched against the same set of keys produce different attention distributions, pulling different combinations out of the same set of values.
The cost is that heads can no longer project tokens into their own dedicated K and V subspaces, so MQA suffers some quality loss, while GQA strikes a compromise between quality and cost.

> [!NOTE] An intuitive take on Q, K, V
> Q is "what I'm looking for", K is "the label stuck on me, used to be matched against", and V is "what I actually hand over if you pick me".
> In a library analogy, Q is the reader's query, K is each book's index card, and V is the book's content.
> Taking the inner product of Q and K computes "how well this query matches each index card", giving the attention weights; then using those weights to take a weighted average of V gives this head's output.

## Where to Put Normalization, and Which One

The original Transformer uses Post-Norm, $x_{l+1} = \text{LN}(x_l + F(x_l))$, where $F$ is a sublayer (attention or FFN). LayerNorm is placed after adding the residual, so the residual path is threaded through a chain of LNs and is no longer a pure identity mapping; gradients can't flow cleanly back to shallow layers, training has to rely on warmup, and the deeper the network the less stable it gets. Pre-Norm changes this to $x_{l+1} = x_l + F(\text{LN}(x_l))$, normalizing before attention and the FFN, which keeps the residual path clean and makes training much more stable, so it has become the standard practice in modern LLMs.
The cost is that the residual stream keeps accumulating without being normalized, so the contribution of deeper layers gets diluted, and a final LayerNorm has to be added after the last block.
In addition, most modern LLMs also swap LayerNorm for the cheaper RMSNorm (the name comes from Root Mean Square). In the formulas, $\odot$ is element-wise multiplication and $\gamma$ is a learnable scaling parameter:

$$
\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sigma} + \beta, \qquad \text{RMSNorm}(x) = \gamma \odot \frac{x}{\text{RMS}(x)}, \quad \text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2}
$$

RMSNorm drops the mean subtraction (re-centering) and the bias term $\beta$, keeping only the scaling (re-scaling).
Computing one fewer mean means less compute and fewer parameters, and experiments show that the key to stable training comes mainly from scaling; removing re-centering barely affects results.

If LN is placed between the sublayer and the residual, $x_{l+1} = x_l + \text{LN}(F(x_l))$, the residual path is equally clean, but the sublayer's input isn't normalized and its magnitude drifts as the residual stream accumulates.
So in practice it's paired with Pre-Norm, giving Sandwich-Norm: $x_{l+1} = x_l + \text{LN}(F(\text{LN}(x_l)))$. The former stabilizes the sublayer's input, and the latter controls how much each layer writes back into the residual stream. Gemma 2/3 use this design.

## Decoding Strategies

### From Greedy to Sampling: top-k and top-p

If an LLM picks the highest-probability token at every step (greedy), or uses beam search to find the highest-probability sequence, the output becomes overly deterministic, and in open-ended generation it tends to turn bland or even fall into repetition. This is because human text doesn't pick the most likely word at every step in the first place.
So sampling from the probability distribution instead produces more human-like responses.
But sampling directly from the full distribution easily draws irrelevant tokens from the tail, so in practice you first truncate the low-probability part with top-k (sample only from the $k$ most probable) or top-p (sample only from the smallest set whose cumulative probability reaches $p$) before sampling, combined with temperature to control randomness.

### Temperature and Nondeterminism at T = 0

Temperature $T$ sits in the denominator of the softmax exponent:

$$
p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

So the smaller $T$ is, the sharper the probability distribution, concentrating on the highest-probability token; the larger it is, the more uniform.  
That is, $T=0$ is implemented as greedy decoding (taking the argmax) and should in theory be deterministic, yet in practice you still get different results.
The reason isn't the commonly cited GPU parallelism plus non-associative floating-point arithmetic, but that inference kernels lack batch invariance: your request is batched together with other people's requests, the batch size varies with server load, and the kernel's numerical results change with the batch size.
See [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) for details.

![432](assets/cme295-lecture-2-large-language-models/file-20261021141154309.png)

### Guided Decoding: Enforcing an Output Format

If you want output that strictly conforms to a specified format (e.g. a JSON schema or a regex), consider guided decoding (also called constrained decoding): at each generation step, mask out tokens that would break the format (setting their logit to $-\infty$) and choose only among valid tokens.
Note that what it guarantees is structural validity, not determinism: within the same format, the content can still vary with sampling, and the cost is that enforcing a format sometimes pushes the model onto low-probability paths, hurting content quality.

![431](assets/cme295-lecture-2-large-language-models/file-20261021142054027.png)

## Context Window and Output Limits

The context window is the total number of tokens the model can process at once. Input (prompt) and output share this space, so $\text{input} + \text{output} \le \text{context window}$.
This is because during auto-regressive generation, every output token produced is appended to the sequence and becomes input for the next step, so the model has to attend to both the original prompt and the content generated so far.
So the length actually available for input ≈ context window − the space reserved for output; in multi-turn conversations, the earlier conversation history also counts toward the input.
The output token limit is a separate cap, usually far smaller than the context window. Note that it isn't a hard architectural limit: the model only sees one sequence, and in theory it could keep generating until the context window is full.
In practice this cap is determined jointly by two kinds of factors:

- Serving cost: decoding proceeds token by token in sequence, so the longer the output, the longer the request occupies the GPU and KV cache, and the more likely it is to time out; a cap makes scheduling and resource estimation easier on the serving side.
- Model capability: what the model sees during training are mostly responses of limited length; forcing it to generate overly long content makes the later part prone to repetition, drifting off topic, or structural breakdown.

The output limit to some extent reflects the length the model can reliably produce, which is also why models that emphasize long reasoning usually have noticeably higher output limits.

- [Context Rot: How Increasing Input Tokens Impacts LLM Performance](https://www.trychroma.com/research/context-rot)

## The Evolution of In-context Learning and CoT

Few-shot in-context learning has recently become less and less of a default practice, and the evolution of CoT illustrates this shift well:

- **Few-shot CoT**: [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903)  (Wei et al., 2022) provides a few examples with intermediate reasoning steps in the prompt, guiding the model to reason before answering, which greatly improves performance on math, commonsense and symbolic reasoning. This ability only emerges in sufficiently large models.
- **Zero-shot CoT**: [Kojima et al.](https://arxiv.org/abs/2205.11916) (2022) found that no examples are needed: just adding "Let's think step by step" elicits reasoning, showing that the model already has this ability and examples are just one way to trigger it.
- **Reasoning models**: CoT is internalized through training, so the model reasons on its own before answering; few-shot is not only unnecessary but can even hurt performance (as the DeepSeek-R1 paper points out).

The common reason behind all this: early base models had only learned next-token prediction, so when they saw an instruction they would just continue it as ordinary text without knowing to carry it out, which is why examples were needed to package the task in a "continue the pattern" form.
Later, through instruction tuning and RLHF, models learned that "an instruction should be followed by content that completes it", so a text description alone is enough for them to understand and carry out a task.
In addition, models tend to over-imitate surface features of the examples, such as length, sentence patterns and wording, so a common prompt engineering practice today is to distill the rules behind the examples into explicit instructions.
That said, when the target format or style is hard to describe in words, few-shot is still effective; in that case you should provide diverse examples and state that they are for reference only.
