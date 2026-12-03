---
title: "Stanford CME 295 Notes (5): LLM Systems and Inference"
description: "Study notes on Stanford CME 295 Lecture 5: the three key GPU specs and the two challenges LLMs pose for memory and compute; how FlashAttention uses online softmax, tiling and kernel fusion to keep the n×n matrices out of HBM; what DP, ZeRO, TP, PP, CP and EP each split in distributed training; and on the inference side, starting from prefill vs. decode, the roofline model and memory bound, how KV cache, PagedAttention, GQA, MLA, speculative decoding and MTP make decode faster and cheaper."
publishDate: 2026-11-07
coverImage:
  src: ./assets/cme295-lecture-5-llm-systems/cover.png
  alt: "Stanford CME 295 Lecture 5: LLM Systems cover"
tags: [Stanford CME 295, LLM, GPU, Distributed Training, Inference, 讀書筆記]
draft: false
sourceHash: dd087b88bb14fb91
---
:::caution[AI-translated]
This article was machine-translated from the original Chinese with AI assistance.

If anything reads oddly or looks wrong, please [leave a comment](#comments) and I'll fix it.
:::

> [!NOTE] Stanford CME 295 Notes Series
> 1. [Rethinking the Transformer from Attention](/en/posts/cme295-lecture-1-transformers/)
> 2. [LLM Architecture Choices, from BERT and GPT to MoE and RoPE](/en/posts/cme295-lecture-2-large-language-models/)
> 3. [How LLMs Are Trained, from Pre-training to RLHF and GRPO](/en/posts/cme295-lecture-3-llm-training/)
> 4. [Training LLMs with RL, from REINFORCE and PPO to GRPO](/en/posts/cme295-lecture-4-rl-with-llms/)
> 5. **LLM Systems, from FlashAttention to MTP (this post)**
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
> 7. [LLM Evaluation, from LaaJ to Benchmarks](/en/posts/cme295-lecture-7-llm-evaluation/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## The scale of LLMs and two challenges for the GPU

Lecture 2 mentioned that a model's loss decreases predictably as parameter count, training data and compute increase, so a stronger model means pushing toward larger scale. The LLM systems covered today are the techniques that make this scaling law happen in the real world.

Back to the name LLM first: Large actually has two aspects. One is the scale of the training data, usually hundreds of billions of tokens or more; the other is the size of the model itself, often billions or even trillions of parameters, and this huge parameter count is exactly why serving an LLM is expensive. Although today's mainstream LLMs are all Decoder-only with a relatively simple architecture, nearly all the parameters sit in the weight matrices of Attention and the FFN, which means inference involves an enormous amount of matrix multiplication. To make LLMs run in the real world, you have to use the GPU cleverly.

### FLOPs, FLOPS and the key GPU specs

Before talking about GPUs, let's review two terms that came up in Lecture 2 but didn't make it into my notes (watch the case of the s): FLOPs is the number of floating-point operations, a measure of how much computation a piece of work takes, e.g. training an LLM takes roughly $10^{25}$ FLOPs; FLOPS (or FLOP/s) is the number of floating-point operations completed per second, a measure of hardware compute capability:

![544](assets/cme295-lecture-5-llm-systems/file-20261106092427386.png)

When evaluating a GPU, the three most important specs are:

- TFLOPS: how many trillion floating-point operations it can complete per second, i.e. the GPU's compute speed.
- GPU memory (VRAM): the memory capacity on the GPU, which determines how much fits, including the model weights themselves and the intermediate values produced during inference (e.g. activations).
- GPU memory bandwidth: how fast data moves between VRAM and the compute units, which determines how quickly the compute units get the weights and data they need.

### Limited memory and expensive compute

Comparing these specs against the scale of LLMs, we hit the following two challenges:

- Limited memory: take a 100B-parameter model. If each parameter is stored in FP16 (2 bytes), the weights alone need 200GB, already beyond the memory of a single GPU (e.g. 141GB for the H200). Training is even worse: besides activations, you also have to store gradients and optimizer state.
- Expensive compute: both training and inference require massive amounts of matrix computation, so both are expensive.

Today's lecture focuses on solving these two challenges, namely how to fit the model on the GPU and how to make the model run fast.

## FlashAttention

Let's start inside a single GPU and see how these two challenges can be eased.

The first topic is [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022), whose goal is to make attention faster and more memory-efficient on a single GPU.

### Why standard attention goes in and out of HBM so often

The problem lay in the core computation of self-attention:

$$
\text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

where $S = QK^\top$ is an $n \times n$ matrix ($n$ is the sequence length), each element being the score of one query against one key. As sequences get long, this matrix becomes huge: with $n = 8192$ in FP16, a single head takes about 134MB.

But before understanding how FlashAttention handles this, we need to look at the memory hierarchy inside a GPU:

![604](assets/cme295-lecture-5-llm-systems/file-20261106204823828.png)

Here HBM (High Bandwidth Memory, i.e. the VRAM mentioned above) is off-chip memory, large but slow; SRAM is on-chip memory, located next to the compute units, small (only a few hundred KB per SM) but fast (off-chip means HBM is not on the GPU die but stacked as separate memory chips next to it, connected through wiring in the package; on-chip means built directly inside the GPU die, so data never has to leave the chip, which is much faster).

The compute units (CU) can only work directly on data in SRAM; data in HBM must first be moved into SRAM before it can be computed on. So the central idea of FlashAttention is to reduce the number of times data goes in and out of HBM.

The reason the standard approach goes in and out of HBM so often actually comes down to the softmax denominator:

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}
$$

The denominator can only be computed after the whole row has been processed (softmax is applied to each row of $S$ separately; the denominator sums one query's scores against all keys and never crosses rows, which is what makes the weights each query assigns to all keys sum to exactly 1). So standard self-attention is split into three steps, each of which has to go through HBM:

1. Compute S: read $Q$ and $K$ from HBM in blocks, compute $S = QK^\top$, and write it back to HBM.
2. Compute P: read $S$ from HBM, compute $P = \text{softmax}(S)$, and write it back to HBM.
3. Compute O: read $P$ and $V$ from HBM in blocks, compute $O = PV$, and write it back to HBM.

These computations can't simply be chained one after another because $S$ and $P$ are both $n \times n$, far exceeding SRAM capacity, and softmax has to wait for the whole row to arrive before normalizing, so the next step can't start early (in practice these three steps are three separate kernels; data in SRAM isn't kept after a kernel ends, so they can only hand off through HBM). The end result is that two $n \times n$ matrices travel in and out of HBM several times.

### Splitting softmax into a numerator N and a denominator D

FlashAttention found its breakthrough with a small trick: "look at softmax and the multiplication by $V$ together."

First fix one query, let its scores against the $n$ keys be $s = (s_1, \dots, s_n)$, and let the $n$ rows of $V$ be $v_1, \dots, v_n$ ($s_i$ is a scalar; $v_i$ is the value of the $i$-th token, a $d$-dimensional vector). The goal is to compute:

$$
\text{softmax}(s)\,v = \sum_{i=1}^{n} \frac{e^{s_i}}{\sum_{j=1}^{n} e^{s_j}} v_i
$$

that is, one row of $O$ (a weighted sum of all tokens' values). The key to this trick is that the denominator is the same constant for every term of the outer sum, so it can be pulled out entirely:

$$
\sum_{i=1}^{n} \frac{e^{s_i}}{\sum_{j=1}^{n} e^{s_j}} v_i = \frac{\sum_{i=1}^{n} e^{s_i} v_i}{\sum_{j=1}^{n} e^{s_j}} = \frac{N}{D}
$$

where $N$ is the numerator and $D$ is the denominator.

Once split apart, both are just sums along the key direction over the same set of keys, so they can be accumulated while reading, in a single pass ($i$ and $j$ are just dummy indices; the original formula uses different letters because the denominator is nested inside the outer sum, and after splitting, using the same letter is equivalent).

Define the "partial sums up to the $t$-th key" as:

$$
N_t = \sum_{i=1}^{t} e^{s_i} v_i, \qquad D_t = \sum_{j=1}^{t} e^{s_j}
$$

and we get the recurrence (you can also arrive at it inductively by plugging in actual numbers, as in the lecture):

$$
N_{t+1} = N_t + e^{s_{t+1}} v_{t+1}, \qquad D_{t+1} = D_t + e^{s_{t+1}}
$$

Each time a key and its corresponding value are read in, the new term is added to the current sum, and after all $n$ have been seen, $N_n / D_n$ is the answer.

Note that the point here is that the division happens only once at the end, so softmax's dependence on the whole row disappears.

### Numerical stability and online softmax

However, computing $e^{s_i}$ directly has numerical stability issues (the largest value FP16 can represent is about 65504, so once $s_i$ exceeds roughly 11, $e^{s_i}$ overflows).

The trick for numerical stability here is the concept every elementary schooler knows, "multiplying numerator and denominator by the same constant doesn't change the ratio" (but with a very cleverly chosen constant):

$$
\frac{N}{D} = \frac{C \times N}{C \times D}, \qquad C = e^{-\max_i s_i}
$$

This makes every term $e^{s_i - \max_i s_i} \le 1$ (smaller terms may underflow to 0, but their contribution was negligibly small anyway; and the term for the maximum is always $e^0 = 1$, so the denominator is at least 1 and there is no division by 0).

The problem is that while accumulating step by step, we don't yet know the maximum of the whole row, only the maximum seen so far, so we use a running max $m_t$ as the reference instead.

At the first step, $m_1 = s_1$:

$$
N_1 = e^{s_1 - m_1} v_1, \qquad D_1 = e^{s_1 - m_1}
$$

After reading the second key, the maximum may change: $m_2 = \max(s_1, s_2)$.

But $N_1$ was computed with $m_1$ as the reference, so it must first be multiplied by $e^{m_1 - m_2}$ to convert it to the new reference before it can be added to the new term (otherwise the elementary-school trick breaks!):

$$
N_2 = e^{m_1 - m_2} \cdot e^{s_1 - m_1} v_1 + e^{s_2 - m_2} v_2 = e^{s_1 - m_2} v_1 + e^{s_2 - m_2} v_2
$$

After multiplying by $e^{m_1 - m_2}$, the reference of the first term has indeed changed from $m_1$ to $m_2$, and the same reasoning applies to $D_2$.

Generalizing gives the online softmax update rule:

$$
\left\{\begin{matrix} m_{t+1} = \max(m_t, s_{t+1}), \qquad \alpha_t = e^{m_t - m_{t+1}} \\ N_{t+1} = \alpha_t N_t + e^{s_{t+1} - m_{t+1}} v_{t+1}, \qquad D_{t+1} = \alpha_t D_t + e^{s_{t+1} - m_{t+1}} \end{matrix}\right.
$$

where $m_{t+1}$ is the new reference and $\alpha_t$ converts the accumulated result so far to the new reference (if the maximum didn't change, $\alpha_t = 1$).

After all $n$ keys have been seen, $m_n = \max_i s_i$; numerator and denominator carry the same $e^{-m_n}$, which cancels exactly in the division, so the result is identical to the original softmax (FlashAttention is exact attention, not an approximation).

In practice you can start from $m_0 = -\infty$, $N_0 = 0$ (the zero vector, since $N$ accumulates $d$-dimensional vectors) and $D_0 = 0$ and apply the same rule; the first step naturally yields $m_1 = s_1$ ($\alpha_0 = e^{-\infty} = 0$, multiplied by $N_0$ and $D_0$ which are already 0, so it doesn't affect the result).

### Tiling and kernel fusion

With this trick, the whole attention can be done in SRAM via tiling: read one row block of $Q$ into SRAM and keep it fixed, then stream in column blocks of $K^\top$ paired with the corresponding row blocks of $V$ one at a time (the $i$-th key and the $i$-th value belong to the same token). For each block read in, compute the scores and update $m$, $N$ and $D$; a used block is simply overwritten by the next one. After scanning all of $K$ and $V$, compute $N_n / D_n$, write this block's $O$ back to HBM, then move on to the next $Q$ block. Throughout the process neither $S$ nor $P$ is written to HBM, the intermediate values all stay in SRAM, and only the final $O$ is written back once.

In other words, because softmax's dependence on the whole row is gone, computing the scores, updating the accumulators and multiplying by $V$, which previously had to be split into three kernels handing off through HBM, can now be done in a single kernel. This is what's called kernel fusion (a kernel is a function executed on the GPU; data in SRAM isn't kept after a kernel ends):

<iframe src="/interactive/cme295-flashattention-steps/index.html" width="100%" height="640" loading="lazy" title="FlashAttention 逐塊計算單一 query 的互動示意" data-autoheight style="border:0;overflow:hidden"></iframe>

To make the values easy to see, the animation above puts only one token in each block; in reality each block contains tens to hundreds of tokens. The math is unchanged, it just processes a whole block at a time (also, fixing $Q$ and streaming $K$ and $V$ is the loop order of FlashAttention-2; the original FlashAttention ran $K$ and $V$ in the outer loop, so each block processed required reading each $Q$ block's partial result from HBM, updating it and writing it back, though $S$ and $P$ were still never written to HBM).

### Recomputation in the backward pass and experimental results

So far we've dealt with the forward pass, but training also has a backward pass, and computing gradients requires $S$ and $P$; the standard approach stores them in HBM for the backward pass. FlashAttention's second idea, however, is that sometimes recomputing is cheaper than storing. So during the forward pass it stores only one extra statistic per row (the logsumexp made up of $m_n$ and $D_n$), and in the backward pass it uses the same tiling to recompute $S$ and $P$ block by block in SRAM.

Even though recomputation adds compute, it saves a great deal of time reading and writing HBM, so overall it's actually faster.

The experimental results confirm this. In the paper's attention benchmark on GPT-2 medium (seq. length 1024, A100 GPU, forward + backward), FlashAttention's compute goes up from 66.6 GFLOPs to 75.2 GFLOPs (the extra comes mainly from recomputation in the backward pass), but HBM reads/writes drop from 40.3 GB to 4.4 GB, and runtime drops from 41.7 ms to 7.3 ms. More compute yet faster, because attention is a memory-bound operation (the GPU's time is spent mainly waiting for data to arrive from HBM, not on the computation itself); what FlashAttention improves is the memory bandwidth bottleneck mentioned earlier, not TFLOPS. Later versions continued optimizing for new GPU generations, including [FlashAttention-2](https://arxiv.org/abs/2307.08691) (Dao, 2023), [FlashAttention-3](https://arxiv.org/abs/2407.08608) (Shah et al., 2024) for the Hopper architecture, and FlashAttention-4 for the Blackwell architecture.

To sum up, FlashAttention addresses both challenges from earlier: on the memory side, it avoids materializing the whole $n \times n$ attention matrix (i.e. never actually storing the whole matrix in memory, bringing the extra usage down from $O(n^2)$ to $O(n)$); on the speed side, it greatly reduces HBM reads and writes.

But it only optimizes the attention step; 200GB of model weights still won't fit on a single GPU, which is exactly the problem distributed training addresses next.

## Distributed training

### What has to be stored during training, and Adam's optimizer state

This part is about spreading training across multiple GPUs, so first let's take stock of what actually needs to be stored on the GPU during training.

Each training step can be split into the forward pass, the backward pass and the weights update, and each stage leaves behind data that needs to be stored:

- Parameters: the model parameters themselves, ranging from billions to trillions.
- Activations: the intermediate outputs of each layer during the forward pass, needed for computing the loss and later the gradients; their size depends on model size, batch size and context length.
- Gradients: the $\nabla \mathcal{L}(\theta_t)$ computed in the backward pass, one per parameter, used to update the weights.
- Optimizer state: the extra state the optimizer needs to update the weights.

Taking the most commonly used [Adam](https://arxiv.org/abs/1412.6980) (Kingma et al., 2014) as an example (in practice, [AdamW](https://arxiv.org/abs/1711.05101) (Loshchilov et al., 2017), which adds decoupled weight decay, is more common), the update rule is:

$$
\theta_{t+1} \leftarrow \theta_t - \alpha \frac{m_t}{\sqrt{v_t} + \epsilon}, \qquad \left\{\begin{matrix} m_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1)\nabla \mathcal{L}(\theta_t) \\ v_t \leftarrow \beta_2 v_{t-1} + (1-\beta_2)(\nabla \mathcal{L}(\theta_t))^2 \end{matrix}\right.
$$

where $\alpha$ is the learning rate, $m_t$ is the moving average of the gradient (first moment), and $v_t$ is the moving average of the squared gradient (second moment), meaning each parameter needs two extra pieces of state (note that $\alpha$, $m_t$ and $v_t$ here have nothing to do with FlashAttention's scaling factor, running max and value; the names just happen to collide).

Add all of this up and you'll find training eats far more memory than inference. With the common mixed precision training as an example (parameters and gradients stored in FP16, while the optimizer keeps a separate FP32 copy of the parameters plus $m_t$ and $v_t$), each parameter needs $2 + 2 + (4 + 4 + 4) = 16$ bytes. The 100B-parameter model from earlier needs 1.6TB for these model states alone, not counting activations, while an H200 has only 141GB.

### Splitting the data: DP and ZeRO

So training inevitably has to split this data across multiple GPUs. The first family of approaches works on the data:

- DP (Data Parallelism): each GPU holds a full copy of the model and processes a different data batch; after the backward pass, all-reduce (summing the values from all GPUs and giving every GPU the summed result) synchronizes the gradients so all replicas make the same update. It processes more data at once and speeds up training, but saves no memory at all: each GPU still has to store the full 16 bytes/parameter, and the cost is a gradient synchronization every step.

  ![409](assets/cme295-lecture-5-llm-systems/file-20261106222008557.png)

- ZeRO (Zero Redundancy Optimizer): DP's waste is that every GPU stores identical model states. [ZeRO](https://arxiv.org/abs/1910.02054) (Rajbhandari et al., 2019) splits this redundant data into $N_d$ shards ($N_d$ is the number of DP GPUs), with each GPU holding only one of them. Note that ZeRO splits storage, not computation: it's still essentially DP, each GPU still processes its own batch, runs the full model's forward and backward, and computes the gradients for all parameters. The split is possible because Adam's update is elementwise (updating $\theta_k$ only needs its own $g_k$, $m_k$ and $v_k$), so all parameters can be flattened into one vector and cut into $N_d$ segments, with each GPU responsible for updating only one segment. It comes in three stages depending on how much is split: ZeRO-1 splits only the optimizer state; after the backward pass the gradients are synchronized first, each GPU updates its segment of parameters with the $m$ and $v$ it holds, then all-gather (collecting the pieces from each GPU so every GPU gets the full result) reassembles the full parameters. ZeRO-2 also splits the gradients, using reduce-scatter (sum, then each GPU gets only the segment it's responsible for) instead of all-reduce, because each GPU only updates its own segment of parameters, so after summing, the gradients of the other segments are of no use and needn't be kept. ZeRO-3 splits even the parameters: each layer all-gathers its full parameters right before forward and backward and discards them after use. Although each parameter is updated by only one GPU, the gradient it uses already sums the results from all GPUs, and after the update it's synchronized back to every GPU, so the result is identical to DP.

  As a result, the memory per parameter drops from 16 bytes to $4 + 12/N_d$, $2 + 14/N_d$ and $16/N_d$ bytes respectively; ZeRO-1 and 2 have the same communication volume as DP (one all-reduce is equivalent to one reduce-scatter plus one all-gather anyway), while ZeRO-3, because it repeatedly gathers parameters, increases communication to 1.5 times that of DP:

  ![487](assets/cme295-lecture-5-llm-systems/file-20261106222143584.png)

### Model parallelism: TP, PP, CP and EP

But DP and ZeRO both split model states; each GPU still has to run the full model's computation, and activations aren't reduced either.

The other family is model parallelism, which splits the model's computation itself across multiple GPUs. Depending on how it's split, there are the following kinds:

- TP (Tensor Parallelism): split the weight matrices within a single layer. Taking the FFN in [Megatron-LM](https://arxiv.org/abs/1909.08053) (Shoeybi et al., 2019) as an example, the first matrix is split along columns into $A = [A_1, A_2]$ and each GPU computes $Y_i = \text{GeLU}(XA_i)$ on its own (because $XA = [XA_1, XA_2]$ and GeLU is elementwise, no data exchange is needed first); the second matrix is split along rows into $B = [B_1; B_2]$, and since $YB = Y_1 B_1 + Y_2 B_2$, a single all-reduce at the end sums the results from each GPU. Attention is simply split by head (each head is computed independently anyway). Each GPU only needs to store part of the parameters (plus the corresponding gradients and optimizer state) and activations, but every layer needs an all-reduce in both forward and backward. The communication is frequent and sits on the critical path of the computation, so TP is usually used only within one machine over high-speed interconnects like NVLink (the H200's NVLink is 900GB/s, PCIe Gen5 only 128GB/s).

  ![616](assets/cme295-lecture-5-llm-systems/file-20261107100635738.png)

- PP (Pipeline Parallelism): split the model by layer, with each GPU responsible for only a few consecutive layers ([GPipe](https://arxiv.org/abs/1811.06965) (Huang et al., 2018)). GPUs only need to pass the activations at the boundaries (gradients during backward), far less communication than TP, so it can be used across machines. The cost is that each GPU has to wait for the previous stage to finish before starting; sending only one batch at a time means only one GPU is working at any moment. GPipe splits the batch into multiple micro-batches fed into the pipeline in sequence, but there are still bubbles of idle GPUs at the start and end (with $p$ stages and $m$ micro-batches, the idle fraction is about $\frac{p-1}{m+p-1}$, about 43% with the 4 stages and 4 micro-batches in the figure), and the more micro-batches, the more activations each GPU has to hold temporarily.

  ![547](assets/cme295-lecture-5-llm-systems/file-20261107101152485.png)

- CP (Context Parallelism): split along the sequence length, with each GPU responsible for only one segment of tokens. Taking [Ring Attention](https://arxiv.org/abs/2310.01889) (Liu et al., 2023) as an example, each GPU keeps its own query block fixed, while key and value blocks are passed in turn around GPUs arranged in a ring, and the attention result is updated each time a block is received (the FFN is computed per token anyway and needs no communication).

  Take two tokens and two GPUs as an example: initially GPU-1 holds the 1st token's $Q_1, K_1, V_1$ and GPU-2 holds the 2nd token's $Q_2, K_2, V_2$. At first each GPU can compute attention with the key and value it has, e.g. GPU-1 initializes the accumulators $m, N, D$ with $Q_1$ against $K_1, V_1$, while passing its own $K, V$ to the next GPU; in the second step GPU-1 receives $K_2, V_2$ and GPU-2 receives $K_1, V_1$, and each merges the new block into its accumulators using the online softmax update rule, computing $N / D$ after seeing all blocks. Throughout, queries and outputs never leave their original GPU; only keys and values flow around the ring. However, Decoder-only LLMs have a causal mask, and $Q_1$ can't see the 2nd token, so GPU-1 simply skips the block after receiving $K_2, V_2$, and only GPU-2 needs $K_1, V_1$ (this also means earlier GPUs have less work, so in practice the token assignment is rearranged to balance the load). This is the same online softmax trick as FlashAttention streaming $K$ and $V$ through SRAM, just with SRAM replaced by other GPUs. It spreads activations across GPUs along the sequence length and is key to training long contexts; the cost is passing KV blocks, but the next block can be sent while the current one is being computed, so communication time can overlap with computation.

  ![515](assets/cme295-lecture-5-llm-systems/file-20261107101404958.png)

- EP (Expert Parallelism): designed specifically for MoE (Mixture of Experts). Recall MoE: the FFN layer is replaced by multiple experts, and a router $G$ picks which expert each token is sent to. [GShard](https://arxiv.org/abs/2006.16668) (Lepikhin et al., 2020) puts different experts on different GPUs, while the other layers (e.g. attention) have a copy on each GPU and process their own data. After gating, tokens are sent via all-to-all dispatch (every GPU distributes data to all other GPUs) to the GPU responsible for that expert, and after computation are sent back to the original GPU with all-to-all combine. Since most of an MoE's parameters are concentrated in the experts, EP spreads the parameters effectively; the cost is two all-to-alls per MoE layer, and if the router favors certain experts, the GPUs responsible for them get overloaded (load imbalance).

  ![](assets/cme295-lecture-5-llm-systems/file-20261107101554122.png)

### Why not parallelize as much as possible

All of the methods above spread memory out, but in practice we don't parallelize as much as possible, mainly because of the following three constraints:

- Low utilization: the finer the split, the less work each GPU gets, and the larger the share of time spent waiting on communication or bubbles.
- GPUs are expensive: every extra GPU is extra cost, and an idle GPU is pure waste.
- Communication cost: bandwidth between GPUs is far lower than HBM (the H200's HBM bandwidth is 4.8TB/s, NVLink is 900GB/s), and the more communication, the more easily time gets stuck on transfers.

So in practice the methods are combined according to their communication characteristics, e.g. TP, which communicates most frequently, is kept within one machine, while PP and DP scale across machines.

To sum up, distributed training also addresses both challenges from earlier: on the memory side, it spreads parameters, activations, gradients and optimizer state across multiple GPUs; on the speed side, DP processes different batches in parallel, while model parallelism parallelizes the computation of the model itself.

## Inference optimizations

### Prefill and decode

A trained model ultimately has to be served. Let's open the discussion of inference performance with a question: which of these two requests is faster?

1. Input 10 tokens (asking the model to write a bedtime story), output 10,000 tokens.
2. Input 10,000 tokens (a long description), output 10 tokens.

The answer is the second, because processing input and producing output have very different costs.

The total time of a request can be broken down as:

![405](assets/cme295-lecture-5-llm-systems/file-20261107110724363.png)

where $T_\text{queue}$ is the time spent waiting in the queue to be processed; $T_\text{prefill}$ is the time to process the whole prompt and produce the first output token; $O$ is the number of output tokens, and each of the remaining $O - 1$ tokens takes $T_\text{per output token}$ (this phase is called decode).

Prefill is fast because all of the prompt's tokens are known and can be computed in parallel in a single forward pass (just like the forward pass in training, relying on the causal mask so each token only sees the tokens before it); decode is auto-regressive, each step has to wait for the previous token to be generated before it can start, so tokens can only be produced one by one in sequence.

### Three metrics and the improvement goals

From this formula, three common metrics can be defined:

- TTFT (Time To First Token): the time from sending the request to receiving the first token, i.e. $T_\text{queue} + T_\text{prefill}$, which determines how long the user waits before seeing the response start to appear.
- TPOT (Time Per Output Token): the generation time per output token after the first, i.e. $T_\text{per output token}$, which determines how fast the text streams afterwards.
- TTLT (Time To Last Token): the time to receive the last token, i.e. the whole $T_\text{request}$.

The first two depend only on the system itself and map directly to how the user experiences it, so they're the metrics infra work cares about most. TTLT, on the other hand, depends on the number of output tokens $O$, which is determined by the model's behavior and the task (e.g. a reasoning model first produces lots of thinking tokens), not something infra can control, so it's less often the target of improvements.

Also, the cost difference between prefill and decode is reflected in pricing: output token prices at [OpenAI](https://openai.com/api/pricing/), [Anthropic](https://docs.claude.com/en/docs/about-claude/pricing) and [Google](https://ai.google.dev/gemini-api/docs/pricing) are usually around 5 times the input token price, meaning generating a token costs far more than reading one in.

So the improvement goals of an inference system can be summarized as these three:

- Fast: TTFT $< \tau_1$ and TPOT $< \tau_2$.
- High quality: Quality $> Q_\text{min}$.
- Cheap: cost per generated token $< C_\text{max}$.

### From the H200 spec sheet to the roofline model

Quality mainly depends on the model itself, so what infra can control is just fast and cheap. But to achieve these two, we first need to go back to the [H200](https://www.nvidia.com/en-us/data-center/h200/) specs mentioned earlier and define them more precisely:

- Computational throughput: how many operations can be completed per second, in FLOPS. The lower the precision, the higher the TFLOPS: from 34 TFLOPS in FP64, to 1,979 TFLOPS in FP16, to 3,958 TFLOPS in FP8 (Tensor Cores are compute units dedicated to matrix multiplication, so they're much faster at the same precision; also, the Tensor Core figures on the spec sheet are measured with sparsity, and regular dense computation is about half).
- Memory bandwidth: how much data can be moved from HBM per second, in bytes/s; 4.8TB/s for the H200.
- Arithmetic intensity: how many operations are done per byte moved, i.e. $I = \frac{\text{FLOPs}}{\text{bytes moved}}$, in FLOPs/byte, which depends on the algorithm itself (the first two are hardware specs).

Putting these numbers back onto the GPU architecture diagram, the orders of magnitude are roughly:

![417](assets/cme295-lecture-5-llm-systems/file-20261107110055599.png)

You can see that compute speed $\gg$ data movement speed, and the relationship between the two can be described with the [roofline model](https://dl.acm.org/doi/10.1145/1498765.1498785):

![607](assets/cme295-lecture-5-llm-systems/file-20261107111646600.png)

According to this model, the upper bound on the throughput an operation can achieve is:

$$
P_\text{roof} = \min(P_\text{max},\; I \times B_\text{HBM})
$$

where $I$ is the arithmetic intensity defined above, $P_\text{max}$ is the GPU's peak compute, and $B_\text{HBM}$ is the memory bandwidth. The unit of $I \times B_\text{HBM}$ is (FLOPs/byte) × (bytes/s) = FLOPs/s, representing "the compute speed that the data movement speed can sustain," i.e. how many bytes can be moved in per second times how many operations can be done per byte.

When $I$ is small, the compute units keep waiting for data and throughput is limited by $I \times B_\text{HBM}$, which is called memory bound; when $I$ is large enough, data arrives in time and throughput hits $P_\text{max}$, which is called compute bound. The boundary between the two (the ridge point) is:

$$
I^\star = \frac{P_\text{max}}{B_\text{HBM}}
$$

Using the H200's roughly 989 TFLOPS BF16 dense and 4.8TB/s, $I^\star \approx 206$ FLOPs/byte, meaning you need at least about 200 operations per byte moved to keep the compute units fed (when I said earlier that attention is memory-bound, this is what it means: it falls to the left of the ridge point).

### Why decode is memory bound

This model explains the speed difference between prefill and decode. Consider a $d \times d$ weight matrix (BF16, 2 bytes per element): each decode step processes only 1 token, which is a matrix-vector multiplication with about $2d^2$ FLOPs of compute (one multiply and one add per weight), yet $2d^2$ bytes of weights have to be read in from HBM, so $I \approx 1$ FLOP/byte, far below $I^\star$, a textbook memory bound case; prefill computes $L$ tokens together, so the same weights are reused $L$ times, the compute becomes $2Ld^2$ while the data moved stays almost the same, $I \approx L$, and once the prompt is long enough it becomes compute bound.

In other words, decode isn't slow because of a large amount of compute, but because every generated token requires moving the entire model's weights from HBM all over again, so the compute units spend most of their time waiting for data. This is also why output tokens are more expensive.

So the inference improvements discussed next basically revolve around raising decode's arithmetic intensity, or reducing the amount of data it has to move.

## KV cache and its three problems

As mentioned above, decode is slow because every step has to move a lot of data from HBM, so the following improvements focus on the attention layer.

### How KV cache works and what it costs

First look at what attention does during decode: when generating a new token at step $t$, its query has to interact with the keys and values of all previous tokens:

$$
o_t = \text{softmax}\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_k}}\right) V_{1:t}
$$

where $q_t$ is the new token's query and $K_{1:t}$, $V_{1:t}$ are the matrices stacking the keys and values of tokens 1 through $t$.

If the forward pass were rerun every step, the keys and values of all previous tokens would have to be recomputed, but these computations are entirely redundant (because of the causal mask, each token's representation at every layer depends only on itself and the tokens before it; tokens added later don't change them, so old tokens' keys and values never change).

What KV cache does is store the keys and values already computed; each step only needs to compute the new token's $q_t, k_t, v_t$, append $k_t, v_t$ to the cache, and compute attention with $q_t$ against the whole cache (queries don't need to be cached, because an old token's query is only used at its own step and never again).

Taking "a cute teddy bear" as an example, when generating teddy bear, $k_\text{a}, k_\text{cute}$ and $v_\text{a}, v_\text{cute}$ are read directly from the cache, and only $q_\text{teddy bear}, k_\text{teddy bear}, v_\text{teddy bear}$ need to be newly computed:

![899](assets/cme295-lecture-5-llm-systems/file-20261107113049766.png)

So in practice, besides producing the first output token, prefill also computes the keys and values of the whole prompt in one go and fills them into the KV cache, and subsequent decode only needs to keep appending to the end of the cache.

But the cost is obviously memory: each token has to store a key and a value at every layer and every head, with a size of:

$$
2 \times n_\text{layers} \times n_\text{heads} \times d_\text{head} \times \text{bytes per element}
$$

The leading 2 stands for one copy each of key and value. Taking Llama 2 7B as an example (32 layers, 32 heads, $d_\text{head} = 128$, FP16), each token needs about 0.5MB, and a 4,096-token sequence needs about 2GB. Moreover, every decode step has to read the whole cache from HBM once, making the already memory-bound decode even heavier on bandwidth.

The same idea extends to cross-request prompt caching: if multiple requests share the same beginning (e.g. the same system prompt or document), the KV cache of that prefix can be reused directly, saving the repeated prefill.

This is also reflected in the pricing of [OpenAI](https://openai.com/api/pricing/), [Anthropic](https://docs.claude.com/en/docs/about-claude/pricing) and [Google](https://ai.google.dev/gemini-api/docs/pricing): input that hits the cache is priced at only about 1/10 to 1/20 of regular input, while writing to the cache is slightly more expensive than regular input, and the longer it's kept, the more it costs.

### PagedAttention: managing memory in blocks

With KV cache in place, the next question is how to manage this memory.

The naive approach reserves a contiguous chunk of memory for each request in advance, large enough for the prompt plus the maximum possible output length. But the actual output is often shorter than the limit, so the extra reserved part sits idle and no other request can use it; when many requests of different lengths coexist, memory is littered with these unusable gaps (fragmentation).

[PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023) borrows the paging concept from the operating system's virtual memory: split the KV cache into fixed-size blocks, each storing the keys and values of $B$ tokens, allocate new blocks only when needed, and blocks don't have to be contiguous in memory; a lookup table records where each request's n-th block actually lives. This way, each request wastes at most the unfilled space in its last block (fewer than $B$ tokens):

![251](assets/cme295-lecture-5-llm-systems/file-20261107113740387.png)

Taking $B = 3$ and two requests as an example, the system first splits GPU memory into physical blocks and puts them into a shared pool.

Request A's prompt has 6 tokens, which exactly fill 2 blocks during prefill; it gets physical blocks 7 and 1 from the pool, and the block table records "logical 0 → 7, logical 1 → 1"; request B's prompt has 2 tokens, gets physical block 4, and fills only 2 slots.

Once decode starts, A's 7th token, because the existing blocks are all full, takes another physical block 2 from the pool and adds "logical 2 → 2" to the table, and the 8th token continues filling block 2; B's 3rd token fills the remaining 1 slot of block 4, and its 4th token gets physical block 5. At this point A's and B's blocks are interleaved in memory (1, 2, 7 belong to A; 4, 5 belong to B), but each request can find its own keys and values in order through its own block table, and the attention kernel also reads block by block according to the table when computing.

When A finishes generating, its 8 tokens occupy 3 blocks, wasting only 1 slot in the last one, and all 3 blocks are returned to the pool, immediately available to B or new requests.

Note that the block size $B$ itself is a tradeoff: the smaller $B$, the less waste, but the more blocks, and the larger the overhead of table lookups and scattered reads; the larger $B$, the smaller the overhead, but the more space the last block may waste. In practice $B = 16$ is common.

### GQA: letting query heads share keys and values

However, PagedAttention only solves "how to store it"; the size of the KV cache itself doesn't change. Each token still has to store a key and a value at every layer and every head, so there are still too many vectors.

This is exactly the problem that shared attention heads, covered in [my Lecture 2 notes](/en/posts/cme295-lecture-2-large-language-models/#mha-mqa-and-gqa-sharing-k-and-v), can address; here I'll just quickly review the key points.

Shared attention heads divide the $h$ query heads into $G$ groups, with the query heads in the same group sharing one set of key and value heads, so the KV cache size drops from $2 \times n_\text{layers} \times h \times d_\text{head}$ to $2 \times n_\text{layers} \times G \times d_\text{head}$, only $G/h$ of the original. There are three kinds depending on $G$: with $G = 1$, all query heads share one set of keys and values, called [MQA](https://arxiv.org/abs/1911.02150) (Multi-Query Attention, Shazeer, 2019); with $G = h$, each query head has its own set, which is the original MHA (Multi-Head Attention); anything in between is [GQA](https://arxiv.org/abs/2305.13245) (Grouped-Query Attention, Ainslie et al., 2023).

![458](assets/cme295-lecture-5-llm-systems/file-20261107115017521.png)

But the memory savings come at a price: in MHA, each head can project tokens into its own key and value space, capturing different aspects of the relationships; after sharing, the query heads in a group can only distribute attention over the same set of keys and values, so the model's expressiveness goes down.

MQA compresses keys and values down to a single set; it saves the most, but quality drops noticeably and training is less stable. GQA strikes a balance between the two, with quality close to MHA and inference speed close to MQA, so it has become a common choice for today's mainstream models.

For example, with $h = 24$ and $G = 2$ (see the model card of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)), the KV cache is only $2/24$ of the original, a saving of over 90%.

### MLA: storing only a compressed latent vector

GQA reduces the "number" of vectors, but each key and value vector itself is still long: each token has to store $2 \times h \times d_\text{head}$ numbers at every layer.

MLA, proposed in [DeepSeek-V2](https://arxiv.org/abs/2405.04434) (DeepSeek-AI, 2024), takes a different direction: instead of storing keys and values directly, it stores a compressed low-dimensional representation and restores them when needed:

![466](assets/cme295-lecture-5-llm-systems/file-20261107120310802.png)

Originally each head has its own projection matrix that projects the token's hidden state $x_t$ directly into a key, i.e. $k_t^{(i)} = W_K^{(i)} x_t$ ($i = 1, \dots, h$, and likewise for value):

![470](assets/cme295-lecture-5-llm-systems/file-20261107120335738.png)

MLA splits this projection into two stages: first a down-projection shared by all heads compresses $x_t$ into a low-dimensional latent vector, then each head's own up-projection restores the key and value:

$$
c_t = W^{D} x_t, \qquad k_t^{(i)} = W_K^{U(i)} c_t, \qquad v_t^{(i)} = W_V^{U(i)} c_t
$$

where the dimension $d_c$ of $c_t$ is far smaller than $2 \times h \times d_\text{head}$ (equivalent to constraining the original projection matrix to the low-rank form $W_K^{(i)} = W_K^{U(i)} W^D$). Since every head's key and value can be computed from the same $c_t$, the KV cache only needs to store $c_t$:

![570](assets/cme295-lecture-5-llm-systems/file-20261107120413726.png)

But someone might ask: doing this, wouldn't every decode step have to restore the $c_j$ in the cache into keys and values, adding a lot of computation?

The clever part of MLA is that this restoration step can be absorbed into other matrices. Take the attention score as an example:

$$
q_t^{(i)\top} k_j^{(i)} = q_t^{(i)\top} W_K^{U(i)} c_j = \left(W_K^{U(i)\top} q_t^{(i)}\right)^\top c_j
$$

As long as $W_K^{U(i)}$ is first merged into the query side, the score can be computed directly between the query and the latent $c_j$, with no need to restore the key at all; on the value side, $W_V^{U(i)}$ can likewise be merged into the output projection matrix $W_O$ (the only exception is RoPE: it rotates query and key according to position, which breaks the merge above, so DeepSeek-V2 uses an extra small key shared by all heads dedicated to carrying positional information, called decoupled RoPE).

With DeepSeek-V2's settings ($h = 128$, $d_\text{head} = 128$, $d_c = 512$, plus a 64-dimensional RoPE key), each token only needs to store 576 numbers per layer, whereas MHA stores $2 \times 128 \times 128 = 32{,}768$, less than 2%, equivalent to GQA with only 2.25 groups. Unlike GQA, which forces the heads in a group to use exactly the same keys and values, MLA still lets each head get different keys and values through its own up-projection, so in the paper's experiments its quality is even slightly better than MHA.

The cost is the extra down-projection and up-projection computation, but decode is memory-bound anyway, so trading a bit more compute for less data movement is exactly a good deal.

### Three problems, three solutions

To sum up, KV cache originally had three problems, each matched by a solution:

- Fragmented memory: PagedAttention manages memory in units of blocks.
- Too many vectors: GQA lets multiple query heads share keys and values.
- Vectors too long: MLA stores only a compressed latent vector.

## Speculative decoding and MTP

### Speculative decoding: guess first, then verify

As mentioned earlier, decode is memory-bound: every generated token requires moving the entire model's weights once. But if one forward pass could process multiple tokens, the same weights could be reused, at almost the same cost as processing one token (just like prefill).

[Speculative decoding](https://arxiv.org/abs/2302.01318) (Chen et al., 2023) exploits exactly this: first use a small draft model to quickly guess $k$ tokens in sequence, then have the original large model (the target model) verify them all at once in a single forward pass.

Taking "my teddy bear" as an example, the draft model guesses the 4 tokens "is cute and smart", and the target model appends them to the context and runs one forward pass, obtaining the probability distributions $T_1, \dots, T_{k+1}$ for every position at once (the distribution at the $i$-th position is used to check the $i$-th guess):

![518](assets/cme295-lecture-5-llm-systems/file-20261107121139440.png)

Then check the guesses in order starting from the first. Let $x$ be the token the draft model guessed at the $i$-th position and $D_i$ the draft model's distribution at that position:

- If $T_i(x) \ge D_i(x)$: the target model is more confident than the draft model, so accept directly.
- Otherwise accept with probability $T_i(x) / D_i(x)$ and reject with probability $1 - T_i(x) / D_i(x)$.

Once a guess is rejected, a token is resampled from the corrected distribution $[T_i - D_i]_+$ (keeping only the part where $T_i > D_i$ and renormalizing), and all subsequent guesses are discarded. If all $k$ guesses are accepted, one extra token can be sampled for free from $T_{k+1}$ (when the target model verifies, its input is the context plus all $k$ guesses, and the output at every position is a "next token" distribution, so the output $T_{k+1}$ at the last guessed position gets computed along with everything else; since all $k$ guesses were accepted, the preceding text $T_{k+1}$ is based on is entirely valid, so it equals the target model's correct distribution for the next token, with no extra forward pass needed. Conversely, as soon as a guess is rejected partway, the distributions at all later positions are built on wrong preceding text and can only be discarded). So each round produces at least 1 and at most $k + 1$ tokens.

### Why the output distribution is unchanged

The key to this set of rules is that the finally sampled token has exactly the same distribution as sampling directly from the target model, i.e. $P(X = x) = T(x)$, where $X$ is the final output token (below we fix a single position and drop the subscript $i$). The final token either comes from an accepted guess or from resampling after a rejection; the two are mutually exclusive, so it can be split into two terms (law of total probability):

$$
P(X = x) = P(X = x \cap \text{accepted}) + P(X = x \cap \text{rejected})
$$

Then expand each with the multiplication rule ($P(A \cap B) = P(A)\,P(B \mid A)$):

$$
P(X = x) = P(D = x)\,P(\text{accept} \mid D = x) + P(\text{rejected})\,P(X = x \mid \text{rejected})
$$

In the first term, when accepted, the output is the token the draft model guessed, so the event $X = x$ is the same as the draft model guessing $x$.

The probability that the draft model guesses $x$ is $D(x)$, and combining the two cases above, the acceptance probability can be written as $\min\left(1, \frac{T(x)}{D(x)}\right)$ (1 when $T(x) \ge D(x)$, otherwise $\frac{T(x)}{D(x)}$), so:

$$
P(D = x)\,P(\text{accept} \mid D = x) = D(x) \min\left(1, \frac{T(x)}{D(x)}\right) = \min(D(x), T(x))
$$

The last step multiplies the positive number $D(x)$ into the $\min$.

Now the second term: after a rejection, resampling is done from the corrected distribution, so:

$$
P(X = x \mid \text{rejected}) = \frac{\max(0,\, T(x) - D(x))}{\sum_{x'} \max(0,\, T(x') - D(x'))}
$$

The denominator normalizes so all tokens' probabilities sum to 1, and the total probability of rejection is:

$$
\begin{aligned} P(\text{rejected}) &= 1 - P(\text{accepted}) \\ &= 1 - \sum_{x'} P(X = x' \cap \text{accepted}) \\ &= 1 - \sum_{x'} \min(D(x'), T(x')) \\ &= 1 + \sum_{x'} \max(-D(x'), -T(x')) \\ &= \sum_{x'} T(x') + \sum_{x'} \max(-D(x'), -T(x')) \\ &= \sum_{x'} \max(T(x') - D(x'),\, 0) \end{aligned}
$$

Here the second line sums over all tokens that could be accepted, the third line plugs in the result of the first term, the fourth line uses $\min(a, b) = -\max(-a, -b)$, the fifth line uses $\sum_{x'} T(x') = 1$ ($T$ is a probability distribution), and the last line merges the two sums, using $a + \max(b, c) = \max(a + b, a + c)$ to move $T(x')$ inside the $\max$.

Notice that $P(\text{rejected})$ is exactly the normalizing denominator of the resampling, so multiplying the two cancels it:

$$
P(\text{rejected})\,P(X = x \mid \text{rejected}) = \max(0,\, T(x) - D(x))
$$

Finally, add the two terms:

$$
P(X = x) = \min(D(x), T(x)) + \max(0,\, T(x) - D(x))
$$

and consider two cases:

$$
\begin{aligned} &\text{If } D(x) \le T(x)\text{, then } P(X = x) = D(x) + (T(x) - D(x)) = T(x) \\ &\text{If } D(x) \ge T(x)\text{, then } P(X = x) = T(x) + 0 = T(x) \end{aligned}
$$

So for every token $x$, $P(X = x) = T(x)$. In other words, speculative decoding is purely a speedup and doesn't change the model's output quality.

### Conditions for a speedup, and DistillSpec

For it to actually be faster, two conditions are needed:

- The draft model must be clearly faster than the target model, otherwise the cost of guessing eats up the time saved.
- The draft model's distribution must be close to the target model's, so guesses are often accepted and each round produces multiple tokens.

The second can be achieved with knowledge distillation ([DistillSpec](https://arxiv.org/abs/2310.08461) (Zhou et al., 2023)), i.e. having a small student model learn from a large teacher model ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). Rather than learning only which token the teacher finally chose, it learns the teacher's entire probability distribution, using KL divergence to measure the gap between the two:

$$
\text{KL}(\hat{y}^T \| \hat{y}^S) = \sum_i \hat{y}^T_{(i)} \log \frac{\hat{y}^T_{(i)}}{\hat{y}^S_{(i)}}
$$

where $\hat{y}^T$ and $\hat{y}^S$ are the output distributions of the teacher and the student (the superscript $T$ here stands for teacher; it just happens to share a letter with the target model's distribution $T_i$ from earlier). The full distribution carries more information than a single answer, e.g. which other tokens the teacher also considers plausible, and once the student learns these, its distribution naturally gets closer to the teacher's.

### MTP: one model guessing multiple tokens at once

Speculative decoding requires maintaining an extra draft model and keeping it aligned with the target model.

[MTP](https://arxiv.org/abs/2404.19737) (Gloeckle et al., 2024) instead has the same model act as both draft and target: $k$ output heads are attached to a shared Transformer trunk, predicting tokens $t+1, t+2, \dots, t+k$ respectively, and during training the losses of the $k$ heads are summed:

![443](assets/cme295-lecture-5-llm-systems/file-20261107121356997.png)

At inference time, a single forward pass can use the extra heads to guess the next few tokens, which are then verified speculative-decoding style with the head responsible for $t+1$. In the paper, a model trained with 4-token prediction reached up to 3x faster inference.

The cost is that the model must be trained this way, and the farther out a head is, the less accurate its predictions and the lower its acceptance probability, so $k$ can't grow without limit.

## Summary

To sum up the inference improvements proposed in this lecture, each maps to one of the two challenges from earlier: on the memory side, PagedAttention manages vectors more efficiently, and GQA and MLA make vectors fewer and smaller; on the speed side, speculative decoding and MTP let a single forward pass produce more tokens.
