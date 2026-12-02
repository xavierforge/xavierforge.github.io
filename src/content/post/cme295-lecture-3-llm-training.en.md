---
title: "Stanford CME 295 Notes (3): How LLMs Are Trained"
description: "Reading notes on Stanford CME 295 Lecture 3: the first principles of transfer learning and cross entropy, data mixture, mid-training and long-context extension, then into post-training: SFT, LoRA, RLHF's reward model and PPO, how DPO writes the optimal RLHF solution in closed form, and the GRPO behind reasoning models."
publishDate: 2026-10-30
coverImage:
  src: ./assets/cme295-lecture-3-llm-training/cover.png
  alt: "Stanford CME 295 Lecture 3: LLM training cover"
tags: [Stanford CME 295, LLM, Post-training, 讀書筆記]
draft: false
sourceHash: 2122a74ebe67f88a
---
:::caution[AI-translated]
This article was machine-translated from the original Chinese with AI assistance.

If anything reads oddly or looks wrong, please [leave a comment](#comments) and I'll fix it.
:::

> [!NOTE] Stanford CME 295 Notes Series
> 1. [Rethinking the Transformer from Attention](/en/posts/cme295-lecture-1-transformers/)
> 2. [LLM Architecture Choices, from BERT and GPT to MoE and RoPE](/en/posts/cme295-lecture-2-large-language-models/)
> 3. **How LLMs Are Trained, from Pre-training to RLHF and GRPO (this post)**
> 4. [Training LLMs with RL, from REINFORCE and PPO to GRPO](/en/posts/cme295-lecture-4-rl-with-llms/)
> 5. [LLM Systems, from FlashAttention to MTP](/en/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## Transfer Learning: From Pre-training to Fine-tuning

Because many NLP tasks share the same foundational knowledge (grammar, word meaning, common sense), rather than training each task from scratch on large amounts of labeled data, it makes more sense to learn general knowledge once and then transfer it to each specific task; this is what's called transfer learning.
In LLMs, this process is split into two stages:

- **Pre-training**: learn general language knowledge in a self-supervised way (next-token prediction) on large amounts of unlabeled text. Since no human labeling is needed, the data scale can be pushed extremely far.
  Training also uses teacher forcing: each position takes the correct tokens from the training data as its preceding context (Input), with no need to wait for the model's own predictions. Combined with the Transformer's causal mask (each position can only attend to itself and earlier tokens, never seeing the answers it has to predict later), every position of a sequence can be computed in parallel in a single forward pass, which makes large-scale training computationally feasible too.
- **Fine-tuning**: continue training on a small amount of labeled data for a specific downstream task, transferring the general knowledge to that task.

Note that from GPT-2 and GPT-3 onward, the second stage can also be replaced by prompting or in-context learning, using the pre-trained model directly without updating parameters, which can still be viewed as transfer learning in the broad sense.

## Cross Entropy and Maximum Likelihood Estimation

From first principles, Cross Entropy is just maximum likelihood estimation: find the parameters $\theta$ that maximize the probability the model assigns to the training data.

> [!NOTE] A mental model for entropy
> A more intuitive view starts from "how surprised we are."
> When an event with probability $p$ occurs, we define our surprise as $\log \frac{1}{p}$: the lower the probability, the more surprised we are. And when two independent events occur together, their probabilities multiply while the surprise should add; log turns multiplication into addition, which is why it's chosen as the basic unit of surprise.
> Entropy is how surprised we are on average when the true distribution $P$ is known, where $s$ ranges over all possible states:
> $$
> H(P) = \sum_s p_s \log \frac{1}{p_s}
> $$
> It measures the uncertainty of $P$ itself, the surprise that no prediction, however accurate, can remove.
> But in reality we can't get the true distribution $P$; we can only predict with a belief $Q$ (that is, the model). Events still occur according to $P$, but our surprise is computed according to our own belief $Q$, and this is **Cross-Entropy**:
> $$
> H(P, Q) = \sum_s p_s \log \frac{1}{q_s}
> $$
> If $P = Q$, the model is perfect, and cross-entropy equals entropy; whenever $Q \neq P$, cross-entropy is strictly greater than entropy, and the extra surprise all comes from a wrong belief.
> So surprise has two sources: one is the uncertainty of the process itself, $H(P)$; the other is the price paid for believing a wrong model, and the latter taken on its own is the KL Divergence:
> $$
> D_{KL}(P \,\|\, Q) = H(P, Q) - H(P) = \sum_s p_s \log \frac{p_s}{q_s}
> $$
> During training, $H(P)$ is determined by the data and independent of the model parameters, so minimizing cross-entropy is the same as minimizing KL divergence, i.e. making the model's belief as close to the true distribution as possible.
> Back to LLM training: the true distribution $P$ at each position is one-hot, with only the actually observed next token having probability 1. Substituting it in, cross-entropy reduces to the single term $-\log P_\theta(x_t \mid x_{<t})$, which is how surprised the model is when it sees the correct answer.
> Summed over all positions, this is exactly the negative log of the training data likelihood, so minimizing cross-entropy is the same as maximizing likelihood.

## Pre-training Data Mixture

Pre-training data comes from many sources (web pages, code, papers, math, encyclopedias, etc.), and the data mixture decides what proportion of the training data each source takes up, whether it's reused, and how to trade off by quality.

- [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) - [Chinchilla](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022) proposed the compute-optimal scaling law: under a fixed compute budget, model parameter count and training tokens should grow in equal proportion, at roughly 20 tokens per parameter. But it assumes every token is fresh data and doesn't consider running out of data.
  This paper corrects that assumption: with limited data and fixed compute, repeating the same data for up to 4 epochs gives almost no difference in loss compared with fresh data; beyond that, the value of repeated tokens decays rapidly with the number of repetitions, and the return on adding more compute eventually approaches zero. Based on this, the paper proposes a scaling law that accounts for "diminishing value of repeated tokens."
  In addition, when natural-language data runs short, filling up the token count with code data does not hurt performance on natural-language tasks, and relaxing the original filtering criteria is also a viable remedy.
  Note: LLM pre-training usually sees most of its data only once (less than 1 epoch); this paper is concerned with whether reusing old data still has value once high-quality data is exhausted in the future.
- [DataComp-LM (DCLM)](https://arxiv.org/abs/2406.11794) - Earlier open datasets (such as C4, The Pile, RefinedWeb) each used different processing pipelines, paired with different models and training setups, so even when final performance differed, it was hard to tell whether the data was responsible or the model or training method.
  DCLM provides a controlled experimental platform: a fixed 240T-token Common Crawl corpus, a fixed training pipeline, and 53 evaluations, so researchers change only the data strategy (deduplication, filtering, mixing) and fairly compare which approach is better.
  The key finding is model-based filtering: using a classifier to pick high-quality documents is more effective than hand-designed rules. The resulting DCLM-Baseline lets a 7B model reach 64% on MMLU with 2.6T tokens, close to Llama 3 8B, but using only about one-sixth of the compute.
  Note: this paper focuses more on "which data to pick" (filtering), while data mixture deals with "how much of each source," and the two together make up the data strategy.
- [RegMix](https://arxiv.org/abs/2407.01492) - Data mixture used to be decided mostly by human experience, e.g. intuitively believing Wikipedia is high quality and putting in more of it; automated methods like DoReMi need to train an additional proxy model to tune the weights, which isn't cheap.
  RegMix turns finding the best mixture into a regression problem: first train many small models on lots of different mixtures, fit a "mixture → performance" regression model, then predict the best mixture and apply it to the large model.
  In experiments, the mixture found with 512 small 1M-parameter models beat 64 other candidate mixtures on a 1B model, outperformed hand-picked ones, and used only about 10% of DoReMi's compute.
  A few counterintuitive findings: what correlates most with downstream performance is general web pages, not Wikipedia, which is usually considered high quality; interactions between domains often defy intuition, which is exactly why automated methods are needed rather than relying on human judgment alone.
- [Olmo 3](https://arxiv.org/abs/2512.13961) - The papers above each answered one sub-question of data strategy: how many times data can be repeated, which data to pick, and how much of each source to include.
  Olmo 3 integrates them into one complete training pipeline: web data extraction and filtering follow DCLM, the mixture search draws on RegMix, and the repetition cap echoes the conclusions of the data-constrained paper.
  It uses different mixtures by training stage: pre-training (about 6T tokens of Dolma 3 Mix), mid-training (100B tokens, adding math, code, QA, instruction and thinking data), and long-context extension.
    - Constrained mixing: search for the best mixture with many small 30M-parameter models, while capping each domain at roughly 4 to 7 repetitions. The result substantially increased the share of STEM and software-development web pages.
    - Conditional mixing: data sources keep being updated during development, so an already-tuned mixture is frozen into a virtual domain and only newly added data is re-searched, instead of starting over every time.
    - Quality-aware upsampling: instead of a one-size-fits-all filter like "keep only the top 25%," the number of repetitions is decided by quality score, e.g. discarding the worst 40% and repeating the best 5% up to 7 times.
    - Mid-training mixtures have a clear trade-off: weighting up math and code sacrifices QA performance, and vice versa; and adding instruction and thinking data early improves even the base model's performance.

## Mid-training and Long-context Extension

The Mid-training and Long-context Extension mentioned above are two stages after pre-training and before post-training, using [Olmo 3](https://arxiv.org/abs/2512.13961) as the example.

### Mid-training: Finishing with a Small Amount of High-quality Data

Pre-training needs trillions of tokens, so only data sources that can supply enough tokens are worth including.
Data that is small in quantity but high in quality (e.g. curated math and code), or structured task data (QA, instructions, dialogue), gets diluted by the sea of web pages if placed in pre-training, so its effect is small; and task data has a large effect on evaluation scores, which interferes with comparison experiments on other data sources, so Olmo 3 reserves this kind of data for a separate stage after pre-training.
Mid-training continues training on about 100B tokens of high-quality data while gradually lowering the learning rate to near zero (annealing), with the goal of specifically strengthening certain capabilities (math, code, QA) and laying the groundwork for the subsequent post-training.
Also, to keep the data distribution from drifting too far from pre-training, the mixture still retains the top 10% highest-quality web pages and academic PDFs.
Data selection works in two layers: first use microanneals to quickly screen individual data sources (5B target data + 5B web, compared against a 10B pure-web baseline); those that work are then put into the full 100B mixture for an integration test, plus an extra quick SFT run to confirm the gains carry over to post-training.
A few key findings:

- The mixture has a clear trade-off: weighting up math and code sacrifices QA performance, and vice versa.
- Adding instruction and thinking data early improves even the base model's performance, not just post-training.
- Instruction data must not carry chat template special tokens (such as `<|im_start|>`): the model never saw these tokens in pre-training, and after learning them in mid-training it emits them haphazardly at inference, with GSM8K even dropping from 49.43 to 0; plain newline separators work fine instead.
- Decontamination (removing leaked evaluation data) is concentrated in this stage, because research shows models memorize data seen late in training most deeply.

### Long-context Extension: Extending the Model's Context

Attention compute grows rapidly with sequence length, and long documents are scarce in the training data to begin with, so pre-training and mid-training usually use only a shorter context window (8192 tokens for Olmo 3).
But long reasoning and tool use both need long context, so a stage dedicated to extending context is added at the end. Olmo 3 uses 50B (7B model) or 100B (32B model) tokens to extend context to about 65K.
Long documents come mainly from academic PDFs: 22.3 million documents over 8K tokens and 4.5 million over 32K, currently the largest public long-text dataset.
This stage has two main difficulties:

- "Good" long text is hard to come by: naturally long documents are scarce to begin with and concentrated in a few types such as books, papers and code. Worse, many long documents don't actually require long-range dependencies; the next token can be predicted from local content alone, so the model doesn't learn how to really use distant information. That's why task data requiring information to be integrated across long distances often has to be synthesized.
- Constrained by training and serving systems: vanilla self-attention costs $O(n^2)$ compute, and KV cache memory also grows linearly with length. Lengthening context is not just a model problem: the training side needs techniques like FlashAttention and context parallelism, and the inference side has to fit a huge KV cache; the SWA and GQA from Lecture 2 are, to some extent, both ways of easing this cost.

A few key points on training:

- [YaRN](https://arxiv.org/abs/2309.00071) (RoPE extension): the model's positional encoding has only been trained on positions within 8K; applying it directly to longer positions goes beyond the range of angles it has seen, so RoPE needs adjusting to let the model handle more distant positions.
  From a frequency perspective, high-frequency dimensions have already rotated many full turns within the training range and seen every angle, so they need no adjustment; low-frequency dimensions haven't even completed one turn, so once a position exceeds the training length they rotate into angles never seen before.
  YaRN shrinks only the frequency of the low-frequency dimensions so that long-context angles fall back into the training range, with a linear transition across the middle band; it also applies temperature scaling to the attention logits to compensate for the softmax distribution flattening as context grows.
  By comparison, the earlier Position Interpolation compresses all dimensions uniformly, sacrificing even the high-frequency dimensions responsible for distinguishing adjacent tokens.
- Curriculum learning: instead of jumping straight to the target length, sequence length is increased gradually from short to long so the model adapts step by step.
  At a larger scale, pre-training → mid-training → long-context extension is itself a curriculum: learn general knowledge first, then strengthen specific capabilities, and only extend context at the end.
- Mixing long and short data: the mixture includes both long documents and mid-training data, to keep the model from losing its short-text abilities while learning long text.
- Longer training helps: doing extension with more tokens works better.
- RoPE extension: the model's positional encoding has only been trained on positions within 8K; applying it directly to longer positions goes beyond the range of angles it has seen, so RoPE needs adjusting to let the model handle more distant positions.
- Document packing and intra-document masking: pack multiple documents into the same long sequence to improve training efficiency, while using a mask so tokens can only attend to content within the same document, preventing the model from forming spurious associations across unrelated documents.

## Supervised Fine-tuning (SFT) and LoRA

### SFT: Turning a Base Model into an Assistant

After pre-training, the base model can only continue text; when it sees an instruction it just continues it as ordinary text rather than carrying it out. The goal of SFT is to change the model's behavior by fine-tuning its weights, making it a useful assistant (one that understands the user's instructions or questions and gives direct, helpful responses instead of continuing the text).
In practice, a large number of (prompt, response) pairs demonstrating the desired behavior are collected as training data. The desired behavior here means "what the ideal response to a given input should look like," e.g. following instructions, answering in a specified format, carrying context across multi-turn dialogue, refusing inappropriate requests, and so on.
Training works the same way as pre-training, still next-token prediction (with teacher forcing), just on these demonstration data.
The loss function at this stage is:

![524](assets/cme295-lecture-3-llm-training/file-20261026103437177.png)

Here $x$ is the input prompt, $y_t$ is the $t$-th target token in the response, $y_{<t}$ are the past tokens already in the response, and $T$ is the number of tokens in the response.
This is the same thing as pre-training's cross-entropy; the key difference is that the loss is computed only on the response, with prompt $x$ serving only as a condition and not as a prediction target (in implementation, the loss on prompt tokens is masked out), because what we want to teach is "how to answer," not "how to write the user's question."
The SFT data mixture can come from human-written or model-synthesized data, covering dialogue logs, synthetic instructions, math, reasoning, code, and so on. When the data used is instruction-following data (instructions with corresponding ideal responses), this kind of SFT is also called instruction tuning, an approach introduced by [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652) (Wei et al., 2022, also known as FLAN): after rewriting 60-plus NLP datasets into natural-language instructions and fine-tuning the model on them, the model's zero-shot performance on task types never seen in training improved dramatically, surpassing zero-shot GPT-3 175B on 20 of 25 tasks. This shows the model learned a general ability to "understand and follow instructions," not just specific tasks.
Also, the data scale at this stage is far smaller than pre-training: pre-training routinely uses trillions of tokens, while SFT is roughly thousands to millions of examples.
This scale is enough because most capabilities are already in place after pre-training; SFT mainly adjusts "how to express these capabilities," so data quality often matters more than quantity.
Still, SFT has several practical challenges:

- It needs extremely high-quality data: the model faithfully imitates everything in the training data, including errors, verbose writing or inconsistent formatting, so low-quality examples directly teach the model bad habits. And high-quality demonstration data usually needs to be written or carefully reviewed by experts, which is costly.
- It's sensitive to the prompt distribution: the model does well on prompts similar to the training data, but if users' actual phrasing, domain or language differs too much from the training data, performance drops noticeably. So the data needs not only to be high quality but also to cover a diverse enough range of prompt types.
- Limited generalization: SFT is essentially imitating demonstrations, so the model may learn only the surface form of responses rather than the reasoning behind them; also, fine-tuning too much on specific data can make the model forget general capabilities learned in pre-training (catastrophic forgetting).
- Hard to evaluate: open-ended responses usually have no single correct answer, and low training loss doesn't mean the answers are helpful. In practice this relies on human evaluation or LLM-as-a-judge; the former is expensive, and the latter has its own biases.
- High compute cost: full fine-tuning updates all of the model's parameters, and besides the weights themselves it must store each parameter's gradient and optimizer state (e.g. Adam keeps two extra statistics per parameter). Under a common mixed precision setup, each parameter needs about 16 bytes, so for a 7B model this part alone exceeds 100 GB of memory; and every task fine-tuned requires storing another full-size copy of the model.

The last item drove the development of parameter-efficient fine-tuning (PEFT), and the most widely used of these is LoRA: freeze the pre-trained weights and train only a small extra set of parameters representing the change in weights, greatly reducing the memory and storage cost of fine-tuning.

### LoRA: Approximating Weight Changes with Low-rank Matrices

[LoRA](https://arxiv.org/abs/2106.09685) (Low-Rank Adaption): full fine-tuning updates all parameters, with high memory and storage costs.
LoRA's starting point is that post-training data is far smaller than pre-training data, so using billions of parameters to carry so little information seems wasteful. More concretely, it assumes the weight change $\Delta W$ from fine-tuning is low-rank and can be approximated by the product of two small matrices.

![537](assets/cme295-lecture-3-llm-training/file-20261027131447730.png)

Here $W_0 \in \mathbb{R}^{d \times k}$ is the pre-trained model's original weight, completely frozen during training; $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ are the newly added trainable matrices, with rank $r$ much smaller than $d$ and $k$, so the number of trainable parameters drops from $dk$ to $r(d + k)$.
At initialization $B$ is set to zero, so at the start of training $\Delta W = 0$ and the model behaves exactly as before, only gradually learning the change afterward. In implementation it's also multiplied by a scaling factor $\frac{\alpha}{r}$, i.e. $W = W_0 + \frac{\alpha}{r}BA$, so that the optimal learning rate stays roughly unchanged with rank.
Besides saving gradient and optimizer state memory during training, LoRA also has clear advantages in storage and deployment: different tasks share the same $W_0$, and each task only needs to store its own $B$ and $A$ (called an adapter), usually a tiny fraction of the original model. At inference $BA$ can be merged directly back into $W_0$, adding no latency; alternatively, the same inference server can load multiple adapters at once and serve different tasks in batches.
Also, the original paper recommended applying LoRA only to the attention weight matrices, but later research found that applying it to all layers, especially the FFN (including MoE) layers with the most parameters, works noticeably better.
Note: for model vendors, SFT is a necessary step of post-training; but for application developers, fine-tuning yourself is no longer the default. As general-purpose models get stronger, the mainstream approach in most situations is to use a large general model directly and put the necessary information into context at inference via prompts, RAG or in-context learning. Fine-tuning is only worth it when the task is very specific, e.g. you need consistent output in a special format or style, the domain knowledge is hard to supply through context alone, or you want to transfer capabilities to a smaller model to reduce latency and cost.

> [!NOTE] Further reading: [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)
> This post systematically compares LoRA and full fine-tuning, concluding that in most post-training scenarios, as long as the conditions are right, LoRA's learning efficiency and final performance can match full fine-tuning:
> - Where to apply: it should be applied to all layers, especially MLP/MoE layers; applying it only to attention is clearly worse even at the same parameter count, and adding attention on top of MLP brings no extra benefit.
> - Capacity limits: on small-to-medium instruction tuning and reasoning datasets, LoRA performs the same as full fine-tuning; but when the data exceeds what the adapter can hold, LoRA's learning efficiency drops. This is also why LoRA isn't suited to very-large-data scenarios like pre-training.
> - Learning rate: LoRA's optimal learning rate is consistently about 10 times that of full fine-tuning, making it easy to convert from existing settings.
> - Batch size: LoRA is more sensitive to large batch sizes; as the batch grows, the gap with full fine-tuning widens, and raising the rank doesn't help, which is a property of the two-matrix-product parameterization itself.
> - RL needs very little capacity: in RL, LoRA can match full fine-tuning even at rank 1. The reason is that policy gradient learns from only one final reward per episode, providing roughly 1 bit of information, far less than SFT, where every token provides a supervision signal.
> - Compute: per forward-backward pass, LoRA needs only about two-thirds of the FLOPs of full fine-tuning.

## Preference Tuning: Learning from Pairwise Comparisons

Because SFT provides only positive demonstrations, the model learns "what an ideal answer looks like" but never receives the signal "this answer is bad," so it can't distinguish an acceptable answer from a better one, nor does it know which behaviors to avoid. Preference tuning is meant to supply this negative signal and align the model's behavior with human preferences.
The data most commonly collected at this stage is pairwise comparisons: for the same prompt, have the model generate two responses, then have a human label which is better (chosen) and which is worse (rejected).
The reasons for using comparisons rather than collecting more demonstrations are as follows:

- Comparing is easier than generating: judging "A is better than B" is far easier than writing a perfect A from scratch. Even when annotators can't write the ideal answer themselves, they can usually tell which answer is better, so labeling is cheaper and more consistent, and the model has a chance to exceed the level of human demonstrations instead of being capped by the demonstrators' ability.
- SFT is very sensitive to the data distribution and easy to "mess up": SFT forces the model to imitate demonstrations token by token, so if a demonstration contains knowledge the model doesn't have, what the model may learn is "confidently making things up"; biases in demonstration length, tone and so on are also learned wholesale. The responses in preference data, by contrast, are generated by the model itself and close to its original distribution, so they're less likely to introduce such problems.
- Hard to scale: SFT depends heavily on data quality, and high-quality demonstrations need experts to write them, which is costly and hard to obtain in bulk; pairwise comparisons are much cheaper and easier to scale up.

That said, if the model shows clearly bad behavior after SFT, you don't necessarily need to fix it with preference tuning right away; it's often a warning sign worth going back to check the SFT data quality.

### RLHF: Reward Model and Reinforcement Learning

The most classic Preference Tuning method is RLHF (Reinforcement Learning from Human Feedback), represented by [InstructGPT](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022), which follows SFT in two stages:

- Reward Modeling (learning to tell good from bad): train a reward model on the pairwise comparison data that takes a prompt and a response as input and outputs a scalar score representing quality.
  The training objective is to make chosen score higher than rejected, most commonly using the [Bradley-Terry](https://www.jstor.org/stable/2334029) model: assume the preference probability is $P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$, and doing MLE on it gives the loss $\mathcal{L}_{\text{RM}} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$, where $y_w$ is chosen, $y_l$ is rejected, and $\sigma$ is the sigmoid. Note that this loss only cares about the gap between the two scores, which corresponds exactly to a relative judgment like "A is better than B," and so the absolute value of the reward is meaningless; only relative magnitude matters.
  The model architecture here is usually one of the following two:
    - A pre-trained LLM plus a classification head: replace the decoder-only LLM's original LM head (which projects the hidden state onto the whole vocabulary to predict the next token) with a linear head that outputs a single number, with the score taken from the hidden state of the sequence's last token.
      The last token is chosen because under causal attention only the last token sees the whole prompt and response. In practice it's often initialized directly from the post-SFT model, so the reward model inherits its understanding of language and tasks.
    - An encoder-only model (such as BERT): prepend a special `[CLS]` token to the sequence; since the encoder uses bidirectional attention, the hidden state of `[CLS]` can aggregate information from the whole sequence, followed by a linear projection that outputs the score.
      These models are small, cheap and fast at inference, but limited in context length and comprehension.
- Reinforcement Learning (aligning the model with preferences): use the Reward model as a grader, let the model generate its own responses and get scores, then update the model with an RL algorithm (usually PPO) so it tends to produce high-scoring responses, while keeping the model from drifting too far from the SFT model.
  To that end, the objective at this stage adds a KL penalty term: $\max_\theta \; \mathbb{E}\big[r(x, y)\big] - \beta \, D_{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)$, where $\pi_{\text{ref}}$ is the post-SFT model. This constraint prevents the model being trained, $\pi_\theta$, from exploiting loopholes in the reward model to inflate its score (reward hacking), or from discarding the capabilities learned in SFT.
  This stage needs an RL algorithm because the response $y$ is sampled by the model itself, and the act of sampling isn't differentiable, so gradients can't flow back into the model and we can't minimize a loss directly as in SFT. RL, through policy gradient, turns differentiating through "sampling" into differentiating "the probability of producing this response": if a response scores high, raise its probability; if it scores low, lower its probability.

> [!NOTE] The Bradley-Terry model and MLE
> Bradley-Terry assumes each response has a latent score $r(x, y)$, and the probability that "$y_w$ beats $y_l$" is determined by the two scores. Dividing numerator and denominator by $e^{r(x, y_w)}$ simplifies it to sigmoid form:
> $$
> P(y_w \succ y_l \mid x) = \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} \Rightarrow \frac{1}{1 + e^{-(r(x, y_w) - r(x, y_l))}} = \sigma\big(r(x, y_w) - r(x, y_l)\big)
> $$
> The first expression here is really just a softmax over only two options (treating the reward as a logit and doing binary classification between chosen and rejected).
> When we want to train via MLE, the data we have is $N$ human-labeled comparisons $\mathcal{D} = \{(x^{(i)}, y_w^{(i)}, y_l^{(i)})\}_{i=1}^{N}$, each meaning "for prompt $x^{(i)}$, $y_w^{(i)}$ is better than $y_l^{(i)}$," and what MLE seeks is the reward model parameters $\theta$ that maximize the probability the model assigns to these observations.
> Assuming each comparison is independent, the likelihood of the whole dataset is the product of the individual probabilities:
> $$
> \prod_{i=1}^{N} P_\theta\big(y_w^{(i)} \succ y_l^{(i)} \mid x^{(i)}\big) = \prod_{i=1}^{N} \sigma\big(r_\theta(x^{(i)}, y_w^{(i)}) - r_\theta(x^{(i)}, y_l^{(i)})\big)
> $$
> As with language-model MLE, take the log to turn the product into a sum and avoid numerical underflow, add a minus sign to turn "maximize" into "minimize," and average over the number of data points, which gives the reward model's loss:
> $$
> \mathcal{L}_{\text{RM}}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \log \sigma\big(r_\theta(x^{(i)}, y_w^{(i)}) - r_\theta(x^{(i)}, y_l^{(i)})\big)
> $$
> This is really just a binary-classification cross-entropy: the correct answer for every data point is always "$y_w$ wins," and the model's predicted probability is $\sigma(\Delta)$, where $\Delta = r_w - r_l$.
> Differentiating this loss with respect to $\Delta$ gives $\frac{\partial \mathcal{L}}{\partial \Delta} = -\big(1 - \sigma(\Delta)\big)$. When the model already gives chosen a clearly higher score ($\Delta$ large, $\sigma(\Delta) \to 1$), the gradient approaches zero and there's almost no update; when the model gets it wrong ($\Delta < 0$), the gradient is largest and pushes the two scores apart hard. In other words, training automatically spends its effort on the comparisons the model still can't tell apart.
> Also, the reason the absolute value of the reward is meaningless, as mentioned earlier, is that adding the same constant to every reward leaves $\Delta$ unchanged and the loss unchanged, so the scores a reward model outputs only mean something relative to each other; in practice rewards are often normalized.

### PPO: RLHF's Online Training Loop

The most commonly used algorithm in RLHF is PPO (Proximal Policy Optimization), which views generation as a sequence of decisions: the state is the prompt plus the tokens generated so far, and the action is the next token.
Training is an online loop that repeats over and over:

1. Generate (rollout): use the current model to generate responses for a batch of prompts.
2. Score: the reward model scores the complete response; the KL penalty is computed per token and folded into the reward.
3. Estimate advantage: use an additionally trained value model (critic) to estimate at each position "how much reward to expect," then compute the advantage $A_t$, i.e. how much better the actual outcome was than expected.
   This is to judge the credit or blame of each token (the whole response has only one score, which has to be distributed back to the decision at each step).
4. Update the model: raise the probability of tokens with positive advantage and lower those with negative.
   Also, to avoid a single update being so large that training collapses, PPO limits the probability ratio between the new and old models: $\mathcal{L}^{\text{CLIP}} = \mathbb{E}_t\Big[\min\big(\rho_t A_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A_t\big)\Big], \quad \rho_t = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$, where $\pi_{\text{old}}$ is the model used to generate responses in this round.
   Once the ratio $\rho_t$ goes outside the range $[1-\epsilon, 1+\epsilon]$, it's clipped and no longer provides any push to update, which amounts to limiting each step to a small step; this is where the Proximal in the name comes from.

After the update, go back to step 1 and generate again with the updated model.
So PPO training has to maintain four models at once: the $\pi_\theta$ being trained, the $\pi_{\text{ref}}$ that provides the KL baseline, the reward model, and the value model. Compute and memory costs are both high, there are many hyperparameters, and training is hard to stabilize.
Note that there are two different levels here: the KL penalty belongs to the objective function and defines "what counts as a good model"; PPO is the optimization method and decides "how to find such a model."
Also be careful to distinguish two different reference models: $\pi_{\text{ref}}$ is the post-SFT model, fixed throughout training, which the KL penalty uses to limit how far the model can drift "in total"; $\pi_{\text{old}}$ is the previous round's model, updated every round, which PPO's clipping uses to limit the model "at each step"

### DPO: Preference Optimization Without RL

[DPO](https://arxiv.org/abs/2305.18290) (Direct Preference Optimization): RLHF needs to first train a reward model and then optimize with PPO, a complicated pipeline: during training the model has to keep generating responses for the reward model to score, while maintaining four models, $\pi_\theta$, $\pi_{\text{ref}}$, the reward model and the value model, and PPO has many hyperparameters and unstable training. DPO instead uses a mathematical derivation to merge the two stages "train a reward model + PPO optimization" into a single Supervised loss trained directly on pairwise preference data (DPO and RLHF have exactly the same objective function; only the optimization method is different).
Therefore DPO strictly speaking doesn't belong to RLHF, because there's no RL in its training process; it replaces both the reward model and PPO stages at once, and stands alongside RLHF as one of the two approaches to Preference tuning.
Deriving the DPO loss from the RLHF objective takes three steps:

1. **The objective has an analytical solution**:
   Although the RLHF objective is optimized iteratively with PPO, its optimal solution can actually be written down directly as a formula (an analytical solution). For a fixed prompt $x$, expanding the KL term and merging it with the reward term, the objective can be rewritten as:

   $$
   \pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_{\text{ref}}(y \mid x) \, \exp\!\Big(\frac{1}{\beta} r(x, y)\Big)
   $$
   Here $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}$ is the normalizing constant that makes $\pi^*$ sum to 1. Since $\beta \log Z(x)$ is independent of $\pi$, and KL divergence has a minimum of 0 attained only when the two distributions are identical, the maximum of the objective occurs at $\pi = \pi^*$.
   Intuitively, $\pi^*$ takes the SFT model as its base and amplifies the probability of higher-reward responses more, with larger $\beta$ amplifying more conservatively. But $Z(x)$ has to be summed over all possible responses, which can't actually be computed, so RLHF can't use this solution directly and can only approximate it with PPO; DPO's next move is to get around $Z(x)$.
2. **Express the reward in terms of the model instead**:
   Take the log of the above and rearrange:
   $$
   r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
   $$
3.  **Substitute into Bradley-Terry, and $Z(x)$ cancels out automatically**:
   chosen and rejected correspond to the same prompt $x$, and Bradley-Terry only looks at the score difference, so $\beta \log Z(x)$ cancels in the subtraction. Then replacing $\pi^*$ with the $\pi_\theta$ to be trained gives the DPO loss:

   $$
   \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
   $$

This loss has exactly the same form as the reward model's Bradley-Terry loss, except the reward is replaced by the implicit reward $r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$: if the model is more inclined than the SFT model to produce a given response, that means it assigns the response a higher reward, so a separate reward model is no longer needed.
A few key points in contrast with PPO:

- **The KL constraint still exists**: DPO's $\beta$ is the $\beta$ of the KL penalty; the constraint is just hidden in the $\pi_{\text{ref}}$ denominator.
- **The ratio means something different**: in PPO's $\pi_\theta / \pi_{\text{old}}$, $\pi_{\text{old}}$ is updated every round and the ratio limits the size of each update step; DPO's $\pi_\theta / \pi_{\text{ref}}$ is relative to the fixed SFT model, and it is itself the implicit reward.
- **Offline rather than online**: DPO needs only two models, $\pi_\theta$ and $\pi_{\text{ref}}$, and doesn't need to generate responses during training, making it as simple and stable as SFT; the cost is that it can only learn from pre-collected pairwise data, unlike PPO, which can explore responses outside the dataset.

## Reasoning and GRPO

Reasoning refers to the model's ability to solve problems, and good reasoning traces (chain-of-thought) have a big impact on model capability. That's why major model providers now hide or encrypt their models' reasoning traces, mainly to protect intellectual property, prevent distillation by competitors, and avoid leaking sensitive information from the reasoning process. Once the protection has a hole, the consequences are as shown in [Stealing Reasoning Traces from Proprietary LLM APIs](https://arxiv.org/abs/2608.09867) (Panfilov et al., 2026): the researchers found that encrypted reasoning blocks can be swapped between different models from the same provider, so they fed a strong model's encrypted traces to a more weakly protected model and induced it to decrypt and output them, not only bypassing the anti-distillation mechanism but also recovering personal data and credentials from public session logs.

GRPO (Group Relative Policy Optimization): introduced by [DeepSeekMath](https://arxiv.org/abs/2402.03300) (Shao et al., 2024) and later used by DeepSeek-R1 to train reasoning ability, it can be seen as a simplified PPO, the main change being the removal of the value model.
Recall PPO: a response has only one final score, so to judge how well each step did, an additional value model has to be trained to estimate "how many points to expect," and the actual score minus the expectation gives the advantage.
But the value model is usually as large as the policy model, so training and memory costs are high, and on reasoning tasks where only the final answer gets a score, it's hard for it to estimate accurately anyway.
GRPO's idea is straightforward: rather than training a model to guess the "expected score," answer the same question several times and use the average of that group of answers directly as the baseline. The process is shown in the figure:

![592](assets/cme295-lecture-3-llm-training/file-20261028125901430.png)

1. For each question $q$, have the policy model generate a group of $G$ answers $o_1, \dots, o_G$.
2. Score each answer to get $r_1, \dots, r_G$. In reasoning tasks like math and code, answers have a ground truth to check against, so no separate reward model needs to be trained; rules can directly judge whether the answer is correct and whether the format meets the requirements (this kind of approach is called RLVR, Reinforcement Learning with Verifiable Rewards).
3. Group computation: standardize within the group to compute each answer's advantage, $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$. Answers better than the group average get positive advantage and those worse get negative, which is where the *Group Relative* in the name comes from.
4. Update the policy model with these advantages: raise the probability of answers better than average and lower the probability of those worse than average.

The objective consists of two parts: 

- Maximize advantages: following PPO, weight the advantage by the ratio $\pi_\theta / \pi_{\text{old}}$, and use clipping to limit the size of each update step.
- Don't deviate too much: use a KL penalty to keep the model from drifting too far from the reference model (usually the post-SFT model). Note that unlike PPO, which folds KL into the reward, GRPO adds the KL term directly to the loss.

These two parts correspond to the two reference models mentioned earlier: $\pi_{\text{old}}$ limits how far each step goes, and $\pi_{\text{ref}}$ limits how far the model can drift in total.
So in reasoning training, GRPO drops both the value model and the reward model, needing only the policy model and the reference model, much lighter than PPO's four models.
And "answer the same question many times and compare who answered well" also matches the natural way reasoning problems are evaluated: correct reasoning paths are reinforced, and incorrect ones are suppressed.

## On-policy Learning and Distillation

### Online / Offline and On-policy / Off-policy

These two pairs of terms often appear together, but they describe different questions.

- Online / Offline is about whether new data is collected during training: online means generating new responses with the model while training and learning from them; offline means the data is collected in advance and fixed.
- On-policy / Off-policy is about who generated the data being learned from: on-policy means data generated by the very model currently being trained; off-policy means the data comes from another model, such as an older version of itself, the SFT model, or an entirely different model.

The relationship between them: offline is always off-policy, because the data is fixed before training starts and can't come from a model that keeps changing during training; but online isn't necessarily on-policy.
For example, PPO and GRPO are online and approximately on-policy: after each round generates data with $\pi_{\text{old}}$, multiple consecutive updates are made on the same batch, so the data gradually becomes slightly off-policy. The ratio $\pi_\theta / \pi_{\text{old}}$ is exactly what corrects this gap (importance sampling), and clipping ensures the gap never grows so large that the correction breaks down. DPO, on the other hand, is offline, and also off-policy.

### On-policy Distillation

The methods above can be viewed along two dimensions: whether the data is on-policy, and whether the learning signal is dense.

- SFT (off-policy distillation) : directly imitate answers written by a teacher model or a human. Every token has a correct answer to learn from, so the signal is dense; but the data is off-policy, and the student has only seen the paths the teacher took, never the paths it would take itself. Once it makes a mistake at inference and wanders into a state the teacher never visited, it doesn't know how to recover, and errors keep accumulating; this is exactly the exposure bias of teacher forcing mentioned earlier.
- **RL**: learn from answers the student generates itself, which is on-policy and lets it learn from its own mistakes; but the whole answer gets only one final score, so the signal is sparse, with each episode providing roughly 1 bit of information, and learning efficiency is very low.

[On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) (Lu & Thinking Machines Lab, 2025) combines the strengths of both: have the student generate its own answers (on-policy), then have a stronger teacher model score every token (dense). Concretely, it computes the per-token reverse KL between student and teacher at each position as that token's penalty. It's like learning chess: not watching the teacher play a game and copying it, nor only finding out who won after a whole game, but playing yourself while the teacher sits beside you commenting on each move.
In terms of results, it can reach similar or even better performance than RL at far lower compute cost, so it's gradually becoming a common final stage in post-training pipelines.
A further step is [Multi-teacher on-policy distillation](https://icml.cc/virtual/2026/78170) (MOPD) : first do RL separately for different domains such as math, code and agents, training a set of domain experts as teachers, then use on-policy distillation to merge their capabilities into a single student model, with each prompt handed to the corresponding domain's teacher for scoring. This avoids the tug-of-war of "gaining one thing while losing another" when doing RL across multiple domains at once, and each domain's teacher can also be developed in parallel and independently.
