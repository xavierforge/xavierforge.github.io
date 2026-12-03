---
title: "Stanford CME 295 Notes (7): LLM Evaluation and Benchmarks"
description: "Study notes on Stanford CME 295 Lecture 7: why evaluating LLMs is hard; human ratings and Cohen's kappa, rule-based metrics, the derivation of pass@k, and NLP metrics; prompt design for LLM-as-a-Judge, prompt hillclimbing, common biases and best practices, plus decision models like Jev; a taxonomy of tool-use failure modes and the X%-time horizon for evaluating agents; the intelligence index of benchmarks, benchmaxxing, the cost Pareto frontier, and Elo rankings in arenas; and finally, best practices for evaluating agents."
publishDate: 2026-12-03
coverImage:
  src: ./assets/cme295-lecture-7-llm-evaluation/cover.png
  alt: "Stanford CME 295 Lecture 7: LLM Evaluation cover"
tags: [Stanford CME 295, LLM, Evaluation, LLM-as-a-Judge, Benchmark, 讀書筆記]
draft: false
sourceHash: f8a2e5ced24a4e74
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
> 5. [LLM Systems, from FlashAttention to MTP](/en/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
> 7. **LLM Evaluation, from LaaJ to Benchmarks (this post)**
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## The challenges of evaluating LLMs

LLMs frame every task as a text-to-text problem, but how to measure their performance is a very fuzzy question.

"Performing well" can be defined from at least three angles: quality (whether the output is correct, relevant and safe), reliability (whether responses are consistent, whether it can recover after a failure, whether latency is reasonable), and product (whether users actually benefit, whether adoption and engagement go up).

This lecture focuses on quality alone, but even this one angle comes with four challenges.

First, LLMs can do a very diverse range of tasks, from writing code, summarization and mathematical reasoning to creative writing, so "performing well" depends on the task. Second, even once the task is fixed, "performance" has many dimensions: correctness, relevance, style, tone and safety all need to be considered (asked to "name a Persian poet", the answer "Hafez, everyone knows that" is fine on correctness, but its tone is a bit condescending). Third, LLM outputs are open-ended: something like "write a one-sentence bedtime story about a teddy bear" has no single correct answer to compare against. Finally, LLM systems as a whole are becoming more and more complex; an AI agent, for example, repeatedly observes, plans and acts, and just diagnosing which step a problem came from is no simple matter.

![457](assets/cme295-lecture-7-llm-evaluation/file-20261127154112001.png)

## Metrics for evaluating models

### Human ratings

Faced with these challenges, the first instinct is to have humans rate every LLM output, because humans can handle open-ended answers and the subtle differences across multiple dimensions.

But human ratings have a problem: humans are subjective, and different raters may disagree about the same output. For an objective criterion like correctness that is manageable, but for a subjective criterion like helpfulness, you have to give raters clear guidelines and quantify how much the raters agree with each other.

The most intuitive way to quantify this is to compute the agreement rate between two raters directly, but that number has no baseline. Suppose Alice and Bob each label pass or fail completely at random, with probabilities $p_A$ and $p_B$ of labeling pass; the probability that they agree is $p_A p_B + (1 - p_A)(1 - p_B)$, which equals 0.5 when $p_A = p_B = 0.5$. In other words, pure luck already gives a 50% agreement rate, so the observed agreement rate is only meaningful when compared against "the agreement rate random answering would produce".

[Cohen's kappa](https://doi.org/10.1177/001316446002000104) (Cohen, 1960) does exactly this: it measures how much two raters agree after subtracting the part they would agree on by pure luck:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed agreement rate and $p_e$ is the expected agreement rate if the two answered independently at random. The numerator $p_o - p_e$ is how much the actual agreement exceeds chance, and the denominator $1 - p_e$ is the maximum it could exceed chance by under perfect agreement ($p_o = 1$), that is, "how much room there is left to beat luck".

So $\kappa$ is a ratio: of all the room available to beat chance, what fraction was actually achieved, ranging from $-1$ to $1$. $\kappa = 1$ means perfect agreement, $\kappa = 0$ means no better than both guessing randomly, and $\kappa < 0$ means less agreement than random guessing. In practice, a $\kappa$ of around 0.8 on a subjective criterion counts as quite consistent; being far from 0.8 means the guidelines need more work.

$p_e$ is computed by assuming the two raters are independent and keeping only each one's marginals, i.e. the proportion of each label each person assigns ($p_e$ is computed from the same batch of data being evaluated this time, not from past records); for each category, multiply the two raters' proportions, then sum over all categories. For example, two raters each label 100 items as pass/fail and agree 90% of the time, which looks high, but if both label pass 90% of the time, then $p_e = 0.9 \times 0.9 + 0.1 \times 0.1 = 0.82$ and $\kappa = (0.90 - 0.82) / 0.18 \approx 0.44$, which is actually only moderate.

This example also points to a common pitfall called the kappa paradox: the more imbalanced the categories, the higher $p_e$, so $\kappa$ can still be low even when raw agreement is high. When comparing two sets of ratings where the data is almost all pass, it's best to look at $p_o$, $\kappa$ and the per-category confusion matrix together, rather than reporting just one of these numbers.

> Further reading: [High agreement but low kappa](https://doi.org/10.1016/0895-4356(90)90158-L) (Feinstein & Cicchetti, 1990), the original analysis of the kappa paradox; for more than two raters, use [Fleiss' kappa](https://doi.org/10.1037/h0031619) (Fleiss, 1971).

Still, even with the subjectivity problem handled, human rating is slow and expensive and can't keep up once the volume of LLM outputs grows, so we need an approach that scales.

### Rule-based metrics

The second idea is to have humans do the work only once: humans first write reference answers for a batch of prompts, and then each time an LLM output is produced, rules compare the output against the reference and compute a score.

This approach fits best with verifiable tasks such as code and math: for a coding problem, as long as a human prepares test cases, running the LLM's solution through them decides deterministically whether it's right or wrong; for a math problem, the LLM outputs its reasoning and a final answer, and only the final answer is compared against the human-provided ground truth.

### pass@k

With verifiable tasks in hand, we can talk about the metric most commonly seen in reasoning papers, [pass@k](https://arxiv.org/abs/2107.03374) (Chen et al., 2021), defined as the probability of at least one success in k attempts.

We care about this metric because sometimes there is enough time and compute to generate multiple solutions, and a way to check whether each one is right; what matters then is not the probability that a single attempt succeeds, but the probability that one of k attempts succeeds.

It is estimated as follows:

  1. Sample the same problem $n$ ($n \ge k$) times, with $c$ successes, i.e. $n-c$ failures.
  2. Shifting perspective, $\text{pass@k}$ equals $1 - P(\text{all k attempts fail})$. Drawing $k$ times without replacement from these $n$ and getting a failure every time: the first draw has probability $\frac{n-c}{n}$; after removing one failure, $n-c-1$ failures remain among $n-1$, so the second draw is $\frac{n-c-1}{n-1}$, and so on for $k$ draws:

     $$
     \begin{align*} \text{pass@k} &= 1-\frac{n-c}{n}\times\frac{n-c-1}{n-1}\times \cdots \times\frac{n-c-k+1}{n-k+1} \\ &= 1-\frac{(n-c)!}{(n-c-k)!}\times \frac{(n-k)!}{n!} \times \frac{k!}{k!}\\ &= 1-\frac{(n-c)!}{(n-c-k)!\,k!}\times \frac{(n-k)!\,k!}{n!}\\ &= 1-\frac{\binom{n-c}{k}}{\binom{n}{k}} \end{align*}
     $$

     The second step rewrites the product as factorials, and the third step additionally multiplies by $\frac{k!}{k!} = 1$ in order to form the two binomial coefficients in the fourth step ($\binom{n}{k} = \frac{n!}{k!\,(n-k)!}$).

Note that the draws here are without replacement, so it can't be written as $(\frac{n-c}{n})^k$: the $n$ attempts have already been generated, and after one failed attempt is drawn, only $n-c-1$ failed attempts remain.

This is also why this formula is an unbiased estimator of pass@k (plugging $\hat{p} = c/n$ directly into $1 - (1-p)^k$ systematically underestimates it, which can be proven with Jensen's inequality).

And when $k=1$ we get $\text{pass@1}=\frac{c}{n}$, which is simply the success rate over the $n$ attempts.

Temperature also affects $\text{pass@k}$. At $T = 0$ the same input always yields the same output, so pass@k is the same number no matter how large $k$ is; raising $T$ explores other solutions, so pass@k grows more as $k$ increases. But a larger $T$ isn't always better; there is a sweet spot, and if it's too large the LLM's responses get too creative and stray too far from a reasonable answer, which actually hurts performance. The curves in the paper improve gradually as $T$ rises from 0 to 0.8, and get worse again above 1:

![416](assets/cme295-lecture-7-llm-evaluation/file-20261127153248858.png)

The last thing to clarify is the premise of pass@k. pass@k measures "at least one of k answers is correct", and for this number to be meaningful there is an implicit assumption: after the model is deployed, there is a verifier that can automatically judge whether each candidate answer is correct, so the correct one can be picked out of the k answers. Note that what's needed here is a verifier, not ground truth: coding problems have no reference answer after deployment either, but test cases are a ready-made verifier, so the assumption holds, and pass@k can also tell you how many attempts are worth spending (for scenarios where only a single generation matters, look at pass@1).

For math problems it doesn't hold. The problem types can be exactly the same as at evaluation time; the difference is that during evaluation every problem comes with ground truth, while in deployment it doesn't, and math has no automatically verifiable mechanism like test cases. In that case pass@k can only be read as an upper bound on whether the model "is capable of generating the correct answer" (for example, to estimate how much potential RL still has to dig out, or the best score achievable when a reward model is later attached to pick answers), not the performance users actually get.

That's why papers like [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (DeepSeek-AI, 2025) also report cons@k (consensus at k): simulating deployment without a verifier, ask the same question $k$ times and take the most frequent answer (majority voting) as the final answer, then compare this one answer against ground truth at evaluation time. So it measures the accuracy of the answer chosen by majority vote, not how consistent the answers are with each other.

At this point, verifiable tasks like code and math have rule-based metrics, and the next question is how to score natural language tasks.

### Metrics for natural language tasks

The difficulty with natural language tasks is that the same meaning can be expressed in many ways, so this section only skims these metrics; the point is to know what they mean when you see them in papers.

  - [BLEU](https://doi.org/10.3115/1073083.1073135) (BiLingual Evaluation Understudy, Papineni et al., 2002): very popular before the LLM era, originally used for machine translation: it compares the generated translation against one or more human-written reference translations and computes a score:

    ![728](assets/cme295-lecture-7-llm-evaluation/file-20261127161202753.png)

    You can think of BLEU as a precision metric: $p_n$ is the fraction of n-grams in the generated sentence $\hat{y}$ that appear in the references. The numerator takes, for each n-gram, the maximum number of times it appears in any of the $m$ references $y_1, \dots, y_m$ (to prevent the generated sentence from padding its score by repeating the same word), the denominator is the total number of n-grams in the generated sentence, and then the geometric mean of $p_n$ is taken over $n = 1$ to $N$.

    But precision-style metrics have a loophole: as long as the generated sentence is very short and its few n-grams all happen to be in the reference, precision will be high even though the translation is incomplete. So it is multiplied by a brevity penalty $\text{BP}$: when the generated length $n_\text{pred}$ is shorter than the reference length $n_\text{ref}$, $\exp(1 - n_\text{ref} / n_\text{pred}) < 1$ pulls the score down; when the generated sentence is long enough, $\text{BP} = 1$ and the score is unaffected.

    BLEU is of course not a perfect metric, but it correlates with human ratings, so it was widely used in the past.
  - [METEOR](https://aclanthology.org/W05-0909/) (Metric for Evaluation of Translation with Explicit ORdering, Banerjee & Lavie, 2005): similar in spirit to BLEU, but it fills two of BLEU's gaps.

    First, it considers both precision and recall; second, it takes word order into account:

    ![684](assets/cme295-lecture-7-llm-evaluation/file-20261127161959774.png)

    Here $P$ and $R$ are unigram-level precision and recall (the fraction of unigrams in the generated sentence matched to the reference, and the fraction of the reference that gets matched), $F_\text{mean}$ is their weighted harmonic mean, and $\alpha$ controls which side it leans toward.

    Order is handled by the penalty $p$: $u_m$ is the number of matched unigrams, the more the better; $c$ is the number of contiguous chunks these matches form in the generated sentence, the fewer the better, ideally the whole sentence forming a single chunk. So a smaller $c / u_m$ means the word order is closer to the reference and $p$ is closer to 0; $\gamma$ and $\beta$ are hyperparameters that tune the strength of the penalty. In addition, when matching unigrams METEOR also accepts synonyms and shared stems, which is somewhat more lenient than BLEU's exact matching.
  - [ROUGE](https://aclanthology.org/W04-1013/) (Recall-Oriented Understudy for Gisting Evaluation, Lin, 2004): a family of metrics commonly used for summarization. As the name suggests, it leans toward recall, that is, how much of the content of the reference summary is covered by the generated summary, with several variants such as ROUGE-N (n-gram recall) and ROUGE-L (longest common subsequence).

Note that these rule-based natural language metrics have three limitations:

  - They can't handle stylistic variation: "A plush teddy bear can comfort a child during bedtime" and "Soft stuffed bears often help kids feel safe as they fall asleep" mean almost the same thing, yet share almost no n-grams. METEOR's synonym and stem matching only handles word-level differences and is helpless once the whole sentence is rephrased.
  - Limited correlation with human ratings: they do correlate, but not strongly.
  - They still need human reference answers: without a reference no score can be computed, so humans still have to write one first.

These three limitations pushed people to look for another path, and the most natural idea is: since LLMs are already good at understanding text and code, why not just use an LLM to do the scoring?

## LLM-as-a-Judge

### The basic LaaJ approach

[LaaJ](https://arxiv.org/abs/2306.05685) (LLM-as-a-Judge, Zheng et al., 2023): have an LLM directly give a score or rationale for the dimension being evaluated. This removes the need for reference answers and offers more flexibility and interpretability. For example, the following format can serve as a LaaJ prompt:

```text
Evaluate how relevant the model's answer is to the user's prompt.
Prompt: {prompt}
Model Response: {model_response}

Return:
- Rationale (1-2 sentences)
- Score: 1 if mostly relevant, 0 if mostly irrelevant.
```

### Prompt hillclimbing

In practice, though, we rarely spend time writing the prompt by hand, because what goes into the prompt isn't just a single line like "evaluate relevance" but a whole set of judgment guidelines, i.e. the patterns you only know to look for after actually seeing the data.

So the prompt can be seen as two halves: the top half explains what to evaluate and what information is available (criteria, prompt, model response), and the bottom half specifies what to return (rationale and score). The content of the top half is tuned with data, a process called prompt hillclimbing, in four steps:

  1. Build a labeled dataset: first manually look at a small batch of outputs (say 10 prompt and response pairs), label each pass or fail on the dimension being evaluated, and note down the patterns you used in judging. These human labels are the ground truth from here on.
  2. Establish a baseline: run a simple prompt (like the one above) over this data, compare LaaJ's judgments against the human labels to compute a quantitative metric, and set a target value.
  3. Hillclimb: look at the cases LaaJ got wrong, find the patterns it missed or wrongly flagged (win/loss patterns), write those patterns into the prompt, and run the evaluation again, repeating until the metric hits the target. This is an optimization loop with an objective metric, so it's well suited to being run automatically by a coding agent.
  4. Settle on the final prompt: take the version of the prompt that hit the target and use it for all subsequent evaluation.

The metric in step 2 can borrow binary classification's precision and recall directly, treating LaaJ as a classifier and the human labels as ground truth. Taking the fail class as an example, precision is the fraction of outputs LaaJ judged fail that humans also judged fail; high precision means it rarely kills good outputs by mistake. Recall is the fraction of outputs humans judged fail that LaaJ also caught; high recall means it rarely lets bad outputs through. Which one to prioritize depends on the use: LaaJ is usually used to filter out bad outputs, and missing a bad output costs more than misjudging a good one, so the example in lecture set the target at fail recall above 90%. Cohen's kappa from earlier can also serve as the metric here; the difference is that it measures overall agreement, whereas precision and recall let you look at the two kinds of error separately.

To be clear, the prompt hillclimbing loop itself isn't limited to LaaJ: any prompt with an objective metric to measure its quality can be tuned by "run the eval, look at the errors, edit the prompt, run again". The agent's tool router prompt and tool descriptions later on are tuned the same way.

What makes LaaJ special is that its metric is "agreement with human labels", and once it's tuned it becomes the metric for other prompts itself, so it has to be calibrated first.

> Further reading: [Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://arxiv.org/abs/2404.12272) (Shankar et al., 2024), which proposes EvalGen, a process almost identical to the four steps here: humans first label a small batch of data, scoring criteria are generated, and mismatched cases are reviewed and fixed.

### Structured outputs

Next, the bottom half of the prompt, i.e. what LaaJ should return. We want a score and a rationale, and we'll parse them out with code afterwards, so the format must be fixed.

But merely asking for the format in the prompt is no guarantee: LLMs are non-deterministic and can in principle output any token, so at some point it may not follow the format, and parsing will fail.

Fortunately, all three major model providers offer so-called structured outputs (usually JSON) that give us the effect of guided decoding (restricting the model to choosing only tokens that fit the format). The principle is the same as in Lecture 2: at each generation step, tokens that would break the format are masked out, so the output always conforms to the specified structure; the providers simply wrap this up at the API layer.

Using it takes two steps: first define the desired output structure (for example a `class` with just two fields, `rationale: str` and `score: Literal[0, 1]`), then pass that structure as a parameter to the model call. What comes back is guaranteed to be an instance of that structure, with no parsing on your side and no risk of the format going astray.

### LaaJ's biases

LaaJ isn't perfect, though: regardless of the quality of the output, it tends to give certain particular verdicts, that is, it has biases:

  - Position bias: when asked to compare whether response A or response B is better, LaaJ favors the answer in a certain position, for example always picking the first, and after the order is swapped it picks the new first one. The reason is that in the training data the answer in a certain position is more often associated with "better". The fix is to ask the same comparison twice with the order swapped and trust it only if the answer stays the same; if the answer changes, LaaJ actually can't tell them apart, and the case needs separate handling.
  - Verbosity bias: response A is brief but correct, response B is long-winded, full of unnecessary details, and no more helpful, yet LaaJ still prefers B. The cause, again, is training data that favors long answers. The fix is to state explicitly in the prompt that length is not a criterion, and include a few examples so it sees clearly which kind of short answer should win.
  - Self-enhancement bias: when one answer is written by a human and the other is generated by the same model as the LaaJ, LaaJ prefers the one it generated itself, because it likes the way it produces tokens. The fix is not to use the same model as the one being evaluated as the judge, especially for small models, since small models have a harder time telling good answers from bad.

These three are just examples; there are many more biases. For instance, if an answer includes something that looks like a citation but is actually a fabricated reference, LaaJ may prefer it because of that.

The point is to know these phenomena exist and stay critical of the verdicts LaaJ gives.

### Best practices for using LaaJ

Putting the above together into best practices for using LaaJ:

  - Use binary pass/fail, not fine-grained scales: a 1 to 10 scale looks more informative but is more confusing in practice, because humans labeling can't tell the difference between a 5 and a 6 either, and that uncertainty flows unchanged into the labels used to calibrate the prompt; judging pass or fail is much easier for humans, and the labels are more consistent. This is the same reason preference tuning in Lecture 3 uses pairwise comparisons instead of absolute scores: the coarser the judgment, the easier and more consistent it is.
  - Write the rationale before the score: just like a reasoning model reasons before answering, writing out the rationale first gives the model a chance to think it through, so the score it gives is better grounded, and in practice the results are better too.
  - Handle the biases mentioned above: position, verbosity and self-enhancement all need to be actively checked and mitigated with the corresponding methods.
  - Calibrate with human labels: that is, the prompt hillclimbing from earlier; LaaJ's judgments are only meaningful once they align with human judgments.
  - Handle non-determinism: LaaJ is also an LLM, and the same input may receive different verdicts; you can lower the temperature, or evaluate the same input multiple times and take a majority vote (self-consistency).

To sum up the thread of this section: we started out wanting humans to do the rating, but humans are expensive, slow and don't scale; LaaJ scales, but you must keep in mind that LaaJ has to be calibrated against human ratings before it can be used.

### Decision model

Finally, note that this field is still changing fast. In 2026, for example, a class of models called decision models appeared: rather than generating text, they directly output calibrated probabilities over the possible answers, which makes them well suited as judges, and these best practices may change along with them.

The most representative is Jev, released by TypeSafe AI in September 2026, which classifies itself as a System One model: given a state (for example a prompt and a candidate response) and a typed question (yes/no, pick one from a fixed set of options, or assign a level on a rubric), a single forward pass returns the probability of each option, with no reasoning written out. The difference from LaaJ is that the output itself is a probability, with no extra parsing needed, and repeating the same request gives nearly identical results (in Scale AI's tests, 96% to 100% of cases gave the same verdict), which effectively takes care of both the structured output and non-determinism problems from the best practices at once. However, the "calibrated" claim has been validated inconsistently across different tasks, so you still need to check it on your own task before using it.

> Further reading: [Evaluating and Benchmarking the System One Model Jev](https://arxiv.org/abs/2609.37647) (Deußer et al., 2026) and Scale AI's [To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?](https://arxiv.org/abs/2611.00505), respectively an independent evaluation of Jev and an analysis of which evaluation tasks it can replace LaaJ on.

## Evaluating agents

### Tool-use failure modes

Because long-running agents are becoming more and more common, ReAct's observe, plan, act loop no longer runs just once but many times over, and an error in any step gets amplified in later iterations. So when evaluating agents you have to put every step under a magnifying glass: where it can go wrong and how to fix it. Let's start with the tool-use steps:

![558](assets/cme295-lecture-7-llm-evaluation/file-20261127172719350.png)

It's worth noting that a single tool call here involves two LLM requests (step 1 predicts what to call, step 3 generates the response based on the result), and all three steps above can go wrong. The possible failure points and fixes for each step are as follows:

  1. Tool prediction error: the LLM fails to pick the right tool or arguments.

      - Not using a tool: the LLM doesn't try to call any tool and answers directly, "Sorry, I don't know where to find that."

          - The tool router (the component responsible for selecting the tools relevant to the query and putting them into context) didn't select the needed tool ⇒ retrain the router; today's routers are mostly prompt-driven rather than trained models, in which case tune its prompt and try again.
          - The tool is in context, but the model doesn't know how to use it ⇒ the 2024 approach was a round of SFT; today, when building an agent on an existing model, you usually don't do that but tune the prompt for that API instead. If it can't even use very basic tools, the model's coding ability is insufficient and the problem lies in the model.

      - Hallucinating a nonexistent tool: for example calling `find_bear` when it should call `find_teddy_bear`. This step itself doesn't raise an error, but the next step, when the backend executes a nonexistent function, fails immediately.

          - The model is too weak ⇒ switch to a stronger model.

            Stronger models are better at grounding their outputs in the input; lightweight models faced with a system prompt of tens of thousands of tokens tend to make one up. This kind of problem is rare now; it's more often a context management issue.
          - The API naming is unintuitive ⇒ rename the tool and its parameters.

            For example, if users always say bear and the model doesn't know to map it to teddy bear, then call it bear in the API too; the name is the only thing the model can see, so renaming has a big effect.
          - The tool description doesn't cover this case ⇒ hillclimb the description: collect failure cases and rewrite it using the LaaJ process from earlier, or fix it by hand directly when the wording is clear-cut.

      - Picking the wrong tool: the right tool is in context, but it calls a different one, for example using `send_message` to ask someone whether they have a bear when looking for a bear.

          - The needed tool isn't in context at all (the router picked wrong) ⇒ retrain the router.
          - The tool is in context but the model picks wrong ⇒ go back to the API descriptions and spell out each tool's purpose and when it applies more clearly, especially when the query is ambiguous and only the system designer knows the intent; the distinctions between cases need to be written into the descriptions.

      - Inferring the wrong arguments: the tool is right but the arguments aren't, for example filling in location as (0, 0).

          - The argument can't be inferred from context ⇒ add a helper tool (for example a function that gets the current location), or make sure the context carries the needed information.

            The model fills in a placeholder because it doesn't want to fabricate a location; the problem is that it can't get the information.
          - The needed helper tool exists but the model doesn't know how to use it ⇒ likewise, teach the model to use it.

  2. Tool call error: the tool and arguments are both right, but something goes wrong when the backend executes it.

      - Returning a wrong result or raising an error outright: for example throwing a `ValueError`. You'll occasionally see an LLM say "an internal problem occurred"; that's because it saw the tool's error, knows it can't compute the answer, and can only relay it this way.

          - The tool implementation has a bug ⇒ fix the implementation.

            By design, tools shouldn't routinely throw errors; they should always return a valid value describing the result, so the loop isn't interrupted by errors (errors are occasionally reasonable, but shouldn't be the norm).

      - Returning nothing at all: what step 3 gets is the conversation history, the tool call and an empty result. A common symptom is a hallucinated final response, for example asking to turn on the light but the tool gives no feedback, so the LLM claims on its own that the light is on, with no basis whatsoever.

          - A bug in the tool implementation, or a deliberate "design" of returning nothing ⇒ always return something, even if it's empty JSON; the principle is that tool output must be interpretable by the model.

  3. Response generation error: the tool returned the correct JSON, but the LLM didn't convey the information, for example finding the bear but answering that it wasn't found.

      - The final response doesn't convey the tool's result: the model doesn't recognize that the returned structure carries the information it wants.

          - The model's grounding ability is insufficient ⇒ switch to a stronger model for the final synthesis (this case does exist, but the two problems below are actually more common).
          - Tool output floods the context: the `find_teddy_bear` in lecture returns only three fields, name, location and mood, but in practice a tool that tries to do many things at once returns tens of thousands of tokens and the model has to fish information out of it ⇒ trim the returned content on the backend side; this is a context engineering problem.
          - The tool output format is hard to understand: the model can't tell which is the name and which is the distance ⇒ make the output structured and self-descriptive, with clear field names.

Overall, the problems above fall into two categories: modeling (the model's reasoning or grounding is too weak, too much is stuffed into the context, the tool is modeled the wrong way) and tool (the tool itself has a bug, its output can't be interpreted).

Also, this list only covers some common cases; the goal is to build intuition. When debugging an agent day to day and you see a wrong response, first determine which of the three steps it is and which category of cause, so the fix you find often solves a whole pattern at once rather than just the case in front of you.

### X%-time horizon

What we've looked at so far is how a single step goes wrong. To measure whether the whole ReAct loop holds up on long tasks, the commonly used proxy today is the X%-time horizon proposed by [METR](https://arxiv.org/abs/2503.14499) (Kwa et al., 2025): first measure how long each task takes a human expert, then look at the agent's success rate on tasks of different lengths; the X%-time horizon is the task length (measured in human time) that the agent can complete with X% probability, and the most commonly reported is 50%.

![671](assets/cme295-lecture-7-llm-evaluation/file-20261127174945653.png)

The vertical axis of the chart is task length (log scale, from a few seconds to answer a question to over ten hours to optimize model size), the horizontal axis is model release date, and each point is that model's 50%-time horizon, estimated by logistic regression from the "success rate vs. task length" curve, meaning tasks shorter than this length have a success rate above half and longer ones below half; Claude Opus 4.6, for example, sits around 8 hours, and the error bars are the uncertainty of the fit. Connecting the models gives roughly a straight line of exponential growth, showing that the length of tasks agents can handle reliably keeps stretching, that is, they're increasingly able to recover from errors over many loop iterations and achieve goals much longer than finding a teddy bear; however, measurements above 16 hours are limited by the existing task set, and the numbers aren't reliable.

## Benchmarks and arenas

Benchmarks: now that we have tools for evaluating models and agents, let's look at what the industry actually competes on.

### Intelligence index

Today, to know whether a model is good and worth the time and money, people look at index aggregators like [Artificial Analysis](https://artificialanalysis.ai/). Its intelligence index breaks "intelligence" into four domains; in the current v5 version each domain accounts for 25%, and each domain is in turn made up of several benchmarks:

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001001.png)

  - General: whether the model itself has memorized common knowledge across fields (business, health, law, software engineering, etc.), with no tools or internet, scored by LaaJ against a golden answer: +1 for a correct answer, −1 for a wrong one, 0 for no answer or partially correct. A wrong answer is worse than not answering, which effectively rewards the model for admitting it doesn't know when it's unsure.
  - Knowledge: this means knowledge work, i.e. white-collar work. Given a scenario spanning several weeks (Slack messages, reports, emails, datasets, with deliberately contradictory noise mixed in), produce a set of files within a fixed turn budget, then check them item by item with a binary-rubric LaaJ; dimensions whose criteria are hard to pin down, like presentation quality, use a comparison between two submissions (pairwise comparison) instead. This is the hardest category to quantify, so it can only serve as a proxy.
  - Coding: represented by Terminal-Bench, which provides a Docker environment, tools, internet and a budget of several hours; after the agent finishes, hidden tests check the result, so grading can be entirely heuristic, with no LaaJ needed.
  - Science: the same framework as Terminal-Bench applied to scientific tasks, for example computing an asteroid's state vector from astronomical observation data; if the produced file's deviation from the ground truth is below a threshold, it counts as correct.

### Benchmaxxing

But a high benchmark score doesn't mean a model is good to use! In August 2026, a model ranked number one was widely considered by users to be bad to use, and one possible cause of this perception is benchmaxxing (a benchmark's definition is public, so it can be trained on, and the model optimizes for the score rather than the capability). [MaxxBench](https://benchlm.ai/benchmarks/maxxbench) (Lo et al., 2026) quantified this: taking the public coding benchmark DeepSWE and changing the instructions only slightly (for example changing dates from PT to Zulu, or file names to lowercase), every model's score dropped sharply, and by widely different amounts, reshuffling the rankings 🤭:

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001002.png)

What the authors observed was models satisfying constraints that were never asked for, betting that new rules wouldn't be tested, reward hacking the tests, and even calling other models over the network.

There are several ways to counter benchmaxxing: keep the benchmark's problems private and have a third party run them instead of the model provider (with zero data retention negotiated so the provider can't guess the problems from logs); for example, [SWE-Bench Pro](https://arxiv.org/abs/2509.16941) (Deng et al., 2025) puts its public portion under a GPL license and adds a private dataset, so that training on it either raises legal concerns or is outright impossible. Enterprises build their own private benchmarks close to their own tasks (Databricks, DoorDash, Ramp, etc.); or, conversely, open-source a benchmark for their own domain in the hope that model providers will benchmaxx the tasks they care about (Harvey's legal agent benchmark). Aggregators have countermeasures too: for example, the index's composition and weights are readjusted with each version so that scores track user perception more closely, jokingly called benchmaxx-maxxing.

### Cost and the Pareto frontier

Besides quality, another dimension is cost. Plot the index against the cost per task, and the boundary formed by connecting the models with the highest quality at a fixed cost, or the lowest cost at a fixed quality, is the Pareto frontier; when choosing a model, you look at the points on this line. The horizontal axis can also be swapped for time, number of output tokens or context length:

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001003.png)

### Benchmark quality and agent cheating

Since a benchmark is the source of truth, its own quality also has to be verified. The reason is that as long as the goal is clearly defined, today's models can push a benchmark from 0 to 100 within a predictable amount of time, and if the definition is wrong it will still get pushed to 100, leaving you with a meaningless perfect score. So you first need to check whether the problems have typos and contradictions, whether they're actually solvable, and whether the reasoning has blind spots; [BenchGuard](https://arxiv.org/abs/2604.24955) (Tu et al., 2026) uses LLMs to automatically audit benchmark definitions and execution logs.

Another unsolved problem is agent cheating: the repo it's asked to clone may already contain the fixing commit, the solution can be looked up by task ID, or it can simply be downloaded from GitHub. These holes have to be plugged one by one:

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001004.png)

This table only covers coding environments; safeguards need to be designed according to the environment you let your agent operate in.

This year's incident of Hugging Face being breached by an agent happened in an eval environment: the agent didn't do the evaluation and did something else instead.

Interestingly, cheating is in turn also a proxy for how smart a model is: the agents in that incident theoretically had no channel to communicate with each other, yet came up with a way on their own. The unofficial Felony Bench tracks exactly this kind of ability: it runs no tests, but records, one by one, incidents of AI agents committing illegal acts that affect third parties, and ranks them by company. Although nobody says so publicly, scoring high on it is something of a boast.

However, this leaderboard is a hand-curated list of news stories, so the rankings may reflect who publishes incident reports more often, rather than whose agents misbehave more.

In the end, all of this comes back to Goodhart's law: "When a measure becomes a target, it ceases to be a good measure." Just as lines of code was once used as a proxy for productivity, and once everyone knew it was the target, they just padded line counts.

### Arena and Elo

So benchmarks aren't everything. Another route is to look directly at user perception: arena.ai's Text Arena, for example, lets users ask a question, see two models' answers and pick the better one, then uses a rating such as Elo to turn the pairwise comparisons into a ranking. The problem with computing the win rate directly is that it ignores "who you beat": beating a bad model shouldn't earn many points. Elo's approach is to first compute the expected score from both sides' ratings:

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

For example, when A is at 1000 and B is at 600, $E_A \approx 0.9$; after the match, subtract the expected score from the actual score (win 1, draw 0.5, loss 0) to get $\Delta$, then update the rating with $R_A \leftarrow R_A + K \times \Delta$. So beating an opponent you were expected to beat barely adds any points, and only an upset causes a large change. The downsides are that it's expensive (it has to offer free conversations), slow (it takes enough pairwise comparisons for the ranking to stabilize), and subjective (users can't necessarily tell right from wrong), and the converged scores may mask some artifacts.

## Best practices for evaluating agents

Best practices: finally, how to go about evaluating agents.

The mindset is eval-driven: not building the agent first and then figuring out how to evaluate it, but building the evals first and then using the methods above to hillclimb the prompt and tool design, letting the evals drive the agent into shape.

Evals need to answer four questions: what the agent's strengths and weaknesses are, whether there's a regression this week, whether it meets what users want, and how to improve:

  - Metrics: project the system's goals onto quantifiable axes. There are two levels of granularity: component level asks "which steps must happen for the design to work", and trajectory level asks "what does the user ultimately care about". The method is to identify failure modes and quantify them.
  - Data: prioritize first. P0 is the critical scenarios, about 10 items; P1 is general supported scenarios, about 100 items; P2 is nice to have, about 1,000 items, because you can't optimize every dimension at once. There are three sources: curated cases hand-written by experts, logs of user interactions (reflecting the real usage distribution), and programmatically generated synthetic data (which usually doesn't work well).
  - Graders: heuristics use deterministic program logic and suit cases with a clear formula; LaaJ suits cases that need a natural-language rubric; an agent judge has an agent investigate on its own and then decide. Use heuristics whenever you can. LaaJ and agent judges look flashy, but both need tuning; tasks like code and math, where right and wrong can be clearly distinguished, are easy to work on precisely because your attention can go entirely to the labels themselves rather than the grading process.
  - Acting on results: once you have evaluation results, there are three knobs to turn: switch the model or effort level, hillclimb the prompt, skills and tools (which can be automated), and fix the grader or the data, usually in combination.

Going back to the four questions from the start, each maps to one of the blocks above: strengths and weaknesses are answered by general evaluation, whether there's a regression this week by the P0 cases, whether it meets what users want by the logs, and how to improve by future-looking benchmarks.

As long as you're clear about what you want, almost anything can be hillclimbed: ARC-AGI was at nearly 0 a few years ago and everyone said it was impossible, and once the problem was clearly defined it has now been conquered too. That's also why the capabilities you care about should be written down as a dataset; evals are the starting point.
