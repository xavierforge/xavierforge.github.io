---
title: "Stanford CME 295 Notes (4): RL for LLMs, PPO to GRPO"
description: "Reading notes on Lecture 4 of Stanford CME 295: viewing text generation as RL decision-making, the two kinds of reward, deriving REINFORCE from the policy gradient and the log-derivative trick, how its three challenges are answered by a baseline, the value function and the advantage, PPO's clipping and KL penalty and the roles of the three policies, then the group-relative advantage of GRPO and DAPO, and the strengths and limits of on-policy distillation."
publishDate: 2026-10-31
coverImage:
  src: ./assets/cme295-lecture-4-rl-with-llms/cover.png
  alt: "Stanford CME 295 Lecture 4: Reinforcement Learning with LLMs cover"
tags: [Stanford CME 295, LLM, Reinforcement Learning, Post-training, 讀書筆記]
draft: false
sourceHash: 6030903b9f4a2ddb
---
:::caution[AI-translated]
This article was machine-translated from the original Chinese with AI assistance.

If anything reads oddly or looks wrong, please [leave a comment](#comments) and I'll fix it.
:::

> [!NOTE] Stanford CME 295 Notes Series
> 1. [Rethinking the Transformer from Attention](/en/posts/cme295-lecture-1-transformers/)
> 2. [LLM Architecture Choices, from BERT and GPT to MoE and RoPE](/en/posts/cme295-lecture-2-large-language-models/)
> 3. [How LLMs Are Trained, from Pre-training to RLHF and GRPO](/en/posts/cme295-lecture-3-llm-training/)
> 4. **Training LLMs with RL, from REINFORCE and PPO to GRPO (this post)**
> 5. [LLM Systems, from FlashAttention to MTP](/en/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents, from RAG to Coding Agents](/en/posts/cme295-lecture-6-ai-agents/)
> 7. [LLM Evaluation, from LaaJ to Benchmarks](/en/posts/cme295-lecture-7-llm-evaluation/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## Viewing LLM generation through the RL framework

RL has an agent repeatedly take actions in an environment and adjust its strategy based on the reward it receives. Applied to LLMs, the process of generating text can itself be viewed as a sequence of such decisions:

![586](assets/cme295-lecture-4-rl-with-llms/file-20261029115257989.png)

- Agent (the entity that makes decisions) $\Rightarrow$ the LLM itself.
- Environment (what the agent interacts with; it moves to a new state after receiving an action) $\Rightarrow$ the current token sequence: each time a token is generated, it is appended to the sequence, forming a new state.
- State $s_t$ (what the agent currently observes) $\Rightarrow$ at the token level, "the input so far", i.e. the prompt plus the tokens generated so far; at the response level, the prompt.
- Action $a_t$ (the choice the agent makes in that state) $\Rightarrow$ at the token level, the next token; at the response level, the whole response.
- Policy $\pi_\theta(a_t \mid s_t)$ (the probability distribution over actions in a given state) $\Rightarrow$ at the token level, the probability of the next token, i.e. the LLM's output distribution; at the response level, the probability of producing the whole response conditioned on the prompt.
- Reward $r_t$ (the feedback the environment gives for an action) $\Rightarrow$ usually a score given only once, after the whole response ends, coming from a reward model or from verification against ground truth; the intermediate tokens get almost no reward (if any, it is mostly just the KL penalty).

## The two types of reward

There are two types of reward:

- Subjective: for example, human preferences, usually approximated by a reward model trained with Bradley-Terry; RL from Human Feedback (RLHF) in preference tuning belongs to this type.
- Verifiable: for example, math or coding problems with ground truth, where correctness can be judged directly by rules; reasoning training mostly belongs to this type, called RL with Verifiable Rewards (RLVR).

## Policy gradient and the log-derivative trick

The goal of RL is to find model parameters $\theta$ such that trajectories sampled from the policy $\pi_\theta$ obtain the highest cumulative reward on average:

![309](assets/cme295-lecture-4-rl-with-llms/file-20261029141540133.png)

Here a trajectory $\tau$ is the whole sequence of "states and actions" produced by the agent interacting with the environment. In an LLM, it is the process of starting from the prompt and generating a complete response one token after another, and $R(\tau)$ is the reward this response finally receives.
As with other machine learning problems, we want to optimize this objective by gradient ascent, so we need to compute $\nabla_\theta J(\theta)$.
However, because $\theta$ appears in the subscript of the expectation $\tau \sim \pi_\theta$ (which decides which trajectories get sampled), if we compute the gradient by first sampling a few trajectories, computing the average reward $\frac{1}{N}\sum_i R(\tau_i)$, and then differentiating it, the result is zero because $R(\tau_i)$ does not depend on $\theta$. In other words, the influence of $\theta$ is hidden in the sampling step, and once the samples are drawn and fixed, that influence disappears.
To recover the influence of $\theta$, we write the expectation as an integral so that the gradient acts directly on the probability:

$$
\nabla_\theta J(\theta) = \nabla_\theta \int \pi_\theta(\tau)\, R(\tau)\, d\tau = \int \nabla_\theta \pi_\theta(\tau)\, R(\tau)\, d\tau
$$

However, this integral cannot be estimated by sampling: sampling can only estimate "an expectation under some probability distribution", and $\nabla_\theta \pi_\theta(\tau)$ can be negative and does not sum to 1, so it is not a distribution we can sample from. Computing it directly would require enumerating every possible trajectory, which is also infeasible. In other words, although $J(\theta)$ itself is an expectation, once the gradient is moved inside the integral, $\nabla_\theta J(\theta)$ no longer is.
So the next step is to find a way to turn the gradient back into the form of an expectation. This is where a small trick called the log-derivative trick comes in: using $\nabla_\theta \log \pi_\theta = \frac{\nabla_\theta \pi_\theta}{\pi_\theta}$, i.e. $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$, we reassemble the probability distribution $\pi_\theta(\tau)$ inside the integral:

$$
\nabla_\theta J(\theta) = \int \pi_\theta(\tau)\, \nabla_\theta \log \pi_\theta(\tau)\, R(\tau)\, d\tau = \mathbb{E}_{\tau \sim \pi_\theta}\big[R(\tau)\, \nabla_\theta \log \pi_\theta(\tau)\big]
$$

This is the policy gradient theorem.
With this, the gradient can also be estimated by sampling, and sampling is now merely a means of estimating the expectation: the sampled trajectories are treated as fixed data, and the gradient flows back to the model through $\nabla_\theta \log \pi_\theta(\tau)$, i.e. "the log probability of this fixed trajectory", rather than through the act of sampling. The influence of $\theta$ that was hidden in the sampling and vanished once the samples were fixed is now written explicitly into this term.
With the general form in hand, we then map it onto LLMs:

![400](assets/cme295-lecture-4-rl-with-llms/file-20261029151246915.png)

The "·" in the figure is used in two ways: the $[\,\cdot\,]$ inside the expectation brackets is a placeholder meaning "any quantity to be averaged", such as $R(x, y)$ or $R(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)$; the figure leaves it blank deliberately to stress that no matter what goes inside, the averaging works the same way. The "·" in $\pi_\theta(\cdot \mid x)$, on the other hand, stands for "a response not yet specified". That is, $\pi_\theta(\cdot \mid x)$ does not mean the probability of one particular response, but the model's entire probability distribution over all possible responses given the prompt $x$, and $y \sim \pi_\theta(\cdot \mid x)$ means drawing a response from this distribution.
In general, the whole trajectory $\tau$ is produced by the policy, but in an LLM the trajectory consists of two parts: the prompt $x$ is drawn from the prompt dataset $\mathcal{D}$ and has nothing to do with the model; only the response $y$ is generated by the LLM according to $\pi_\theta(\cdot \mid x)$. The expectation therefore has to be split into two levels, with the outer level averaging over prompts and the inner level averaging over the responses generated by the model. And since $\theta$ only affects the inner level, applying the same log-derivative trick gives:

$$
\nabla_\theta J(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\Big[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[R(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x)\big]\Big]
$$

Here $\log \pi_\theta(y \mid x)$ can be decomposed by the chain rule into the sum of the log probabilities of each token in the response, $\sum_t \log \pi_\theta(y_t \mid x, y_{<t})$, the same quantity that SFT computes.
So the policy gradient can be understood as reward-weighted SFT: SFT raises the log probability of demonstration responses; the policy gradient raises the log probability of responses the model generates itself that get high reward, pushing harder the higher the reward, and pushing the probability down instead when the reward is negative.

## REINFORCE: estimating the gradient by sampling

The remaining problem is that this gradient is still an expectation, and we cannot enumerate all prompts and responses to compute it directly, so in the end we need to turn it into an algorithm that can actually be run.
This is where the spirit of Monte Carlo comes in: since we cannot compute the expectation, we actually sample and estimate it with the sample average; the more samples, the more accurate the estimate.
[REINFORCE](https://link.springer.com/article/10.1007/BF00992696) (Williams, 1992) does exactly this:

1. Given a prompt $x$, have the model generate a response $y \sim \pi_\theta(\cdot \mid x)$.
2. After the response is fully generated, compute the reward $R = R(x, y)$.
3. Compute $g = R\, \nabla_\theta \log \pi_\theta(y \mid x)$, which is one sampled estimate of the gradient.
4. Update the parameters with $\theta \leftarrow \theta + \alpha g$, where $\alpha$ is the learning rate; this is gradient ascent, since the goal is to maximize reward.

In RL, this approach is called a Monte Carlo algorithm. Besides estimating the expectation with a sample average, the name has another meaning: it must wait for the whole trajectory to finish and obtain the actual complete reward before updating, i.e. step 2's "after the response is fully generated", rather than using another model midway to predict how much it can score in the future (the latter is exactly what the value model in PPO does).
The most expensive part is step 1, because LLMs generate responses auto-regressively: tokens must be produced one after another in order, which cannot be computed in parallel the way training can, and the longer the response, the slower it is, while responses in reasoning tasks tend to be especially long. Worse still, the policy gradient requires samples to come from the current model $\pi_\theta$; once the parameters are updated, the old samples no longer match the current distribution and must be regenerated. As a result, a large share of RL training time is spent on generation rather than on updating parameters.

### Reusing samples with importance sampling

To let each expensive batch of samples be used a few more times, we can instead sample from a fixed model $\pi_{\theta_{\text{fix}}}$, update $\theta$ several times in a row on the same batch, and then use importance sampling to correct for the gap between the two distributions:

$$
\mathbb{E}_{\tau \sim \pi_\theta}\big[f(\tau)\big] = \int \pi_{\theta_{\text{fix}}}(\tau)\, \frac{\pi_\theta(\tau)}{\pi_{\theta_{\text{fix}}}(\tau)}\, f(\tau)\, d\tau = \mathbb{E}_{\tau \sim \pi_{\theta_{\text{fix}}}}\left[\frac{\pi_\theta(\tau)}{\pi_{\theta_{\text{fix}}}(\tau)}\, f(\tau)\right]
$$

The middle step just multiplies and divides by $\pi_{\theta_{\text{fix}}}$, so the two sides are exactly equivalent; $\frac{\pi_\theta}{\pi_{\theta_{\text{fix}}}}$ is called the importance sampling ratio.
Intuitively, if a trajectory is more likely under the new model than under the old one, it should count more, and less otherwise.
Note that no responses are regenerated here: the content of the responses generated by $\pi_{\theta_{\text{fix}}}$ stays fixed, and the probabilities recorded during generation are the ratio's denominator; for each update, we only need to feed the same response into the current $\pi_\theta$ for one forward pass to compute, in parallel just like SFT, its probability under the new model as the ratio's numerator. The expensive generation is done only once, and every later update is just cheap scoring.

### Training challenges of REINFORCE

Even with the generation cost addressed, REINFORCE still has three training challenges:

- High variance gradients: although this estimate is correct in expectation, only a few responses are sampled each time, so the estimated gradient fluctuates a lot and training is unstable.
  The most intuitive mitigation is to sample a batch of prompts and responses at once and average their $g$ before updating, but this only partly reduces the fluctuation. The more fundamental problem lies in the absolute value of the reward: for example, when every response's reward is positive, every response gets its probability raised, just by different amounts, and the model has a hard time telling which responses are actually better.
  So the more common fix is to replace $R$ with $R - b$: subtracting a baseline $b$ (for example, the expected average reward) greatly reduces the variance, so only responses better than expected get their probability raised, while those worse than expected get pushed down.
  Note that this does not change the expected value of the gradient. Since $b$ does not depend on $y$, it can be pulled straight out of the expectation:

  $$
  \mathbb{E}_{y \sim \pi_\theta}\big[(R - b)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \mathbb{E}_{y \sim \pi_\theta}\big[R\, \nabla_\theta \log \pi_\theta(y \mid x)\big] - b\, \mathbb{E}_{y \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big]
  $$

  The only extra part is the last term, and the expectation in it is always 0, which can be proven by applying the log-derivative trick in reverse:

  $$
  \mathbb{E}_{y \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big] = \sum_y \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x) = \sum_y \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta \sum_y \pi_\theta(y \mid x) = \nabla_\theta 1 = 0
  $$

  So no matter what $b$ is, the expected gradient stays the same. Intuitively, the probabilities of all responses always sum to 1, so raising the probability of some responses necessarily lowers others, and on average the pushes cancel out exactly. Subtracting the same $b$ from every response therefore does not change the overall direction; it only changes how much, and in which sign, each sample is pushed.
  And this $R - b$ is the advantage mentioned in Lecture 3: PPO estimates $b$ with a value model, while GRPO directly uses the average reward of several answers to the same question as $b$. 
- No explicit token-level credit: the whole response has only one reward $R$, and every token in $\nabla_\theta \log \pi_\theta(y \mid x) = \sum_t \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$ is multiplied by the same $R$. That is, in a correct chain of reasoning, the crucial step and the irrelevant filler words are reinforced equally, and in an incorrect chain of reasoning, the correct earlier steps get pushed down together with the final step that went wrong.
  The model cannot learn from this "which token exactly was right or wrong", so learning efficiency is very low. PPO's value model exists to handle exactly this: at each position it estimates "how much we expect to score from here on", giving each token its own advantage; by comparison, GRPO assigns the same advantage to all tokens in a response, and on this point remains quite coarse. 
- No constraint on magnitude of policy updates: vanilla REINFORCE only heads in the direction of higher reward without limiting how much the model can change, but in fact we don't want the model to stray too far from its starting point. First, the starting SFT model is already quite good, and RL is meant to fine-tune it rather than tear it down and start over; second, large changes to the parameters may make the model regress on existing tasks; third, the farther from the starting point, the more likely reward hacking becomes, i.e. exploiting loopholes in the reward model to produce responses that score very high but are actually terrible. The importance sampling introduced above also aggravates this problem: the farther $\pi_\theta$ is from $\pi_{\theta_{\text{fix}}}$, the more extreme the ratio.
  So we need to keep $\pi_\theta$ from straying too far from a reference model, which raises a question: how do we quantify the gap between two distributions? The answer is the KL divergence mentioned in Lecture 3, which is also where PPO and GRPO's KL penalty, and their use of clipping to limit the update size, come from.

## PPO (Proximal Policy Optimization)

Earlier, REINFORCE weighted the gradient by the reward of the whole response, measuring "how good this response is"; PPO changes this into two things: "maximize the advantage", which measures "how good this step is compared with expectations" and addresses the second challenge above, and "don't stray too far from the original model", which addresses the third challenge (this is what the Proximal in the name refers to).

### Advantage and the value function

A simple example helps here. The prompt is "Teddy is in a box. Where is Teddy?", and the model is generating the answer "In the box." word by word.
Suppose we can estimate at each position "if we keep writing from the current beginning, how much reward we will end up with": after writing "In" it is about 0.6, after "In the" it is 0.7, and after "In the box" it jumps to 0.95.
The jump from 0.7 to 0.95 means the token "box" made the outcome noticeably better, so its contribution is $0.95 - 0.70 = +0.25$. This way, even though the whole response has only one final reward, each token can still get its own credit or blame.
This "expected final reward if we keep writing from the current beginning" is the value function:

$$
V^\pi(x, y_{<t}) = \mathbb{E}_\pi\big[R_{\text{future}} \mid x, y_{<t}\big]
$$

Here $x$ is the prompt, $y_{<t}$ is the part of the response generated so far, and the superscript $\pi$ indicates that this expected value is with respect to a particular policy, because what gets written "if we keep writing from the current beginning" depends on the model itself.
In practice, the value function is estimated by a separate value model. Like the reward model, it is an LLM with a regression head that outputs a scalar, but it outputs a prediction at every token position, and its training label is the reward the whole response finally receives. Also, because it depends on the policy, the value model must be trained together with the policy: once the policy is updated, the expected values have to be adjusted accordingly.
With the value function, the "jump" in the earlier example can be written as the advantage: treating $(x, y_{<t})$ as the state and $y_t$ as the action, we compare the value after choosing $y_t$ with the value before, and the difference is the change this choice brings:

$$
A^\pi(x, y_{<t}, y_t) = V^\pi(x, y_{\leq t}) - V^\pi(x, y_{<t})
$$

$A_t > 0$ means this token is better than expected and its probability should be raised; $A_t < 0$ means it should be lowered.
This can also be seen as an extension of the REINFORCE baseline: $V^\pi(x, y_{<t})$ is a baseline that varies with position, which not only reduces variance but also gives each token its own credit (in reality PPO computes the advantage in a more complex way, using GAE to take a weighted average of multi-step differences to balance the bias and variance of the estimate; here we only take the intuition).
So the objective changes from maximizing the expected reward to maximizing the expected advantage:

$$
\mathbb{E}_t\big[R_t\big] \;\longrightarrow\; \mathbb{E}_t\big[A_t\big]
$$

In actual training, though, as mentioned for REINFORCE above, to save the expensive generation cost PPO uses $\pi_{\text{old}}$ (i.e. the $\pi_{\theta_{\text{fix}}}$ from earlier) to generate a batch of samples, then updates $\pi_\theta$ several times in a row on the same batch, so an importance sampling ratio is needed to correct for the gap between the two:

$$
\mathbb{E}_t\left[\frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}\, A_t\right] = \mathbb{E}_t\big[\rho_t(\theta)\, A_t\big]
$$

Here $\rho_t(\theta)$ is the probability ratio between the current policy and the old policy at the $t$-th token.
Note that, unlike the ratio computed over a whole trajectory earlier, this one is computed per token (the advantage itself is token-level).

> [!NOTE] Further reading: [GAE](https://arxiv.org/abs/1506.02438) (Generalized Advantage Estimation, Schulman et al., 2015) 
> Describing the advantage above as "the value after choosing $y_t$ minus the value before" is a simplified intuition; in practice PPO uses GAE.
> This is because, looking at only a one-step difference, the result depends entirely on the value model's predictions, and when the value model estimates poorly the advantage becomes biased; conversely, looking several steps ahead and using more of the reward actually received reduces the bias but increases the variance of the estimate. GAE uses a parameter $\lambda$ to trade off between the two, taking a weighted average of the estimates over different numbers of steps.

### Not straying too far from the reference model: clipping and KL penalty

As for the second point, "don't stray too far from the original model", there are two common approaches.
The first is clipping, which restricts the ratio to $[1-\epsilon, 1+\epsilon]$:

$$
J(\theta) = \mathbb{E}_t\Big[\min\big(\rho_t(\theta) A_t,\ \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\, A_t\big)\Big]
$$

When $A_t > 0$, the benefit of raising this token's probability is counted only up to a ratio of $1+\epsilon$; when $A_t < 0$, the benefit of lowering the probability is likewise counted only down to $1-\epsilon$. Beyond that range, there is no further incentive to update, and taking the $\min$ ensures the more conservative of the two is always used, which amounts to limiting each step to a small one.
The second is to add a KL penalty directly to the objective:

$$
J(\theta) = \mathbb{E}_t\Big[\rho_t(\theta) A_t - \beta\, \text{KL}\big(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_{\text{ref}}(\cdot \mid s_t)\big)\Big]
$$

The KL divergence quantifies the gap between the current policy and the reference model (usually the post-SFT model); the larger $\beta$, the stricter the constraint.
Note that the two constrain different things: clipping compares against $\pi_{\text{old}}$ and limits how far "each step" can go; the KL penalty compares against the fixed $\pi_{\text{ref}}$ and limits how far the model can deviate "in total". In practice they are often used together.
This KL penalty is also exactly the link to DPO: DPO is derived from the same objective of "maximizing reward while a $\beta$-weighted KL constraint keeps it from deviating from $\pi_{\text{ref}}$", so the $\beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ in the DPO loss uses the same $\beta$ and the same $\pi_{\text{ref}}$. The difference is that PPO computes the advantage with a reward model and a value model and then optimizes step by step, whereas DPO writes the reward directly as the policy's own implicit reward, skipping RL.

### Three different policies

Note that three different policies appear in this lecture: $\pi_\theta$ is the model being trained, updated at every step; $\pi_{\text{old}}$ is the model used to generate samples in the current round, replaced by the current $\pi_\theta$ at the end of each round; and $\pi_{\text{ref}}$ is the post-SFT model, which stays fixed throughout training.

## GRPO: replacing the value model with a group of responses

PPO needs to additionally train a value model roughly as large as the policy to provide the baseline, which is both laborious and memory-hungry, and on reasoning tasks where only the final answer gets a reward, the value model itself is hard to estimate accurately. GRPO therefore drops the value model and obtains the baseline another way: for the same prompt $x$, it generates a group of $G$ responses $o_1, \dots, o_G$, uses the group's average reward as the baseline, and then divides by the standard deviation to normalize the scale, giving each response's advantage:

$$
\hat{A}_i=\frac{R(x,o_i)-\text{mean}(\{R(x,o_1), \dots, R(x,o_G)\})}{\text{std}(\{R(x,o_1), \dots, R(x,o_G)\})}
$$

Responses better than the group average get a positive advantage; those worse than average get a negative one. This is what Group Relative in the name means.

### Comparing the architectures of GRPO and PPO

Beyond this, GRPO's objective contains clipping and a KL penalty just like PPO's. The figure below compares the two architectures, with yellow for models being trained and blue for frozen models:

![648](assets/cme295-lecture-4-rl-with-llms/file-20261030203249667.png)

The most obvious difference is the number of models to train: PPO has to train both the policy model and the value model (the line from GAE back to the value model is the actual return being used as the value model's training target); GRPO drops the value model and only needs to train the policy model.
Also, the reward model in the figure is not required: in tasks like math and coding where there is ground truth to compare against, rules can directly judge whether the answer is correct and serve as the reward (verifiable rewards), in which case GRPO only needs the policy model and the reference model.
The objectives of the two architectures show their similarities and differences more clearly:

![722](assets/cme295-lecture-4-rl-with-llms/file-20261030203414367.png)

First, to unify notation: in the figure above, $q$ is the prompt and $o$ is the response generated by the model, corresponding to $x$ and $y$ in the policy gradient earlier; $q \sim P(Q)$ corresponds to sampling from the prompt dataset.
What the two share is the importance sampling ratio $\frac{\pi_\theta}{\pi_{\theta_{old}}}$ and clipping, i.e. the mechanisms PPO used above to "reuse the same batch of samples" and "limit how far each step goes"; GRPO keeps them in full, and both compute the ratio per token.
There are two differences:

- The first is where the KL penalty goes. GRPO writes it as an explicit term in the objective, $-\beta \mathbb{D}_{KL}[\pi_\theta \,\|\, \pi_{ref}]$; in PPO's objective there is no visible KL, because it is folded into the reward: each token position has that token's KL penalty subtracted, the reward model's score is added on the last token, and the combination is then handed to GAE to compute the advantage. PPO does this by treating "don't deviate from $\pi_{ref}$" as part of the reward given by the environment, so standard RL algorithms can be used without modifying the objective, and the per-token KL penalty also makes the reward, which originally existed only at the last step, denser, something the value model and GAE can both exploit. GRPO cannot do this, because its advantage normalizes the whole-response rewards within the group; mixing per-token KL into the reward would disrupt the meaning of the within-group comparison, so it puts the KL term directly in the loss and keeps the advantage computation simple.
- The second is how the advantage is estimated, which can be seen from the subscripts: GRPO's $\hat{A}_{i,t}$ has two subscripts, where $i$ indicates which of the $G$ responses generated for the same prompt this is, at the completion level, and $t$ indicates which token in that response, at the token level; PPO samples only one response at a time, so $A_t$ has only the token-level subscript. However, when there is only a final reward, GRPO's $\hat{A}_{i,t}$ actually does not depend on $t$: every token in the same response shares the same within-group normalized $\hat{A}_i$, and the subscript $t$ is purely formal; PPO's $A_t$, in contrast, is computed by the value model through GAE and differs for each token.
  This is the price GRPO pays for the efficiency of dropping the value model: it gives up token-level credit assignment. And because of the extra $i$ level, GRPO's objective has an outer $\frac{1}{G}\sum_{i=1}^{G}$, first averaging over tokens within each response and then averaging over the whole group of responses.

### Length bias: DAPO and Dr. GRPO

In GRPO's objective, $\frac{1}{|o_i|}$ averages over the number of tokens in the $i$-th response, the intent being to give responses of different lengths equal weight when summed, but it also introduces a length bias: within one response, the gradient weight each token gets is $\frac{\hat{A}_i}{|o_i|}$, which means the longer the response, the weaker the push on each token.
When $\hat{A}_i > 0$, each token of a short correct answer is reinforced more, so the model tends to write shorter correct answers; when $\hat{A}_i < 0$, each token of a long wrong answer is penalized less, so among wrong answers, the longer one is penalized more lightly, and the model therefore tends to lengthen its wrong answers. This can be seen in the figure below (response length keeps increasing during RL training; although part of this comes from longer reasoning genuinely helping get answers right, it is also mixed with the unnecessary lengthening of wrong answers caused by this bias):

![693](assets/cme295-lecture-4-rl-with-llms/file-20261030205457060.png)

To address this problem, two later approaches modify the $\frac{1}{|o_i|}$ term: 

- [DAPO](https://arxiv.org/abs/2503.14476): switches to a token-level average, pooling all tokens of the whole group of responses and dividing by the total token count $\sum_{i=1}^{G}|o_i|$, so that every token has the same weight regardless of the length of the response it belongs to.

  $$
  \frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}
  $$

  DAPO also modifies the clipping range, splitting the originally symmetric $[1-\epsilon, 1+\epsilon]$ into independent lower and upper bounds $[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$ and making $\epsilon_{\text{high}}$ larger than $\epsilon_{\text{low}}$ (called Clip-Higher), with the aim of encouraging diversity.
  The reason is that clipping limits the "ratio" of the probability: with the common $\epsilon = 0.2$, the new probability can be at most 1.2 times the old one. For a token with probability 0.9, $0.9 \times 1.2$ already exceeds 1, so it can in effect be pushed close to 1; but a token with probability only 0.01 can be raised to at most about $0.01 \times 1.2 = 0.012$ per round, barely moving.
  These low-probability tokens are often exactly where the model tries new solutions. If they can't grow, the model concentrates more and more on the few phrasings that were already high-probability, the responses within a group become all alike, and GRPO's within-group comparison loses its meaning as a result (when all answers are the same, the advantages are all 0).
  Raising the upper bound gives low-probability but well-performing tokens more room to grow, while keeping the lower bound unchanged prevents the model from pushing the probabilities of other tokens down too fast and too low.
- [Dr. GRPO](https://arxiv.org/abs/2503.20783): removes $\frac{1}{|o_i|}$ outright and divides by a fixed constant instead (for example, the maximum generation length); it also removes the division by the standard deviation in the advantage, because it likewise introduces a bias, over-weighting questions with a small reward standard deviation (questions that are too easy or too hard), a problem the paper calls bias linked to level of difficulty.

  $$
  \frac{1}{G}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}, \qquad \hat{A}_i = R(x, o_i) - \text{mean}(\{R(x,o_1), \dots, R(x,o_G)\})
  $$

## On-policy distillation

### The token-level credit GRPO still leaves unsolved

Looking back at the three challenges raised with REINFORCE, GRPO solves two of them: high variance gradients (using the group's average reward as the baseline and normalizing by the standard deviation), and no constraint on the magnitude of policy updates (keeping PPO's clipping and adding a KL penalty). But the remaining one, no explicit token-level credit assignment, is still unsolved: because the advantage is computed over the whole response, every token in the same response gets the same advantage, which has two consequences:

- In the short term, the signal is noisy: in a chain of reasoning that ends with a wrong answer, the correct earlier steps also get pushed down; in a chain of reasoning that gets it right, redundant or even wrong steps also get reinforced.
- In the long term, learning is slow: good steps can only be learned because they appear "on average" more often in correct responses, and many groups of samples must accumulate before this statistical difference emerges.

### Having a teacher score every token

Putting together the strengths and weaknesses of the methods discussed above, what we really want comes down to three things: first, on-policy training, learning on responses the model generates itself, which is the only way to learn how to recover from its own mistakes and avoid SFT's exposure bias; second, explicit credit assignment for every token, rather than one score shared by the whole response; third, no need to train any extra model, like PPO's value model or a reward model.
The approach that answers these three wishes is: let the model generate responses itself, compute a loss similar to next token prediction at every token position, and have an existing, stronger teacher model provide this per-token signal. This is on-policy distillation.
Concretely, the student model $\pi_\theta$ first generates a response $y \sim \pi_\theta(\cdot \mid x)$ itself, then the teacher $\pi_T$ does one forward pass over the same response, and at each position the two models' probability distributions over the next token are compared, with the reverse KL as the loss:

$$
\mathcal{L}(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\left[\sum_t D_{KL}\big(\pi_\theta(\cdot \mid x, y_{<t}) \,\|\, \pi_T(\cdot \mid x, y_{<t})\big)\right]
$$

There are two reasons for using the reverse KL $D_{KL}(\pi_\theta \,\|\, \pi_T)$ here instead of the forward KL $D_{KL}(\pi_T \,\|\, \pi_\theta)$:

- First, following the intuition of $D_{KL}(P \,\|\, Q)$ from Lecture 3, events happen according to $P$, and we measure our surprise with the beliefs of $Q$. In the reverse KL, "the world that actually happens" is the student's distribution, i.e. the response is generated by the student itself and then evaluated by the teacher, which is exactly on-policy; the forward KL is the reverse, where responses must be generated by the teacher, which amounts to going back to off-policy distillation that imitates the teacher's demonstrations.
- Second, the reverse KL is mode-seeking (the mode here is the statistical mode, i.e. a peak of the probability distribution; mode-seeking means the student tends to concentrate on a few of the teacher's peaks rather than trying to cover every possibility).
  Applying Lecture 3's definition of KL divergence to the next token at some position, and writing the probabilities the student and teacher give the $i$-th token as $s_i$ and $t_i$:

  $$
  \text{KL}(S ,|, T) = \sum_i s_i \log\left(\frac{s_i}{t_i}\right)
  $$

  If the teacher considers some token nearly impossible ($t_i \to 0$) but the student gives it probability ($s_i > 0$), $\log \frac{s_i}{t_i}$ goes to infinity and the penalty is extremely heavy; conversely, if the student gives no probability ($s_i \to 0$) to a token the teacher considers viable, the term is multiplied by $s_i$ in front, so there is almost no penalty.
  So the student focuses on the few phrasings the teacher is most confident about rather than trying to cover all of the teacher's possible phrasings, which is easier to learn well for a student with smaller capacity.

In actual computation, the reverse KL at each position can be estimated with the token the student actually sampled, i.e. $\log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_T(y_t \mid x, y_{<t})$: tokens the student is more confident about than the teacher get penalized, while tokens the teacher considers good but the student isn't confident enough about get encouraged.
In other words, it acts like a reward scored per token, satisfying all three wishes at once (on-policy, per-token credit, and no extra training), and the amount of information each response provides rises from about 1 bit in RL to something proportional to the number of tokens.

### Strengths and limits

In practice, on-policy distillation has three clear strengths:

* Strong results: the [Qwen3 technical report](https://arxiv.org/abs/2505.09388) reports that a model trained with on-policy distillation reached 74.4% on AIME'24, higher than the 67.6% of the one trained with RL.
* High compute efficiency: in the same experiment, it used only about 1,800 GPU hours, while RL used 17,920 GPU hours, roughly a tenth ([On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), Thinking Machines Lab, 2025), precisely because every token provides a signal, so learning is far faster than RL relying only on the final reward.
* No reward model needed: the teacher itself plays the role of per-token scorer, so there is no need to train a separate reward model, nor to rely on verifiable ground truth as RLVR does, which means it can also be used on tasks without a standard answer.

On-policy distillation has its limits too, however. First, it needs an existing, stronger teacher, and the student's ceiling is roughly the teacher's level; it is good at transferring existing capabilities to smaller or cheaper models, not at discovering new ones, which still requires RL. Second, since probability distributions are compared token by token, the teacher and student must share the same tokenizer, otherwise the tokens at the same position simply don't line up. Third, during training every response has to go through a forward pass of the teacher, and the larger the teacher, the higher this cost. Finally, if the student's generations differ too much from the teacher's way of reasoning, the teacher's scores on states it would never reach itself are unreliable, so a small amount of SFT is usually needed first to bring the student's distribution close to the teacher's before doing on-policy distillation.
Two further extensions can also be understood within this framework:

- Self-distillation replaces the teacher with the model itself, so it is no longer limited by "needing a stronger external teacher"; it commonly takes two forms. One is using an earlier checkpoint as the teacher: when the model learns new knowledge during mid-training or fine-tuning but forgets its original capabilities (for example, instruction following), its older self can be used to recover those capabilities ([On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)). The other is letting the same model act as the teacher but giving it a hint ([OPSD](https://arxiv.org/abs/2601.18734)): the teacher's context additionally contains the correct answer or a reference solution to the problem, while the student sees only the problem; the two share the same parameters, and during training the student generates a response itself, which is then scored token by token by "itself having seen the answer". It's like a student who gets a problem wrong and reviews it against the worked solution: what the model learns is to write, without the hint, the reasoning it could otherwise only write with the hint.
- Multi-teacher on-policy distillation uses several teachers at once ([MOPD](https://arxiv.org/abs/2606.30406)): first train experts separately for different domains, then route each of the student's prompts by domain to the corresponding teacher for scoring, integrating the capabilities of multiple experts into a single model.
