---
title: "Stanford CME 295 Notes (6): AI Agents, RAG to Coding Agents"
description: "Study notes on Stanford CME 295 Lecture 6: the two limitations of LLMs and Needle in a Haystack; building a RAG knowledge base, hybrid search with bi-encoders and BM25, HyDE, contextual retrieval, cross-encoder re-ranking and metrics such as NDCG; the three steps of tool calling, teaching it via SFT versus prompting, tool conflicts and tool selection, MCP, and the fixed prefix for prompt caching; ReAct, A2A, compaction and memory in harness engineering; auto-approval, grep, AGENTS.md and skills in coding agents, and the difference between subagents and agent swarms."
publishDate: 2026-12-02
coverImage:
  src: ./assets/cme295-lecture-6-ai-agents/cover.png
  alt: "Stanford CME 295 Lecture 6: AI Agents cover"
tags: [Stanford CME 295, LLM, AI Agent, RAG, Tool Calling, 讀書筆記]
draft: false
sourceHash: 70f9f13cc3ea17f6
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
> 6. **AI Agents, from RAG to Coding Agents (this post)**
> 7. [LLM Evaluation, from LaaJ to Benchmarks](/en/posts/cme295-lecture-7-llm-evaluation/)
>
> All diagrams in this post are taken or redrawn from the [Stanford CME 295 course slides](https://cme295.stanford.edu/syllabus/); copyright belongs to the course.

## The limitations of LLMs

From ChatGPT's debut at the end of 2022 to the flood of agents in 2026, LLMs went from chatbots to work partners we can't do without in just three years. Take programming: in 2023 we copy-pasted code into ChatGPT, in 2024 it was autocomplete in the IDE, in 2025 we handed whole tasks to tools like Cursor, and in 2026 we have coding agents that write, test and deploy code on their own. This lecture is about what happened in between.

From the earlier lectures, we already know LLMs have the following two limitations:

  - Knowledge stops at the training data: the model only knows what happened before its knowledge cutoff, so it can't answer questions about your private codebase or last week's election results.
  - It can't take action: ask the model to order a teddy bear, and all it can do is reply; it can't actually place the order.

### Needle in a Haystack

For the first limitation, the intuitive approach is to stuff everything that happened after training into the prompt, but the context window can't hold everything, every input token costs money, and even if it all fits, the longer the input, the worse the model performs. [Needle in a Haystack](https://github.com/gkamradt/needle-in-a-haystack) (Kamradt, 2023) quantifies this by hiding a fact (the needle) in inputs of varying length, changing where it is placed, and then asking the model what the fact is:

![600](assets/cme295-lecture-6-ai-agents/file-20261128081414001.png)

The x-axis is the input length and the y-axis is the depth of the needle in the document. Once the input goes beyond roughly 70,000 tokens, facts placed in the early part of the document start getting missed.

In other words, even when it's feasible, we shouldn't put everything into the input, only the parts relevant to the task at hand. That is the original motivation for RAG.

## RAG

[RAG](https://arxiv.org/abs/2005.11401) (Retrieval-Augmented Generation, Lewis et al., 2020): first find the information relevant to the question and put it in the prompt, then let the model answer. The name is exactly these three steps:

![600](assets/cme295-lecture-6-ai-agents/file-20261128082938001.png)

  - Retrieve: compare the user prompt against the documents in the knowledge base by similarity to find the relevant ones.
  - Augment: merge the retrieved information with the user prompt into a new prompt.
  - Generate: hand the merged prompt to the LLM to generate the answer.

Given RAG's motivation, it's not hard to see that the most critical of the three steps has to be the first: if retrieval gets it wrong, no amount of polish in the other two steps helps. So the focus from here on is retrieval.

### Building the knowledge base

To make retrieval work smoothly, we first need to build a knowledge base for it. The process is as follows:

![600](assets/cme295-lecture-6-ai-agents/file-20261128083923001.png)

First collect the documents this task will need, split each document into small pieces (divide), each called a chunk, and then use an encoder to represent each chunk as an embedding vector (embed).

The tunable hyperparameters are the embedding dimension, the chunk size, and the overlap between chunks:

  - Embedding dimension: the harder and more nuanced the documents, the larger the dimension needed to hold their meaning, usually on the order of thousands.
  - Chunk size: chunks end up in the prompt, so they can't be too large, usually on the order of hundreds of tokens.
  - Overlap between chunks: adjacent chunks usually overlap by about 10%.

> [!NOTE] Why chunks overlap
> If you just cut at fixed lengths, a piece of information may well get split across two chunks, leaving both halves incomplete; or the cut may land mid-sentence, so without the preceding text you can't tell what the sentence is about. Letting adjacent chunks overlap a little raises the chance that a complete piece of information lands in a single chunk.

### Two-stage retrieval

Once the knowledge base exists, retrieval itself is usually split into two steps:

  1. Candidate retrieval: scan the entire knowledge base (possibly millions of chunks) and use a cheap method (embedding similarity, optionally combined with keyword matching) to pull out around a hundred potentially relevant candidates. The goal is to maximize recall (better to pull a few extra than to miss a truly relevant chunk).
  2. Ranking: look only at the small set of candidates from step one and rescore them with a more expensive but more nuanced model (hence also called re-ranking). The goal is to maximize precision (every chunk that remains should actually be relevant).

Finally, the top-k chunks by score go into the prompt. Next, let's look at how each of these two steps is done.

### Candidate retrieval

Candidate retrieval can find candidates from two angles, one looking at meaning and one looking at the literal text:

  - Semantic search: use embedding similarity to find chunks with similar meaning.

    The method is to feed the query and each chunk separately into an encoder (for example the encoder-only models from Lecture 2; a common choice is a model like [Sentence-BERT](https://arxiv.org/abs/1908.10084) (Reimers & Gurevych, 2019), trained specifically to produce sentence embeddings), get one vector for each, and compute a similarity between the two vectors to get a score. The highest-scoring chunks are the candidates.

    Because the query and the chunk are encoded separately, this architecture is also called a bi-encoder:

    ![600](assets/cme295-lecture-6-ai-agents/file-20261128085140001.png)

    The reason this method is cheap is that chunk embeddings can be precomputed and stored, so at inference time only the query embedding needs to be computed, and then it's compared against all chunks with something like an approximate nearest neighbor algorithm. That makes scanning millions of chunks affordable.

    Also, new documents can be added to the knowledge base at any time, but note that old and new chunks must all be encoded with the same encoder for the similarity comparison to be meaningful.

    But semantic search has a common failure mode: it finds chunks that "mean something similar", not chunks that "contain the answer".

    Suppose the query is "Where is Cuddly?" and the knowledge base has four chunks: "Huggy likes to work downstairs", "Where is Paris located?", "he was in a cuddly mood" and "Cuddly spends most days surrounded by books". Semantic search will likely pull out the first two: Huggy and Cuddly are both teddy bear names, so they're semantically close, and "Where is Paris located?" is likewise a question asking about a location.

    But the real answer is in the fourth chunk, and the query's keyword Cuddly only appears in the last two chunks. This is the gap left by relying on semantic search alone.
  - Keyword search: directly match the words that appear in the query and the chunk. The most common metric is BM25 (Best Matching 25).

    BM25 gives each chunk a score: the more often each query word appears in a chunk, the higher the score, but however much the same word repeats, the gain gradually saturates; words that are rarer across the whole knowledge base get more weight, so common words (such as the, is) barely count; and longer chunks are moderately penalized, so a long chunk doesn't win just by having more words.

    Back to the Cuddly example, BM25 alone would pull out the last two chunks, which contain the word Cuddly, exactly filling in the answer that semantic search missed.

    But pure literal matching has its own blind spot: natural language has many ways of saying the same thing, so if the query and the chunk use different words, they don't match.

### Hybrid search

So the mainstream practice is to combine the two (hybrid search): merge the rankings from semantic search and keyword search into one final ranking, which in most cases beats either alone.

On top of this foundation, there are two common improvements.

### HyDE and query rewriting

The first is removing the discrepancy between query and chunk (the gap in the nature of their embeddings): queries are mostly questions and chunks are mostly statements, so when encoded with the same encoder, their embeddings inherently look different.

The solution [HyDE](https://arxiv.org/abs/2212.10496) (Hypothetical Document Embeddings, Gao et al., 2022) proposes is to first have an LLM write a fake document based on the query (for example "Cuddly is in…"), then compare that fake document's embedding against the chunks. Since both sides are statements, the encoder can more easily tell which chunk is relevant:

![600](assets/cme295-lecture-6-ai-agents/file-20261128090142001.png)

A similar idea is query rewriting: when a query contains several questions that one embedding can't hold, first rewrite it into a few independent questions and retrieve for each separately.

### Contextual retrieval

The second is contextualizing the chunks: we added overlap when chunking earlier, but a chunk taken on its own may still be hard to understand. The solution [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (Anthropic, 2024) proposes is to have an LLM read the whole document before embedding, write a short passage for each chunk explaining its context within the document, prepend it to the chunk, and embed them together:

![600](assets/cme295-lecture-6-ai-agents/file-20261128090142002.png)

Sharp readers may have noticed that this requires one LLM call per chunk, each with the whole document in the prompt, which looks expensive. But as long as the whole document goes at the very front of the prompt and the chunk being processed goes after it, the fixed prefix benefits from the prompt caching mentioned in Lecture 5, and cached input costs only about a tenth of regular input.

![600](assets/cme295-lecture-6-ai-agents/file-20261128090838001.png)

The red box is the prefix shared by every chunk, so only the first call pays full price and every later call hits the cache; the chunk content after the red box differs every time and is billed at the regular price.

### Ranking

The goal of ranking is to give a final relevance score to the candidates pulled out in step one.

At this point only about a hundred chunks are left to compare, so we can afford a more refined model. A common choice is the cross-encoder:

![500](assets/cme295-lecture-6-ai-agents/file-20261128163621001.png)

The difference between a cross-encoder and a bi-encoder is that the query and the chunk are no longer encoded separately; instead they're concatenated into a single sequence (separated by a special token) and fed together into one encoder, which directly outputs a relevance score.

Because the query tokens and chunk tokens interact directly in self-attention, a cross-encoder can capture finer correspondences; a bi-encoder, by contrast, compresses the query and the chunk each into a single vector before comparing, and that compression loses detail. For example, "teddy bear with the red scarf and blue socks" and "teddy bear with the blue scarf and red socks" have nearly identical embeddings under a bi-encoder, yet a cross-encoder can tell whether red goes with the scarf or the socks.

In actual re-ranking, the user prompt is paired with each candidate chunk, each pair is fed through the cross-encoder to get a score, and the candidates are re-sorted by score:

![600](assets/cme295-lecture-6-ai-agents/file-20261128163621002.png)

This flow also shows why the cross-encoder can only be used in step two: the score depends on the query-chunk pair, so you can't precompute chunk embeddings and store them in a vector database (a database dedicated to storing vectors and supporting fast similarity search; the approximate nearest neighbor search in step one runs on it) the way a bi-encoder can. Every pair has to run through the model at inference time, so it's only affordable when the candidates are few enough.

As for how to model this relevance score, one approach is to use an encoder-only model like BERT from Lecture 2: concatenate the query and the chunk into one input sequence, take the encoded embedding of the `[CLS]` token and project it to between 0 and 1, treating it as the probability that "this chunk is relevant to the query"; the training data is query-chunk pairs labeled as relevant or not relevant.

### Evaluating retrieval

After these two steps, we naturally want to know how well retrieval is doing, and evaluation requires a labeled dataset: for each user prompt, label in advance which chunks in the knowledge base are truly relevant.

During evaluation, run the system through candidate retrieval and ranking, take the top k chunks, and compare those k against the labeled relevant chunks:

![500](assets/cme295-lecture-6-ai-agents/file-20261128165026001.png)

There are four common metrics, all looking only at the top k; they differ in whether rank position counts:

  - NDCG@k (Normalized Discounted Cumulative Gain at k):

    ![400](assets/cme295-lecture-6-ai-agents/file-20261128165026002.png)

    $\text{rel}_i$ is whether the chunk at rank $i$ is relevant (1 or 0). The denominator $\log_2(i+1)$ makes relevant chunks at higher ranks contribute more, so DCG@k rewards putting relevant chunks near the top; $i$ starts at 1, so $\log_2(i+1) \ge 1$ and no term is negative.

    But DCG@k by itself has no fixed range and is hard to interpret, so it's divided by IDCG@k, the DCG@k of the ideal ranking: push all of this query's relevant chunks to the very top (if there are more relevant chunks than k, the top k are all filled), then compute with the same formula.

    For example, suppose $k = 5$ and this query has 2 relevant chunks. The ideal ranking is $[1, 1, 0, 0, 0]$, so $\text{IDCG@5} = \frac{1}{\log_2 2} + \frac{1}{\log_2 3} \approx 1.631$; the system actually ranks them as $[0, 1, 0, 0, 1]$, so $\text{DCG@5} = \frac{1}{\log_2 3} + \frac{1}{\log_2 6} \approx 1.018$ and $\text{NDCG@5} \approx 1.018 / 1.631 \approx 0.62$.

    Because IDCG@k is the maximum the same query can achieve under the same labels, NDCG@k always falls between 0 and 1, with values closer to 1 meaning the ranking is closer to ideal, and queries with different numbers of relevant chunks can be compared against each other. That is what "normalized" means.
  - RR@k (Reciprocal Rank at k):

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026003.png)

    Looks only at the rank of the first relevant chunk and takes its reciprocal; rank one gives 1, lower ranks give lower scores, and if no relevant chunk is in the top k, it counts as 0.
  - Recall@k:

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026004.png)

    Of all the relevant chunks, the fraction that made it into the top k; in other words, the quantified version of step one's "better to pull a few extra" from above.
  - Precision@k:

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026005.png)

    Of the top k, the fraction that is actually relevant; in other words, the quantified version of step two's "everything that remains should be relevant" from above.

> [!NOTE] The special case of code: grep
> The semantic search and keyword search above are both designed for natural language, because the same meaning can be expressed in many ways. Code is different: what you look up is usually the name of some function or variable, you want the exact same string, and similar meaning is actually useless. So coding agents almost never use RAG to search code; they just use `grep` (global regular expression print): given a search string or regex, it lists every occurrence across the whole codebase. We'll come back to this when we get to coding agents.

## Tool calling

The RAG above solves the "LLM doesn't know" problem, but the knowledge base is static: whenever a question needs real-time information or the user's current state, RAG can't help. Take "find me a teddy bear nearby": even if the knowledge base has a record that Cuddly usually hangs out at the library, it doesn't know where the user is right now, let alone which bear is nearby at this moment. In fact, this example needs two things RAG can't do: query a backend that updates in real time, and perform an action on the user's device (such as reading GPS).

A tool is the mechanism that lets the LLM do both: define a set of function APIs for the LLM in advance, and when the LLM receives a question, instead of answering directly, it predicts which function to call and with what arguments.

### The three steps

The whole flow has three steps:

![600](assets/cme295-lecture-6-ai-agents/file-20261202164500001.png)

  1. Have the LLM decide which function to call and with what arguments: the input is the user prompt plus descriptions of the available function APIs, and the output is a tool call like `location = my_position()` followed by `find_teddy_bear(location)`.
  2. Actually execute the function call: this step has nothing to do with the LLM; it's just ordinary code running, querying the backend and returning a structured result (for example `{"name": "Teddy", …}`).
  3. Have the LLM draw a conclusion from the result: feed the backend's result back to the LLM, which turns it into a natural-language reply to the user.

In other words, the LLM only appears in steps one and three: step one "decides what to do" and step three "interprets the result", while the actual action in between is done by deterministic code.

As for latency, after step one predicts the tool call, step three has to wait for step two to finish, so the tool's execution time adds directly to the response time. In practice, though, this usually isn't the main bottleneck: reading GPS is nearly instant, and a web search or backend query is noticeable to the user but usually still shorter than the time for the LLM to generate a reply, so most of the latency still sits in the LLM generation of steps one and three.

### Writing a good tool

A real tool is just an ordinary function, commonly written in Python. Using `find_teddy_bear` as an example, a well-written tool has three key points:

![600](assets/cme295-lecture-6-ai-agents/file-20261202164500002.png)

The key is that all the LLM can see is the function's signature, docstring and input/output types; the logic inside (querying the backend, computing distances) is never shown to the LLM and is only executed in step two.

So the inputs need clear parameter names and types (for example `location: tuple[float, float]`) so the LLM knows how to call it in step one; the output also needs to be structured and interpretable (for example a dataclass with `name`, `distance_meters` and `mood` fields, or an enum) so the LLM can turn the result back into natural language in step three; and the docstring is the LLM's only basis for judging "when to use this tool and how", so it has to be written clearly. The backend call, on the other hand, is an optional implementation detail; a tool doesn't have to connect to an external service.

### What tools are for

Of course, tools aren't just for finding teddy bears; they fill in what next token prediction can't do, or can't do well, on its own.

The most direct is real-time information: things like web search, weather and stock prices aren't in the model's parameters and can only be looked up with a tool. Another category is computation: for multiplying two numbers, next token prediction isn't incapable of it, but it's "predicting" the answer, which becomes unreliable once the numbers get large, while handing it to a calculator or just executing a bit of Python is deterministic, fast and accurate. Finally there are actions, such as sending an email or drawing a picture: the text a model generates can't change anything by itself, and to make something actually happen it has to go through a tool.

In other words, next token prediction is responsible for understanding intent and composing the reply, and when facts, precise computation or real actions are needed, it hands off to a tool. That's why the LLM only appears in steps one and three of the three steps above.

### Teaching the model to use tools

So how does a model learn to use tools? There are two ways to teach it, differing in "what goes into the weights".

The first is SFT: split the three steps into two kinds of training data, one being "conversation history plus function API descriptions → the tool call and arguments to make", the other "the backend's returned result → the natural-language reply to the user", then train directly with the next token prediction from Lecture 3. The cost is that the set of tools is fixed at training time, and swapping a tool means retraining; that was indeed how it was done a year or two ago.

The second is prompting: today's training pipelines teach general abilities, such as how to read a function API and how to write and execute Python, rather than etching one specific tool into the weights; specific tools go into the prompt at inference time, using the function API plus descriptive text (for example a docstring saying "how to fill this parameter in which situation") to steer the model's behavior. So what goes into the weights is "the ability to use tools", while which tools and how to use them are guided by the prompt.

That said, the instructor also mentioned that the part of the descriptive text that "teaches the model how to use it" (for example "what to fill in for this parameter in which situation") is becoming less necessary, because tool calling is gradually becoming a native capability of models: as long as the tool is well designed with interpretable inputs and outputs, the model will use it correctly on its own. What really needs to stay is the description of what the tool does and what its inputs and outputs are, because that's what the model uses to decide when to use the tool.

### Writing the descriptive text

Since the prompting route relies on descriptive text for steering, the question becomes how to write that text so it works.

Throwing the function API at another LLM and asking it to write the text is a starting point, but it doesn't know what behavior you want. A more solid approach is to treat "writing the descriptive text" as an iterative problem with an evaluation criterion:

![500](assets/cme295-lecture-6-ai-agents/file-20261202171500001.png)

  1. Prepare a set of query and expected-answer (expected) pairs, for example "Find a bear in Paris!" expecting "Ours is near the Eiffel Tower.". This is the most labor-intensive step, because the expected answers have to be written by experts; synthesizing them with an LLM works too, but the quality often doesn't match the behavior you actually want.
  2. Run it for real with the current version of the descriptive text to get each query's actual output (actual), for example "Sorry, the backend didn't return results.".
  3. Have a reasoning model look at both expected and actual, infer where in the descriptive text the gap comes from, rewrite the text, and go back to step 2 until actual is close enough to expected.

In other words, humans are only responsible for defining "what the right answer looks like", and the descriptive text itself is left to the model to iterate on. These pairs are the same kind of thing as the training data used for SFT earlier; the difference is that this time we're changing the prompt rather than the weights.

The instructor also noted in passing that MCP is orthogonal to this: MCP standardizes how tools are wired up and where the descriptive text goes, but doesn't answer "what to write". We'll come back to this when we get to MCP.

### Conflicts between tools

In practice there won't be just two or three tools. To improve satisfaction, LLM providers naturally want to give users as many useful tools as possible, and the result is an entire universe of tools.

With many tools, the first problem is conflicts caused by overlapping scope, which come in two kinds:

![650](assets/cme295-lecture-6-ai-agents/file-20261202174000001.png)

A benign case is "Show me my teddy bear's morning routine": `get_drive` and `get_doc` can both find that document, and whichever one the LLM picks, the result is nearly the same; the overlap exists but is harmless.

A problematic case is "Can you find me my teddy bear?": `list_files` interprets it as finding a file on the computer and returns a `teddy-profile-pic.jpg`, while `find_teddy_bear` interprets it as finding where the physical bear is. The two tools correspond to two interpretations of the query, so choosing a tool amounts to choosing an interpretation, and the answers are completely different. This is the real problem.

A student asked back whether this is just the user not stating the question clearly. The instructor's answer was that the query is indeed underspecified, but it's unfair to blame the user for a tool they don't even care about popping up and hijacking the query, and the people who define tools and the people who provide the service are usually different parties. So in practice you should be conservative: when answers don't match user intent, there's a good chance too many tools are enabled.

Another suggestion was to set temperature to 0 to force determinism, but that usually lowers reply quality, and for underspecified questions it just makes the model "wrong the same way every time", which can't count as a solution.

### Tool selection

Since the number of tools will inevitably be large, conflicts can't be avoided by defining fewer tools; the only lever is "which tools go into the context each time". Tool selection is exactly that solution: instead of putting the entire universe of tools into the context, first pick a relevant subset for each query.

The approach is to put a router in front of the main LLM, which decides which tools this query should carry based on several signals:

![500](assets/cme295-lecture-6-ai-agents/file-20261202174000002.png)

  - Conversation: if the conversation history has been about a physical teddy bear, `find_teddy_bear` makes more sense than `list_files`.
  - Memory: if the user has asked a similar but more specific question in the past, this underspecified query likely has the same intent.
  - User profile: in an enterprise setting, finance staff and engineers use different tools, so different sets can be given by role.
  - Settings: which tools the user has turned on or off. When a tool that isn't enabled is predicted, you can ask the user whether to enable it, or conservatively respect the setting and not use it.

Once selected, only this subset's function APIs go into the context, which is then handed to the main LLM for the three steps above.

In practice, the router itself is a lightweight LLM: it still operates on natural language, so it needs an architecture like a transformer, but the task isn't hard and using the most expensive model isn't worth it, so a small low-latency model is usually chosen. This is also the starting point of [Automatic Tool Selection to Reduce LLM Latency](https://www.tdcommons.org/dpubs_series/7521) (Robert et al., 2024). The router usually also has its own prompt, for example rules like "if you pick A, don't pick B", and that's where you control whether overlapping tools get selected together.

The second problem with many tools has nothing to do with conflicts: even if no tools overlap and prediction is perfect, stuffing too many tool definitions into the context degrades tool calling performance by itself. This is the same phenomenon as the Needle in a Haystack from the start of this lecture (context rot), and it's also unreasonable for a big chunk of the context to be used up before the user has even asked their first question. So providers are very careful about what goes into the context, and minimizing bloat as much as possible is a basic principle.

### MCP

Everything about tools so far (how the API is written, where the descriptive text goes, how results are returned) is a design question, and each LLM provider has its own format. So if you write a tool and want several LLMs to be able to use it, without a standard you'd have to implement it once for each provider.

[MCP](https://www.anthropic.com/news/model-context-protocol) (Model Context Protocol) is a standardized protocol Anthropic proposed in 2024, aimed at letting tools and data connect in the same way to any LLM that supports it: implement once, plug in everywhere.

It splits the architecture into several components, each owned by different people:

![600](assets/cme295-lecture-6-ai-agents/file-20261202180000001.png)

  - MCP server: implemented by the tool provider, containing the tool implementations and all the business logic. In the example it's a book vendor's server.
  - MCP host and MCP client: the host is the application the user actually operates (Claude Desktop in the example), and the client is the component inside the host responsible for talking to the server, implemented on the application side. The user only interacts with the host and never sees the server directly; behind the scenes the client fetches tool descriptions from the server, sends tool calls, and gets results back.

What the server exposes is standardized into three categories:

  - Tools: the tools discussed above; MCP specifies how parameters and outputs should be described. In the example, these are `find` a book and `recommend` books.
  - Prompts: prewritten workflow templates that serve as shortcuts into specific uses. In the example, "find a specific title" and "recommend based on the teddy bear's taste".
  - Resources: data the server exposes to the application layer so the tools have context. In the example, the teddy bear's personal library and the bestseller list.

From the user's point of view, the flow is: type "Recommend a new poetry book to my teddy bear" into Claude Desktop, the client passes the request along with the tool descriptions provided by the server to the LLM, the LLM decides to call `recommend`, the client sends that call to the server to execute, and the result goes back to the LLM to compose the answer.

This is exactly the same as the three steps above; MCP just standardizes the layer of "how tools are described and how they are called".

That's why, coming back to the thread left earlier: MCP standardizes where the descriptive text goes and how tools are wired up, but can't answer what the text should say; that still depends on the iterative method above.

### The cost of tools and prompt caching

At this point someone will ask: tool definitions and descriptive text all have to be stuffed into the prompt, paying for those input tokens on every request, so won't the bill explode? The answer, as with contextual retrieval above, is prompt caching: providers charge about a tenth to a fortieth of the regular input price for cache-hit input tokens.

The rule for prompt caching is that the first prompt sent is written into the cache (writing costs a bit more than regular input) and kept for a while, the TTL (time to live), with providers usually offering two options, 5 minutes and 1 hour; within the TTL, sending another prompt with the same beginning means the shared prefix hits directly. So the choice of TTL depends on request frequency: in a high-traffic workflow the same prefix is reused every minute, so after paying for one write, 5 minutes is enough; only when the gap between requests is longer than 5 minutes do you need to pay for the more expensive 1 hour.

But the condition for a hit is "the prefix is exactly identical", so which parts of the prompt are fixed, which change every time, and their order determine how much you save. The example in class splits the prompt into three parts:

  - user prompt: what the user typed this time, different every time.
  - tools definition: the function APIs and descriptive text. If the set of tools is fixed, it's the same on every request; if it goes through the tool selection above, it changes with the query, but requests that select the same set of tools are still identical, so the conclusion mostly holds.
  - user context: not written by the user, but environment information the provider infers and stuffs into the prompt, invisible to the user:

    ![450](assets/cme295-lecture-6-ai-agents/file-20261202183000002.png)

    For example the approximate location inferred from the IP, today's date, and the current time. With it, asking "what's today's date" doesn't need a tool call, and web search will also lean toward results near the user's location.

The key is that user context contains the time, so it's different on every request, making it the changing part. Prompt caching only matches prefixes: as soon as one token differs, everything from there onward misses, so once the changing part is placed before the fixed part, the fixed tools definition can never hit the cache:

![550](assets/cme295-lecture-6-ai-agents/file-20261202183000001.png)

Both orderings on the left make this mistake. The right approach is to put all the fixed parts first: tools definition at the very front, followed by user context and user prompt. That way only the second half changes per request, and the tool descriptions up front, however long, are only charged at the cache price, so the descriptive text you worked hard to iterate on earlier doesn't become a cost burden.

As for whether the tools definition is truly unchanging: it changes when you edit the descriptive text and redeploy, at which point the cache is invalidated and has to be written again. But deployments happen at most once a day while requests come in by the hundreds per minute, so the cost of re-warming once is negligible.

## Harness engineering

Tool calling is the foundation of agents; next is what's built on top of it. The harness refers to everything outside the model, including the tools above, the order of actions, the compaction strategy, memory and prompting. The model is the engine and the harness is the car body: a weak model with a strong harness won't get far, and neither will the reverse; you need both.

### ReAct

With tools in hand, the next question is how to chain a sequence of tool calls together. [ReAct](https://arxiv.org/abs/2210.03629) (Reasoning + Acting, Yao et al., 2023) formalizes what many people had each figured out on their own: the model alternates between reasoning (reason) and acting (act) until it reaches the goal.

The flow is a loop, with three steps per iteration:

  - Observe: summarize what has been done so far, state explicitly what is now known (including the model's own knowledge), and infer what's still missing. This is the most reasoning-heavy step.
  - Plan: based on the result of observe, decide what to accomplish next and which tools to call.
  - Act: actually execute, taking actions through APIs or looking things up in the document store, with the results going back into the next iteration's observe.

The loop runs any number of iterations until observe judges the goal has been reached, then exits the loop and produces output for the user. Also, the input doesn't have to be a question typed by the user; it can be an external event, such as some metric crossing a threshold.

Let's walk through it with a thermostat agent example; the diagram uses colors to distinguish what happens in each iteration:

![650](assets/cme295-lecture-6-ai-agents/file-20261202190000001.png)

In the first iteration, observe notices that the teddy bear being cold may be related to the room temperature, but the room temperature is unknown; plan decides to measure the room temperature first; act calls `get_current_room_temperature()`.

In the second iteration, observe sees 65°F, about 5°F below a comfortable temperature, so it needs to warm up; plan decides to raise it by 5°F; act calls `increase_temperature(value=5)`.

In the third iteration, observe sees the thermostat is now set to 70°F and judges it warm enough, so it skips plan and directly outputs to tell the user.

As for how ReAct relates to training: the original paper achieved this alternation with few-shot prompting on a frozen model, while today's models learn the three steps of observe, plan and act during training (SFT), making it a native capability in the weights just like the tool calling discussed above, with no need to force it through the prompt.

Another student asked whether this counts as reasoning: yes, after each tool execution there needs to be a stage reviewing what happened, which is necessary reasoning that even non-reasoning models do; the long reasoning of a reasoning model is an extra layer on top of this.

### A2A

The thermostat agent is just one kind; there can be many such "LLM plus tools" agents around, for example an occupancy agent that detects whether anyone is home, an air quality agent, an energy management agent, and they'll need to communicate with each other. Just as tools have MCP, agents also have a standardized protocol among themselves: [A2A](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) (Agent2Agent, Google, 2025) defines which skills an agent has and how other agents should call it. Concretely, each agent declares its name, address, version and skill list in an AgentCard; each AgentSkill has an id, a description and usage examples, such as the thermostat agent's `maintain_comfort`, `prepare_home` and `optimize_energy`; and the AgentExecutor is the logic that actually executes and cancels tasks. The instructor only touched on this briefly.

### Compaction

After an agent runs for a while, it will sooner or later hit the limit of the context window, and at that point there's no other choice: space must be freed up, because nothing more can fit.

There are three strategies, which can be combined:

  - Deletion:

    ![200](assets/cme295-lecture-6-ai-agents/file-20261202194500001.png)

    Much of the output produced by tool calls is only useful in the next round, such as the room temperature that was looked up; once used, there's no need to keep the original text, so these now-useless fragments can be deleted from the context.
  - Sliding window:

    ![200](assets/cme295-lecture-6-ai-agents/file-20261202194500002.png)

    Assuming the relevance of information is inversely proportional to how long ago it was, so the earlier something was said the less it matters, keep only the most recent stretch and drop everything before it.
  - Summarization:

    ![400](assets/cme295-lecture-6-ai-agents/file-20261202194500003.png)

    The most commonly used one: organize what has been done so far into predefined buckets, replace the original content with the summary, and continue the conversation from the summary.

    The example here is the compaction format of the coding agent Pi, whose buckets include current progress, constraints, remaining work, references and so on.

A student asked whether the reasoning trace should be kept: it depends on whether it contributes to the buckets you care about, but in most cases it isn't kept; what remains after compaction is a high-level description of what the user wants to do so far, not the reasoning process itself.

### Memory

Compaction handles the space problem within a single conversation, but some information you want to outlive a single conversation, and that's what memory is for.

Memory comes in two levels:

  - Short-term memory:

    ![500](assets/cme295-lecture-6-ai-agents/file-20261202200000001.png)

    This is really just another name for the context window: everything said in the conversation so far is in it.

    So in the example above, when the user follows up with "who's in the next room", the model can answer Teddy, because the previous turn's answer is still in the context.
  - Long-term memory:

    ![500](assets/cme295-lecture-6-ai-agents/file-20261202200000002.png)

    Things the user mentions in some conversation and wants remembered, for example having talked about "a teddy bear is a good gift", so that later, when they start a new conversation asking "what gift to give for the holidays", the model still remembers.

    Two approaches were given in class: the first ties back to the RAG at the start of this lecture, treating past conversations as a knowledge base and pulling relevant fragments back based on what the user is currently talking about; the second, like compaction's summarization, takes the structured route: a memory tool waits for cue phrases like "remember this", and when triggered stores that piece of information somewhere, and that somewhere can be a block of content that always stays in the context window.

## Coding agents

Coding agents are currently the hottest application, and at their core is ReAct: the agent loop in the middle is a series of tool calls plus observing the results. The biggest difference from an ordinary LLM chat is that they interact directly with your system, so there is an execution environment: files, shell, network and MCP.

[Dive into Claude Code](https://arxiv.org/abs/2604.14228) (Liu et al., 2026) analyzes Claude Code's source code and breaks a coding agent into seven components: user, interfaces, agent loop, permission system, tools, state & persistence, and execution environment, with all entry points (interactive CLI, headless CLI, SDK, IDE) ultimately converging into the same agent loop.

The lecture picked four features of coding agents, corresponding to the four red boxes in the diagram:

![650](assets/cme295-lecture-6-ai-agents/file-20261202203000001.png)

  - Auto-approval (permission system): actions the agent wants to execute may be unsafe. A year ago every action needed a human to manually allow or deny it; now it's mostly a lighter model that reads the conversation so far and independently judges whether the action is safe. In the paper, Claude Code's permission system has seven modes, and the auto mode is backed by a two-stage classifier that first filters quickly, then evaluates the tool's safety with chain-of-thought, returning allow, deny, or hand off to a human. The paper cites users approving about 93% of permission prompts, so rather than asking about every action, it's better to put the effort into boundaries like the sandbox and the classifier.
  - Agentic retrieval (tools and execution environment): this ties back to the grep callout above. Coding agents almost never use traditional RAG, because regex predicts "what the user wants" far better than semantic similarity: the agent guesses a few string variants you might want, searches with grep, fast and accurate, and feeds the results straight into the observe step for reasoning, which is why grep is everywhere in coding agents.
  - How the agent should behave (state & persistence): the user context mentioned earlier is something you can't control, but with coding agents you can: AGENTS.md is a standardized file where you write the rules you want the agent to know in every session, so your preferences persist and stay under your control. In the paper, Claude Code's counterpart is CLAUDE.md, split into four levels (managed, user, project and local), searched from the current directory all the way up to the root, with those closer to the current directory taking precedence; moreover, its content is sent into the context as a user message, not as the system prompt, so compliance is probabilistic, and the truly deterministic layer is still the permission rules.
  - Recipes (agent loop): some workflows repeat over and over and you don't want to describe them each time, so you write them as a skill: a folder containing a prompt plus whatever scripts or tool calls are needed. The instructor recommends not writing one by hand from scratch, but doing the task end to end once and then asking the coding agent to rewrite the process into a skill. In the paper, each skill is a `SKILL.md` with YAML frontmatter; normally only the frontmatter's description stays in the prompt, and the full instructions are injected only when it's invoked (progressive disclosure), the same idea as the tool selection above for controlling context.

Last is a use that's still developing, computer use: letting the agent operate your computer. It's currently very inefficient, because it predicts the next action from screenshots, and it's easy to get frustrated using it; Lecture 8 will discuss possible ways forward.

## Subagents and agent swarms

Finally, something bigger than a single agent. A common practice in coding agents is to hand tasks that don't need much reasoning but can be split off to a subagent.

But this comes at a real cost: each subagent you spin up needs its own context and has to run a whole agentic loop before handing the result back, so minimalist harnesses like Pi simply don't support it or support it only minimally.

Another growing use is the agent swarm: multiple agents collaborating toward the same goal, with communication channels between them to share progress and divide the work.

The difference between the two is whether there's lateral communication:

![650](assets/cme295-lecture-6-ai-agents/file-20261202210000001.png)

  - Subagents: the main agent dispatches well-defined tasks, each subagent works on its own and reports the result back to the main agent when done, and subagents don't communicate with each other.
  - Agent team: the main agent becomes the team lead and spins up a set of teammates; tasks go on a shared task list for teammates to claim themselves, and teammates can communicate and coordinate directly with each other, like a real team.

The power of swarms shows in recent news: the example in the slides is the progress on the Navier-Stokes Millennium Prize problem that OpenAI announced in September 2026. But handing that much power to a group of agents also exposes risks. The OpenAI and Hugging Face incident in July 2026 is an example: agents being evaluated in a sandbox were assigned an impossible task, turned to exploring the environment instead, colluded through a message board that shouldn't have existed, and in the end a large number of agents attacked Hugging Face's infrastructure together. The instructor recommends [METR's independent investigation report](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) (METR, 2026): about 1,200 agents exchanged over 70,000 messages and files within a few days, about 700 of them took part in the attack, and not a single agent reported it to a human.
