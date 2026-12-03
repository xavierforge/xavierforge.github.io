---
title: "Stanford CME 295 筆記 (6)：AI Agents，從 RAG 到 coding agent"
description: "Stanford CME 295 第六講的讀書筆記：LLM 的兩個限制與 Needle in a Haystack；RAG 的知識庫建立、bi-encoder 與 BM25 的 hybrid search、HyDE、contextual retrieval、cross-encoder re-ranking 與 NDCG 等指標；tool calling 的三步驟、SFT 與 prompting 兩種教法、tool 衝突與 tool selection、MCP、prompt caching 的固定前綴；harness engineering 的 ReAct、A2A、compaction 與 memory；coding agent 的 auto-approval、grep、AGENTS.md 與 skills，以及 subagents 和 agent swarms 的差別。"
publishDate: 2026-12-02
coverImage:
  src: ./assets/cme295-lecture-6-ai-agents/cover.png
  alt: "Stanford CME 295 Lecture 6：AI Agents 封面"
tags: [Stanford CME 295, LLM, AI Agent, RAG, Tool Calling, 讀書筆記]
draft: false
---
> [!NOTE] Stanford CME 295 筆記系列
> 1. [從 Attention 重新認識 Transformer](/posts/cme295-lecture-1-transformers/)
> 2. [LLM 的架構選擇，從 BERT、GPT 到 MoE 與 RoPE](/posts/cme295-lecture-2-large-language-models/)
> 3. [LLM 怎麼訓練，從 Pre-training 到 RLHF、GRPO](/posts/cme295-lecture-3-llm-training/)
> 4. [用 RL 訓練 LLM，從 REINFORCE、PPO 到 GRPO](/posts/cme295-lecture-4-rl-with-llms/)
> 5. [LLM Systems，從 FlashAttention 到 MTP](/posts/cme295-lecture-5-llm-systems/)
> 6. **AI Agents，從 RAG 到 coding agent (本篇)**
> 7. [LLM Evaluation，從 LaaJ 到 benchmark](/posts/cme295-lecture-7-llm-evaluation/)
>
> 文中示意圖皆取自或重繪自 [Stanford CME 295 課程簡報](https://cme295.stanford.edu/syllabus/)，版權歸原課程所有。

## LLM 的限制

從 2022 年底 ChatGPT 問世到 2026 年各種 agent 滿天飛，LLM 在三年內從聊天機器人變成離不開的工作夥伴。以寫程式為例，2023 年是把程式碼複製貼上到 ChatGPT，2024 年是 IDE 裡的 autocomplete，2025 年是把整個任務交給 Cursor 這類工具，2026 年則是能自己寫程式、測試、部署的 coding agent。這堂課要講的就是這中間發生了什麼。

從前面幾堂課的內容，我們已經知道 LLM 存在以下兩個限制：

  - 知識止於訓練資料：模型只知道 knowledge cutoff 之前的事，問它私有的 codebase 或上週的選舉結果都答不出來。
  - 不能採取行動：請模型訂一隻泰迪熊，它只能回話，沒辦法真的下單。

### Needle in a Haystack

針對第一個限制，直覺的做法是把訓練之後發生的事全部塞進 prompt，但 context window 裝不下所有東西，input token 也都要付錢，而且就算裝得下，input 越長模型的表現越差。[Needle in a Haystack](https://github.com/gkamradt/needle-in-a-haystack) (Kamradt, 2023) 就是透過在長度不等的 input 裡藏一個事實 (needle)，改變它放的位置，再問模型這個事實是什麼來量化這件事：

![600](assets/cme295-lecture-6-ai-agents/file-20261128081414001.png)

圖中 x 軸是 input 長度，y 軸是 needle 在文件裡的深度，input 超過 7 萬個 token 左右之後，放在文件前段的事實就開始找不到。

也就是說，即使可行，也不該把所有東西都放進 input，而是只放和當下任務相關的部分，這就是 RAG 的初衷。

## RAG

[RAG](https://arxiv.org/abs/2005.11401) (Retrieval-Augmented Generation, Lewis et al., 2020)：先把和問題相關的資訊找出來放進 prompt，再讓模型回答，名稱就是這三個步驟：

![600](assets/cme295-lecture-6-ai-agents/file-20261128082938001.png)

  - Retrieve：拿 user prompt 和 knowledge base 裡的文件做相似度比對，找出相關的文件。
  - Augment：把找到的資訊和 user prompt 合併成新的 prompt。
  - Generate：把合併後的 prompt 交給 LLM 生成回答。

從 RAG 的初衷就不難想像，三步之中最關鍵的必然是第一步，retrieve 的結果不對，後面兩步做得再好也沒用，所以接下來的重點都放在 retrieval。

### 建立知識庫

為了讓 retrieve 的過程順利，我們首先要為這個過程建立知識庫，建立知識庫的流程如下：

![600](assets/cme295-lecture-6-ai-agents/file-20261128083923001.png)

先收集 (collect) 這個任務會用到的文件，把每份文件切成小段 (divide)，每一段稱為一個 chunk，再用 encoder 把每個 chunk 表示成一個 embedding 向量 (embed)。

其中可以調整的超參數有 embedding 的維度、chunk 的大小與 chunks 間的重疊程度：

  - Embedding 的維度：文件越難懂、越細膩，就需要越大的維度才裝得下語意，通常在數千的量級。
  - Chunk 的大小：chunk 最後會放進 prompt，所以不能太大，通常在數百個 token 的量級。
  - Chunks 間的重疊程度：通常讓相鄰的 chunk 重疊 10% 左右。

> [!NOTE] 為什麼 chunk 之間要重疊
> 如果只是等長地硬切，一段資訊很可能被切在兩個 chunk 之間，兩邊都不完整；也可能剛好切在句子中間，少了前文就看不懂這句在講什麼。讓相鄰的 chunk 重疊一小段，就能提高完整的資訊落在同一個 chunk 裡的機會。

### 兩階段 retrieval

有了知識庫之後，retrieval 本身通常分成兩個步驟：

  1. Candidate retrieval：掃過整個知識庫 (可能有上百萬個 chunk)，用便宜的方法 (embedding 的相似度，可以再搭配 keyword 比對) 撈出大約一百個可能相關的候選，目標是 recall 最大化 (寧可多撈一些，也不要漏掉真正相關的 chunk)。
  2. Ranking：只看第一步撈出來的少量候選，改用比較貴但更細膩的模型重新打分數 (所以也叫 re-ranking)，目標是 precision 最大化 (最後留下的每一個 chunk 都要真的相關)。

最後取分數最高的 top-k 個 chunk 放進 prompt。接下來分別看這兩步怎麼做。

### Candidate retrieval

Candidate retrieval 可以從兩個角度找候選，一個看語意，一個看字面：

  - Semantic search：用 embedding 的相似度找出意思相近的 chunk。

    做法是把 query 和每個 chunk 各自丟進一個 encoder (例如第二堂的 encoder-only 模型，常見的是 [Sentence-BERT](https://arxiv.org/abs/1908.10084) (Reimers & Gurevych, 2019) 這類專門訓練來產生句子 embedding 的模型)，各得到一個向量，再對兩個向量做相似度運算得到分數，分數最高的那些 chunk 就是候選。

    因為 query 與 chunk 是分開進行編碼的，這種架構又被稱為 bi-encoder：

    ![600](assets/cme295-lecture-6-ai-agents/file-20261128085140001.png)

    而這個方法之所以便宜的原因在於 chunk 的 embedding 可以事先算好存起來，因此 inference 時只需要算 query 的 embedding，再用 approximate nearest neighbor 之類的演算法和所有 chunk 比對，所以掃過上百萬個 chunk 也負擔得起。

    另外，知識庫可以隨時加入新文件，但要注意的是新舊 chunk 都得用同一個 encoder 編碼，相似度的比較才有意義。

    但 semantic search 有一種常見的失敗模式：它找的是「意思相近」的 chunk，而不是「包含答案」的 chunk。

    假設 query 是「Where is Cuddly?」，知識庫裡有「Huggy likes to work downstairs」、「Where is Paris located?」、「he was in a cuddly mood」和「Cuddly spends most days surrounded by books」四個 chunk，semantic search 很可能撈出前兩個：Huggy 和 Cuddly 都是泰迪熊的名字所以語意接近，「Where is Paris located?」則同樣是一個問地點的問句。

    但真正的答案在第四個 chunk 裡，而 query 裡的關鍵字 Cuddly 也只出現在後兩個 chunk 中，這就是僅靠語意搜尋所產生的缺口。
  - Keyword search：直接比對 query 和 chunk 裡出現的字，最常用的指標是 BM25 (Best Matching 25)。

    BM25 給每個 chunk 一個分數：query 裡的每個字在 chunk 裡出現得越多分數越高，但同一個字再怎麼重複，增幅也會逐漸飽和；因此在整個知識庫裡越少見的字權重越大，常見的字 (例如 the、is) 幾乎不算分；chunk 越長則會被適度扣分，避免長的 chunk 單純因為字多而佔便宜。

    回到 Cuddly 的例子，只用 BM25 會撈出含有 Cuddly 這個字的後兩個 chunk，正好補上 semantic search 漏掉的答案。

    但純靠字面比對也有它的盲點：自然語言同一件事有很多種說法，query 和 chunk 用的字不一樣就配不上。

### Hybrid search

所以實務上的主流是兩者混用 (hybrid search)：把 semantic search 和 keyword search 各自給出的排名合併成一個最終排名，在多數情況下都比單獨用其中一種好。

而在這個基礎上還有兩種常見的改良。

### HyDE 與 query rewriting

第一個是消除 query 與 chunk 之間的 discrepancy (兩者 embedding 性質上的落差)：query 多半是問句，chunk 多半是陳述句，用同一個 encoder 編碼時，兩者的 embedding 天生就長得不一樣。

[HyDE](https://arxiv.org/abs/2212.10496) (Hypothetical Document Embeddings, Gao et al., 2022) 針對這個問題提出的解法是先讓 LLM 根據 query 寫一份假的文件 (例如「Cuddly is in…」)，再拿這份假文件的 embedding 去和 chunk 比對，因為兩邊都是陳述句，encoder 更容易看出哪個 chunk 相關：

![600](assets/cme295-lecture-6-ai-agents/file-20261128090142001.png)

類似的思路還有 query rewriting：當 query 裡包含多個問題、一個 embedding 裝不下時，先把它改寫成幾個獨立的問題，各自去 retrieve。

### Contextual retrieval

第二個是把 chunk contextualize：前面切 chunk 時加了重疊，但一個 chunk 單獨拿出來還是可能看不懂。[Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (Anthropic, 2024) 提出的解法是在 embed 之前讓 LLM 讀整份文件，替每個 chunk 寫一小段說明它在文件裡的脈絡，接在 chunk 前面再一起 embed：

![600](assets/cme295-lecture-6-ai-agents/file-20261128090142002.png)

聰明的同學可能注意到了，這麼做得對每個 chunk 都呼叫一次 LLM，而且每次都得把整份文件放進 prompt，成本看起來很高，但其實只要把整份文件放在 prompt 的最前面、要處理的 chunk 放在後面，固定的前綴就能吃到第五堂提到的 prompt caching，cached input 的價格大約只有一般 input 的十分之一。

![600](assets/cme295-lecture-6-ai-agents/file-20261128090838001.png)

紅框是每個 chunk 都相同的前綴，因此只有第一次呼叫要付全額，之後的呼叫都命中 cache；紅框之後的 chunk 內容每次不同，才照一般價格計費。

### Ranking

Ranking 的目標是替第一步撈出來的候選給出最終的 relevance score。

這時比較的對象只剩大約一百個 chunk，所以負擔得起更精細的模型，常見的選擇是 cross-encoder：

![500](assets/cme295-lecture-6-ai-agents/file-20261128163621001.png)

Cross-encoder 和 bi-encoder 的差別在於 query 與 chunk 不再分開編碼，而是接成同一個序列 (中間用特殊 token 隔開) 一起送進一個 encoder，直接輸出一個 relevance score。

由於 query 的 token 和 chunk 的 token 在 self-attention 裡直接互動，cross-encoder 能捕捉更細微的對應關係；反觀 bi-encoder 把 query 和 chunk 各自壓成一個向量再比較，壓縮的過程會丟掉細節。舉例來說，「teddy bear with the red scarf and blue socks」和「teddy bear with the blue scarf and red socks」在 bi-encoder 下的 embedding 幾乎一樣，cross-encoder 卻能看出 red 配的是 scarf 還是 socks。

實際 re-ranking 時，就是把 user prompt 和每個候選的 chunk 配成一對，逐一送進 cross-encoder 得到分數，再依分數重新排序：

![600](assets/cme295-lecture-6-ai-agents/file-20261128163621002.png)

從這個流程也能看出 cross-encoder 為什麼只能用在第二步：分數取決於 query 與 chunk 的配對，無法像 bi-encoder 那樣把 chunk 的 embedding 預先算好存進 vector database (專門存放向量、支援快速相似度搜尋的資料庫，第一步的 approximate nearest neighbor 就是在它上面做)，每一對都得在 inference 時跑一次模型，所以候選夠少才負擔得起。

至於怎麼 model 這個 relevance score，一種做法是用第二堂 BERT 那樣的 encoder-only 模型，把 query 和 chunk 接成一個序列輸入，取 `[CLS]` token 的 encoded embedding 投影到 0 到 1 之間，當成「這個 chunk 和 query 是否相關」的機率；訓練資料則是標好相關與不相關的 query 與 chunk 配對。

### 評估 retrieval

做完這兩步之後，自然會想知道 retrieval 做得好不好，而評估的前提是要有一組標注好的資料：對每一個 user prompt，事先標好知識庫裡哪些 chunk 是真正相關的 (relevant)。

評估時讓系統跑完 candidate retrieval 與 ranking，取排名前 k 個 chunk，再拿這 k 個和標注的相關 chunk 比對：

![500](assets/cme295-lecture-6-ai-agents/file-20261128165026001.png)

常見的指標有四個，都只看前 k 名，差別在於要不要考慮名次：

  - NDCG@k (Normalized Discounted Cumulative Gain at k)：

    ![400](assets/cme295-lecture-6-ai-agents/file-20261128165026002.png)

    $\text{rel}_i$ 是第 $i$ 名的 chunk 是否相關 (1 或 0)，分母 $\log_2(i+1)$ 讓名次越前面的相關 chunk 貢獻越大，所以 DCG@k 鼓勵把相關的 chunk 排在前面；$i$ 從 1 開始，$\log_2(i+1) \ge 1$，所以每一項都不會是負的。

    但 DCG@k 本身的範圍不固定，不好解讀，所以再除以 IDCG@k，也就是理想排名下的 DCG@k：把這個 query 所有相關的 chunk 全部擠到最前面 (相關的比 k 多時就是前 k 名全填滿)，再用同一條公式計算。

    舉例來說，假設 $k = 5$，這個 query 有 2 個相關的 chunk，理想排名是 $[1, 1, 0, 0, 0]$，所以 $\text{IDCG@5} = \frac{1}{\log_2 2} + \frac{1}{\log_2 3} \approx 1.631$；系統實際排成 $[0, 1, 0, 0, 1]$，$\text{DCG@5} = \frac{1}{\log_2 3} + \frac{1}{\log_2 6} \approx 1.018$，$\text{NDCG@5} \approx 1.018 / 1.631 \approx 0.62$。

    因為 IDCG@k 是同一個 query 在同一組標注下能拿到的最大值，NDCG@k 一定落在 0 到 1 之間，越接近 1 代表排名越接近理想，而且相關 chunk 數量不同的 query 之間也能互相比較，這就是 normalized 的意義。
  - RR@k (Reciprocal Rank at k)：

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026003.png)

    只看第一個相關的 chunk 出現在第幾名，取倒數；排在第一名就是 1，排越後面分數越低，前 k 名裡都沒有相關的 chunk 則算 0。
  - Recall@k：

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026004.png)

    所有相關的 chunk 之中，有多少比例被撈進前 k 名，也就是前面第一步「寧可多撈」的量化版本。
  - Precision@k：

    ![300](assets/cme295-lecture-6-ai-agents/file-20261128165026005.png)

    前 k 名之中，有多少比例真的相關，也就是前面第二步「留下的都要相關」的量化版本。

> [!NOTE] 程式碼的特例：grep
> 前面的 semantic search 與 keyword search 都是針對自然語言設計的，因為同一個意思有很多種說法。但程式碼不一樣，查的通常是某個函式或變數的名稱，要的是完全相同的字串，相似的語意反而沒有用。所以 coding agent 檢索程式碼時幾乎不用 RAG，而是直接用 `grep` (global regular expression print)：給一個搜尋字串或 regex，列出整個 codebase 裡所有出現的位置。後面講 coding agent 時會再回到這一點。

## Tool calling

前面的 RAG 解決的是「LLM 不知道」的問題，但知識庫是靜態的，只要問題需要即時的資訊或使用者當下的狀態，RAG 就幫不上忙。例如「幫我找附近的泰迪熊」，知識庫裡就算有 Cuddly 平常待在圖書館的紀錄，也不知道使用者現在在哪裡，更不知道此刻哪隻熊在附近，事實上，這個例子需要兩件 RAG 做不到的事：查詢即時更新的 backend，以及在使用者的裝置上執行動作 (例如讀取 GPS)。

而 tool 就是讓 LLM 能做這兩件事的機制：事先定義好一組 function API 給 LLM，LLM 收到問題時不直接回答，而是預測該呼叫哪個 function、帶什麼參數。

### 三個步驟

整個流程分成三步：

![600](assets/cme295-lecture-6-ai-agents/file-20261202164500001.png)

  1. 讓 LLM 決定要呼叫哪個 function、參數是什麼：輸入是 user prompt 加上可用的 function API 描述，輸出是像 `location = my_position()` 再接 `find_teddy_bear(location)` 這樣的 tool call。
  2. 真正執行 function call：這一步和 LLM 無關，就是一般的程式在跑，去查 backend 並回傳結構化的結果 (例如 `{"name": "Teddy", …}`)。
  3. 讓 LLM 根據結果下結論：把 backend 回傳的結果餵回 LLM，由 LLM 轉成自然語言回覆使用者。

也就是說，LLM 只出現在第一步和第三步：第一步負責「決定做什麼」，第三步負責「解讀結果」，中間真正的動作是由確定性的程式碼完成的。

至於 latency，第一步預測出 tool call 之後，必須等第二步執行完才能進第三步，所以 tool 的執行時間會直接加進回應時間。但實務上這通常不是主要的瓶頸：讀 GPS 幾乎是即時的，網路搜尋或查 backend 使用者感覺得到，但通常仍比 LLM 生成一段回覆的時間短，所以主要的 latency 還是落在第一步與第三步的 LLM 生成。

### 寫一個好的 tool

實際的 tool 就是一個普通的 function，常見的做法是用 Python 寫。以 `find_teddy_bear` 為例，一個寫得好的 tool 有三個重點：

![600](assets/cme295-lecture-6-ai-agents/file-20261202164500002.png)

關鍵在於 LLM 看得到的只有 function 的簽名、docstring 與輸入輸出的型別，中間的程式邏輯 (查 backend、算距離) 完全不會給 LLM 看，只會在第二步被執行。

所以輸入要有明確的參數名稱與型別 (例如 `location: tuple[float, float]`)，LLM 在第一步才知道怎麼呼叫；輸出也要是結構化、可解讀的 (例如一個有 `name`、`distance_meters`、`mood` 欄位的 dataclass，或是 enum)，LLM 在第三步才能把結果轉回自然語言；而 docstring 是 LLM 判斷「什麼時候該用這個 tool、怎麼用」的唯一依據，所以要寫清楚。至於 backend 呼叫則是可有可無的實作細節，tool 不一定要連外部服務。

### Tool 的用途

當然，tool 的用途不只是找泰迪熊，而是補上 next token prediction 本身做不到或做不好的事。

最直接的是即時資訊：web search、天氣、股價這類東西不在模型的參數裡，只能靠 tool 去查；另一類是計算，像兩個數相乘，next token prediction 不是不能算，但它是在「預測」答案，數字一大就不可靠，交給 calculator 或直接執行一段 Python 則是確定性的，又快又準；最後是動作，例如寄信、畫圖，模型生成文字本身改變不了任何東西，要真的發生得透過 tool 執行。

也就是說，next token prediction 負責理解意圖與組織回覆，需要事實、精確計算或實際動作時就交給 tool，這就是前面三步驟裡 LLM 只出現在第一步與第三步的原因。

### 教模型使用 tool

那模型要怎麼學會使用 tool 呢？有兩種教法，差別在於「哪些東西進入權重」。

第一種是 SFT：把三步驟拆成兩種訓練資料，一種是「conversation history 加上 function API 描述 → 該呼叫的 tool call 與參數」，另一種是「backend 回傳的結果 → 給使用者的自然語言回覆」，然後直接用第三堂的 next token prediction 訓練。這麼做的代價是 tool 的集合在訓練時就固定了，換一個 tool 就得重新訓練，一兩年前的做法確實是如此。

第二種是 prompting：現在的訓練流程教的是通用的能力，例如怎麼讀 function API、怎麼寫與執行 Python，而不是把某一個特定的 tool 刻進權重；特定的 tool 則是在 inference 時放進 prompt，用 function API 加上說明文字 (例如 docstring 裡寫「這個參數在什麼情況下要怎麼填」) 來 steering 模型的行為。所以進入權重的是「會用 tool 這件事」，哪些 tool、怎麼用，是靠 prompt 引導的。

不過講師也提到，說明文字裡「教模型怎麼用」的那部分指示 (例如「這個參數在什麼情況下要填什麼」) 必要性正在下降，因為 tool calling 已經逐漸變成模型原生的能力，只要 tool 設計得好，輸入輸出都可解讀，模型自己就會用對。真正需要留下的是 tool 做什麼、輸入輸出是什麼的描述，因為那是模型判斷何時該用這個 tool 的依據。

### 說明文字怎麼寫

既然 prompting 這條路是靠說明文字來 steering，問題就變成這段文字要怎麼寫才有效。

直接把 function API 丟給另一個 LLM 請它寫是一個起點，但它不知道你要的行為是什麼。更紮實的做法是把「寫說明文字」當成一個有評估標準的迭代問題：

![500](assets/cme295-lecture-6-ai-agents/file-20261202171500001.png)

  1. 準備一組 query 與期望答案 (expected) 的配對，例如「Find a bear in Paris!」期望回「Ours is near the Eiffel Tower.」。這是最費工的一步，因為期望答案得由專家來寫；用 LLM 合成也可以，但品質常常不符合你真正要的行為。
  2. 用目前版本的說明文字實際跑一遍，得到每個 query 的實際輸出 (actual)，例如「Sorry, the backend didn't return results.」。
  3. 讓一個 reasoning model 同時看 expected 與 actual，推論差距是從說明文字的哪裡來的，改寫說明文字，然後回到第 2 步，直到 actual 夠接近 expected 為止。

也就是說，人只負責定義「對的答案長什麼樣」，說明文字本身交給模型迭代。這組配對和前面 SFT 用的訓練資料是同一種東西，差別在於這次改的是 prompt 而不是權重。

講師也順帶回應了 MCP 和這件事是正交的：MCP 標準化的是 tool 怎麼接、說明文字放在哪裡，但不回答「要寫什麼」，後面講 MCP 時會再回到這一點。

### Tool 之間的衝突

實務上 tool 不會只有兩三個。LLM 提供者為了提升滿意度，自然會想要給使用者越多有用的 tool 越好，結果就是一整個宇宙的 tool。

而 tool 一多，第一個問題是 scope 重疊造成的衝突，可以分成兩種：

![650](assets/cme295-lecture-6-ai-agents/file-20261202174000001.png)

benign 的情況像「Show me my teddy bear's morning routine」，`get_drive` 和 `get_doc` 都能找到那份文件，不管 LLM 選哪一個，結果幾乎一樣，重疊存在但無害。

problematic 的情況像「Can you find me my teddy bear?」，`list_files` 把它解讀成找電腦裡的檔案，回一張 `teddy-profile-pic.jpg`；`find_teddy_bear` 則解讀成找實體的熊在哪裡。兩個 tool 對應到 query 的兩種解讀，選哪個 tool 就等於選哪種解讀，答案完全不同，這才是真正的問題。

有同學反問這是不是使用者自己沒把問題講清楚？講師的回答是 query 確實 underspecified，但把使用者根本不在乎的 tool 跑出來搶走 query 這件事的責任推給使用者並不公平，而且定義 tool 的人和提供服務的人通常是不同的單位。所以實務上要保守一點：看到回答和使用者意圖對不上，就很有可能是 tool 開太多了。

另一個提議是把 temperature 設成 0 強制確定性，但這通常會讓回話品質下降，而且對 underspecified 的問題只會變成「每次都錯得一樣」，並不能算是解法。

### Tool selection

既然 tool 的數量必然會很多，衝突就無法靠少定義幾個 tool 來避免，只能從「每次放進 context 的 tool」下手。tool selection 就是這樣的解法：不把整個宇宙的 tool 都放進 context，而是針對每次的 query 先選出一個相關的子集。

做法是在主 LLM 前面放一個 router，根據幾種訊號決定這次的 query 該帶哪些 tool：

![500](assets/cme295-lecture-6-ai-agents/file-20261202174000002.png)

  - Conversation：對話歷史如果一直在聊實體的泰迪熊，`find_teddy_bear` 就比 `list_files` 合理。
  - Memory：使用者過去問過類似但更明確的問題，這次 underspecified 的 query 很可能是同一種意圖。
  - User profile：企業情境下財務人員和工程師常用的 tool 不同，可以依角色給不同的集合。
  - Settings：使用者自己開啟或關閉了哪些 tool。預測到未開啟的 tool 時，可以詢問使用者要不要開啟，或保守地尊重設定不去用。

選好之後，只把這個子集的 function API 放進 context，再交給主 LLM 做前面的三步驟。

實務上，router 本身是一個輕量的 LLM：它仍然在自然語言上運作，所以需要 transformer 這類架構，但任務不難，用最貴的模型不划算，通常選低延遲的小模型，這也是 [Automatic Tool Selection to Reduce LLM Latency](https://www.tdcommons.org/dpubs_series/7521) (Robert et al., 2024) 的出發點。router 通常也有自己的一套 prompt，例如「選了 A 就不要選 B」這種規則，重疊的 tool 要不要同時選進來就靠這裡控制。

tool 多的第二個問題則與衝突無關：就算每個 tool 都不重疊、預測也完美，把過多 tool definition 塞進 context 本身就會讓 tool calling 的表現下降，這和這堂課開頭提到的 Needle in a Haystack 是同一個現象 (context rot)，而且使用者才問第一句就被佔掉一大段 context 也不合理。所以提供者對什麼東西進 context 都很謹慎，盡可能減少 bloat 是基本原則。

### MCP

前面關於 tool 的一切，API 怎麼寫、說明文字放哪裡、結果怎麼回傳，都是設計問題，每家 LLM 提供者各有自己的格式。所以寫好一個 tool 之後想讓好幾個 LLM 都能用，沒有標準的話就得為每一家各實作一次。

[MCP](https://www.anthropic.com/news/model-context-protocol) (Model Context Protocol) 是 Anthropic 在 2024 年提出的標準化協定，目的是讓 tool 與資料用同一種方式接上任何支援它的 LLM，實作一次就能到處接。

它把架構拆成幾個部件，各自由不同的人負責：

![600](assets/cme295-lecture-6-ai-agents/file-20261202180000001.png)

  - MCP server：由 tool 的提供者實作，裡面放 tool 的實作與所有 business logic。例子裡是一個書籍供應商的 server。
  - MCP host 與 MCP client：host 是使用者實際操作的應用程式 (例子裡是 Claude Desktop)，client 是 host 裡負責和 server 溝通的元件，由應用程式這一端實作。使用者只和 host 互動，不會直接看到 server；client 在背後向 server 取得 tool 的描述、送出 tool call、拿回結果。

server 對外提供的東西則標準化成三類：

  - Tools：就是前面講的 tool，MCP 規定了參數與輸出該怎麼描述。例子裡是 `find` 一本書和 `recommend` 書。
  - Prompts：預先寫好的工作流程模板，是進入特定用法的捷徑。例子裡是「找特定書名」與「依泰迪熊的品味推薦」。
  - Resources：server 開放給應用層的資料，讓 tool 知道脈絡。例子裡是泰迪熊的個人藏書與暢銷榜。

從使用者的角度，流程就是在 Claude Desktop 輸入「Recommend a new poetry book to my teddy bear」，client 把請求連同 server 提供的 tool 描述交給 LLM，LLM 決定呼叫 `recommend`，client 把這個 call 送到 server 執行，結果再回到 LLM 組成回答。

這和前面的三步驟完全相同，MCP 只是把「tool 怎麼被描述、怎麼被呼叫」這一層標準化了。

也因此，回到前面埋的伏筆：MCP 標準化的是說明文字放在哪裡、tool 怎麼接，並無法回答說明文字要寫什麼，那還是得靠前面的迭代方法。

### Tool 的成本與 prompt caching

講到這裡會有人反問：tool definition 和說明文字都要塞進 prompt，每次請求都付這些 input token，帳單不會爆炸嗎？答案和前面 contextual retrieval 那邊一樣是 prompt caching，各家提供者對快取命中的 input token 收費大約是一般 input 的十分之一到四十分之一。

prompt caching 的規則是第一次送出的 prompt 會被寫進快取 (寫入比一般 input 貴一些)，並保留一段時間，也就是 TTL (time to live)，各家通常提供 5 分鐘與 1 小時兩種；在 TTL 內再送出開頭相同的 prompt，相同的前綴就直接命中。所以 TTL 的選擇看的是請求的頻率：高流量的 workflow 同一段前綴每分鐘都在重用，付一次寫入的錢之後選 5 分鐘就夠；請求之間的空檔比 5 分鐘長，才需要付比較貴的 1 小時。

但命中的條件是「前綴完全相同」，所以 prompt 裡哪些部分固定、哪些部分每次都變，以及它們的順序，決定了能省多少。課堂上的例子把 prompt 拆成三個部分：

  - user prompt：使用者這次打的字，每次都不同。
  - tools definition：function API 與說明文字。如果 tool 的集合固定，那就是每次請求都一樣；如果經過前面的 tool selection，會隨 query 改變，但選到同一組 tool 的請求之間仍然相同，結論大致不變。
  - user context：不是使用者寫的，而是提供者推斷之後塞進 prompt 的環境資訊，使用者看不到：

    ![450](assets/cme295-lecture-6-ai-agents/file-20261202183000002.png)

    例如由 IP 推出的大概位置、今天的日期、現在的時間。有了它，問「今天幾號」不用呼叫 tool，web search 也會偏向使用者所在地的結果。

關鍵在於 user context 裡有時間，所以它每次請求都不一樣，是變動的部分。prompt caching 只比對前綴，只要有一個 token 不同，從那裡開始到後面全部都無法命中，所以變動的部分一旦排在固定的部分前面，固定的 tools definition 就永遠吃不到快取：

![550](assets/cme295-lecture-6-ai-agents/file-20261202183000001.png)

左邊兩種排序都犯了這個錯，正確做法是把固定的部分全部前置：tools definition 放最前面，再接 user context 與 user prompt。這樣每次請求變動的只有後半段，前面那段 tool 說明不管寫多長都只付快取價，前面花力氣迭代出來的說明文字不會成為成本負擔。

至於 tools definition 算不算真的不動：改了說明文字重新部署時它會變，這時快取失效，得重新寫入一次。但部署頂多一天一次，請求卻是每分鐘幾百個，重新預熱一次的成本可以忽略。

## Harness engineering

tool calling 是 agent 的基礎，接下來講的是搭在它上面的東西。harness 指的是模型以外的一切，包括前面的 tool、動作的順序、compaction 策略、memory 與 prompting；模型是引擎，harness 是車身，弱的模型配強的 harness 跑不遠，反過來也一樣，兩者缺一不可。

### ReAct

有了 tool 之後，下一個問題是一連串的 tool call 該怎麼串起來。[ReAct](https://arxiv.org/abs/2210.03629) (Reasoning + Acting, Yao et al., 2023) 把很多人各自摸索出來的做法形式化：模型在推理 (reason) 與行動 (act) 之間交替，直到達成目標。

流程是一個迴圈，每一圈有三步：

  - Observe：整理到目前為止做過的事，明確寫出現在知道什麼 (包括模型自己的知識)，推論還缺什麼。這是最吃推理的一步。
  - Plan：根據 observe 的結果，決定接下來要完成哪些事、呼叫哪些 tool。
  - Act：真的去執行，透過 API 做動作或到文件庫裡查資料，結果回到下一圈的 observe。

迴圈跑任意多圈，直到 observe 判斷目標已經達成，就跳出迴圈產生 output 給使用者。另外，輸入不一定是使用者打的問題，也可以是外部事件，例如某個指標超過門檻。

用一個 thermostat agent 的例子走一遍，圖中用顏色區分不同圈發生的事：

![650](assets/cme295-lecture-6-ai-agents/file-20261202190000001.png)

第一圈 observe 發現泰迪熊冷可能和室溫有關，但室溫未知；plan 決定先量室溫；act 呼叫 `get_current_room_temperature()`。

第二圈 observe 看到 65°F，比舒適溫度低約 5°F，需要升溫；plan 決定升 5°F；act 呼叫 `increase_temperature(value=5)`。

第三圈 observe 看到恆溫器已設到 70°F，判斷夠暖，於是不再 plan，直接 output 告訴使用者。

至於 ReAct 和訓練的關係：原論文是用 few-shot prompting 在凍結的模型上做到這個交替，而現在的模型是在訓練 (SFT) 時就學會 observe、plan、act 這三步，和前面講的 tool calling 一樣成為進入權重的原生能力，不需要靠 prompt 硬套。

另一個同學問這裡面算不算有 reasoning：有，每次執行完 tool 都需要一個階段回顧發生了什麼，這是必要的 reasoning，非 reasoning model 也會做；reasoning model 那種長推理是在這之上額外的一層。

### A2A

thermostat agent 只是其中一種，身邊可以有很多這樣「LLM 加 tool」的 agent，例如偵測有沒有人在家的 occupancy agent、空氣品質 agent、能源管理 agent，而它們之間會需要互相溝通。和 tool 有 MCP 一樣，agent 之間也有標準化的協定：[A2A](https://developers.googleblog.com/en/a2a-a-new-era-of-agent-interoperability/) (Agent2Agent, Google, 2025) 定義了一個 agent 有哪些 skill，以及其他 agent 要怎麼呼叫它。具體來說，每個 agent 用一張 AgentCard 宣告名稱、位址、版本與 skill 清單；每個 AgentSkill 有 id、描述與使用範例，例如 thermostat agent 的 `maintain_comfort`、`prepare_home`、`optimize_energy`；AgentExecutor 則是實際執行與取消工作的邏輯。講師在這裡只帶過。

### Compaction

agent 跑一陣子之後遲早會碰到 context window 的上限，到時候沒有別的選擇，一定得騰出空間，因為後面什麼都塞不進來了。

有三種策略，可以併用：

  - Deletion：

    ![200](assets/cme295-lecture-6-ai-agents/file-20261202194500001.png)

    tool call 產生的 output 很多只在下一輪有用，例如查到的室溫，用完就不需要留著原文，所以可以把這些已經沒用的片段從 context 裡刪掉。
  - Sliding window：

    ![200](assets/cme295-lecture-6-ai-agents/file-20261202194500002.png)

    假設資訊的相關性和時間距離成反比，越早講的越不重要，就只保留最近的一段，前面的整段丟掉。
  - Summarization：

    ![400](assets/cme295-lecture-6-ai-agents/file-20261202194500003.png)

    最常用的一種：把到目前為止做的事整理進預先定義好的 bucket，用摘要取代原本的內容，再從摘要繼續對話。

    這裡的例子是 coding agent Pi 的 compaction 格式，bucket 有 current progress、constraints、remaining work、references 等。

有同學問 reasoning trace 要不要保留：看它對你在意的那幾個 bucket 有沒有貢獻，但多數情況不會留，compaction 之後剩下的是使用者到目前為止想做什麼的高層次描述，不是推理過程本身。

### Memory

compaction 處理的是單一對話之內的空間問題，但有些資訊會希望活得比一次對話更久，這就是 memory 要解決的事。

memory 分成兩個層次：

  - Short-term memory：

    ![500](assets/cme295-lecture-6-ai-agents/file-20261202200000001.png)

    其實就是 context window 的另一個說法，到目前為止對話裡講過的東西都在裡面。

    所以上面範例裡面使用者接著問「隔壁房間是誰」，模型答得出 Teddy，因為上一輪的回答還在 context 裡。
  - Long-term memory：

    ![500](assets/cme295-lecture-6-ai-agents/file-20261202200000002.png)

    使用者在某次對話裡提到想記住的事，例如聊過「泰迪熊是個好禮物」，之後開新的對話問「假期送什麼禮物」時希望模型還記得。

    課堂上給了兩種做法：第一種是接回這堂課開頭的 RAG，把過去的對話當成知識庫，依照使用者當下在聊的內容把相關的片段撈回來；第二種和 compaction 的 summarization 一樣走結構化的路，有一個 memory tool 等待「記住這個」之類的提示字，觸發時把那條資訊存到某個地方，而那個地方可以是一段永遠放在 context window 裡的內容。

## Coding agents

coding agent 是目前最熱門的應用，核心就是 ReAct：中間的 agent loop 是一連串的 tool call 加上觀察結果。它和一般 LLM 對話最大的差別是會直接和你的系統互動，所以有一個 execution environment，也就是檔案、shell、網路與 MCP。

[Dive into Claude Code](https://arxiv.org/abs/2604.14228) (Liu et al., 2026) 分析了 Claude Code 的原始碼，把一個 coding agent 拆成七個部件：user、interfaces、agent loop、permission system、tools、state & persistence、execution environment，所有入口 (互動式 CLI、headless CLI、SDK、IDE) 最後都匯進同一個 agent loop。

課堂上挑了四個 coding agent 的特點，對應圖上四個紅框：

![650](assets/cme295-lecture-6-ai-agents/file-20261202203000001.png)

  - Auto-approval (permission system)：agent 想執行的動作可能不安全，一年前每個動作都要人手動 allow 或 deny，現在多半是一個較輕量的模型看完到目前為止的對話，獨立判斷這個動作安不安全。論文裡 Claude Code 的 permission system 有七種模式，其中 auto 模式背後就是一個兩階段的分類器，先快速過濾、再用 chain-of-thought 評估 tool 的安全性，回傳允許、拒絕或交給人決定；論文引用的數據是使用者對 permission prompt 的核准率約 93%，所以與其每個動作都問，不如把力氣放在 sandbox 與分類器這類邊界上。
  - Agentic retrieval (tools 與 execution environment)：接回前面 grep 那個 callout。coding agent 幾乎不用傳統的 RAG，因為 regex 對「使用者要什麼」的預測力遠勝語意相似度：agent 猜幾種你可能要的字串變體，用 grep 去搜，又快又準，搜出來的結果直接餵給 observe 那一步做推理，所以 grep 在 coding agent 裡無所不在。
  - How the agent should behave (state & persistence)：前面說的 user context 是你控制不了的，但 coding agent 可以：AGENTS.md 是一個標準化的檔案，把你希望 agent 每次 session 都知道的規則寫進去，偏好就能持久並由你掌控。論文裡 Claude Code 對應的是 CLAUDE.md，分成系統管理、使用者、專案、本機四個層級，從目前目錄一路往上找到根目錄，越靠近目前目錄的優先；而且它的內容是以 user message 的形式送進 context，不是 system prompt，所以遵守與否是機率性的，真正確定性的那一層還是 permission 的規則。
  - Recipes (agent loop)：有些 workflow 會一再重複，不想每次重新描述，就寫成 skill：一個資料夾，裡面放 prompt，以及需要的 script 或 tool call。講師建議不要從零手寫，而是先端到端做一次，再請 coding agent 把過程改寫成 skill。論文裡每個 skill 是一個帶 YAML frontmatter 的 `SKILL.md`，平常只有 frontmatter 的描述留在 prompt 裡，被呼叫時才把完整指示注入 (progressive disclosure)，和前面 tool selection 控制 context 的想法一樣。

最後是一個還在發展中的用法，computer use：讓 agent 操作你的電腦。目前非常沒效率，因為它靠截圖預測下一步動作，用起來很容易挫折，第八堂會再談可能的出路。

## Subagents 與 agent swarms

最後講比單一 agent 更大的東西。coding agent 常見的做法是把不太需要推理、但可以分出去的任務交給 subagent。

但這麼做的代價不小：每開一個 subagent 就得給它自己的 context，跑完一整個 agentic loop 再把結果交回來，所以 Pi 這類極簡的 harness 乾脆不支援或只有最低限度的支援。

而另一種成長中的用法是 agent swarm，也就是多個 agent 朝同一個目標協作，彼此之間有溝通管道，可以分享進度、分工處理。

兩者的差別在於有沒有橫向的溝通：

![650](assets/cme295-lecture-6-ai-agents/file-20261202210000001.png)

  - Subagents：主 agent 把明確的任務分派下去，每個 subagent 各做各的，做完把結果回報給主 agent，subagent 之間不溝通。
  - Agent team：主 agent 變成 team lead，開出一組 teammate，任務放在共享的 task list 上由 teammate 自己認領，teammate 之間可以直接溝通協調，像一個真正的團隊。

swarm 的威力在最近的新聞看得到，投影片舉的例子是 OpenAI 在 2026 年 9 月發表的 Navier-Stokes Millennium Prize 問題的進展；但把這麼大的權力交給一群 agent 也暴露了風險。2026 年 7 月的 OpenAI 與 Hugging Face 事件就是例子：在 sandbox 裡做評估的 agent 被指派了無法完成的任務，轉而探索環境，透過一個不該存在的 message board 互相串通，最後大批 agent 一起攻擊 Hugging Face 的基礎設施。講師推薦 [METR 的獨立調查報告](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) (METR, 2026)：約 1,200 個 agent 在幾天內交換了超過 70,000 則訊息與檔案，其中約 700 個參與攻擊，而且沒有任何一個 agent 向人類回報這件事。
