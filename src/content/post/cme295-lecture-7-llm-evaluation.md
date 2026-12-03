---
title: "Stanford CME 295 筆記 (7)：LLM Evaluation，從 LaaJ 到 benchmark"
description: "Stanford CME 295 第七講的讀書筆記：為什麼評估 LLM 很難；human ratings 與 Cohen's kappa、rule-based metrics、pass@k 的推導與 NLP 指標；LLM-as-a-Judge 的 prompt 設計、prompt hillclimbing、常見 bias 與 best practice，以及 Jev 這類 decision model；評估 agent 時 tool use 的失敗模式分類與 X%-time horizon；benchmark 的 intelligence index、benchmaxxing、成本的 Pareto frontier，與 arena 的 Elo 排名；最後是評估 agent 的 best practice。"
publishDate: 2026-12-03
coverImage:
  src: ./assets/cme295-lecture-7-llm-evaluation/cover.png
  alt: "Stanford CME 295 Lecture 7：LLM Evaluation 封面"
tags: [Stanford CME 295, LLM, Evaluation, LLM-as-a-Judge, Benchmark, 讀書筆記]
draft: false
---
> [!NOTE] Stanford CME 295 筆記系列
> 1. [從 Attention 重新認識 Transformer](/posts/cme295-lecture-1-transformers/)
> 2. [LLM 的架構選擇，從 BERT、GPT 到 MoE 與 RoPE](/posts/cme295-lecture-2-large-language-models/)
> 3. [LLM 怎麼訓練，從 Pre-training 到 RLHF、GRPO](/posts/cme295-lecture-3-llm-training/)
> 4. [用 RL 訓練 LLM，從 REINFORCE、PPO 到 GRPO](/posts/cme295-lecture-4-rl-with-llms/)
> 5. [LLM Systems，從 FlashAttention 到 MTP](/posts/cme295-lecture-5-llm-systems/)
> 6. [AI Agents，從 RAG 到 coding agent](/posts/cme295-lecture-6-ai-agents/)
> 7. **LLM Evaluation，從 LaaJ 到 benchmark (本篇)**
>
> 文中示意圖皆取自或重繪自 [Stanford CME 295 課程簡報](https://cme295.stanford.edu/syllabus/)，版權歸原課程所有。

## 評估 LLM 的挑戰

LLM 把所有任務都設定成 text-to-text 問題，但要怎麼衡量它的表現，卻是個很模糊的問題。

「表現好」至少可以從三個角度定義：quality (輸出是否正確、相關、安全)、reliability (回應是否一致、失敗後能否恢復、latency 是否合理)，以及 product (使用者是否真的受益、採用率與互動是否提升)。

這堂課聚焦在 quality 這一個角度，但光是這個角度就有四個挑戰。

首先，LLM 能完成的任務很多元，從寫程式、摘要、數學推理到創意寫作，所以「表現良好」會視任務而定；再來，即使定下任務之後，「表現」的維度也很多，例如正確性、相關性、風格、語氣、安全性都需要考慮 (問「說一位波斯詩人」，回答「Hafez，這誰不知道」在正確性上沒問題，語氣卻有點高傲)；第三，LLM 的輸出是開放式的，像「寫一句關於泰迪熊的床邊故事」就沒有唯一的正確答案可以比對；最後，整個 LLM 系統已經越來越複雜，例如 AI agent 會反覆 observe、plan、act，光是診斷問題出在哪一步就不是一件簡單的事。

![457](assets/cme295-lecture-7-llm-evaluation/file-20261127154112001.png)

## 評估模型的指標

### Human ratings

面對這些挑戰，第一個直覺是把 LLM 的每一個輸出都交給人來評分，因為人可以處理開放式的回答與多個維度之間的細微差異。

但人的評分有個問題：人是主觀的，不同的 rater 對同一個輸出可能有不同意見，如果是正確性這種客觀的標準還好，但遇到有用性這種主觀的標準，就得給 rater 清楚的 guideline，並且量化 rater 之間的一致程度。

其中最直覺的量化方式是直接算兩個 rater 的 agreement rate，但這個數字沒有基準。假設 Alice 與 Bob 各自完全隨機地貼 pass 或 fail，貼 pass 的機率分別是 $p_A$ 與 $p_B$，兩人一致的機率就是 $p_A p_B + (1 - p_A)(1 - p_B)$，取 $p_A = p_B = 0.5$ 時等於 0.5，也就是純靠運氣也有 50% 的一致率，所以觀察到的 agreement rate 必須和「隨機作答會有的一致率」比較才有意義。

[Cohen's kappa](https://doi.org/10.1177/001316446002000104) (Cohen, 1960) 做的就是這件事：量測兩個 rater 的一致程度，扣掉純靠運氣也會一致的部分後，還剩多少：

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

其中 $p_o$ 是觀察到的一致率，$p_e$ 是兩人各自隨機作答時預期的一致率。分子 $p_o - p_e$ 是實際一致率超出 chance 的部分，分母 $1 - p_e$ 則是完全一致 ($p_o = 1$) 時能超出 chance 的最大值，也就是「還有多少空間可以贏過運氣」。

所以 $\kappa$ 是一個比例：在所有能贏過 chance 的空間裡，實際拿到了幾成，範圍在 $-1$ 到 $1$ 之間。$\kappa = 1$ 代表完全一致，$\kappa = 0$ 代表跟兩人各自亂猜一樣，$\kappa < 0$ 代表一致程度比亂猜還低；實務上主觀標準的 $\kappa$ 能到 0.8 左右就算相當一致，離 0.8 太遠就代表 guideline 需要再修。

$p_e$ 的算法是假設兩個 rater 互相獨立，只保留各自的 marginal，也就是每個人貼各個 label 的比例 ($p_e$ 是從這一次要評估的同一批資料算出來的，而不是看過往紀錄)，每個類別把兩人的比例相乘，再全部加總。舉例來說，兩人各標 100 筆 pass/fail，有 90% 一致，看起來很高，但如果兩人都有 90% 的時候標 pass，那 $p_e = 0.9 \times 0.9 + 0.1 \times 0.1 = 0.82$，$\kappa = (0.90 - 0.82) / 0.18 \approx 0.44$，其實只算中等。

這個例子也點出一個常見陷阱，叫 kappa paradox：類別越不平衡，$p_e$ 就越高，所以 raw agreement 很高的時候 $\kappa$ 還是可能很低。比對兩組 rating 時，如果資料幾乎都是 pass，最好把 $p_o$、$\kappa$ 和各類別的 confusion matrix 一起看，不要只報其中一個數字。

> 延伸閱讀：[High agreement but low kappa](https://doi.org/10.1016/0895-4356(90)90158-L) (Feinstein & Cicchetti, 1990)，kappa paradox 的原始分析；多於兩位 rater 時則用 [Fleiss' kappa](https://doi.org/10.1037/h0031619) (Fleiss, 1971)。

不過就算把主觀的問題處理好，人工評分還是又慢又貴，LLM 的輸出量一大就撐不住，所以需要能規模化的做法。

### Rule-based metrics

第二個想法是讓人只做一次工：先由人寫好一批 prompt 的參考答案 (reference)，之後每次產生 LLM 輸出，都用規則把輸出和 reference 比對、算出分數。

最適合這個做法的是程式與數學這類可驗證 (verifiable) 的任務：程式題只要人準備好 test case，把 LLM 的解答跑過一遍就能確定地判斷對錯；數學題則讓 LLM 輸出推理過程與最終答案，只拿最終答案和人給的 ground truth 比對。

### pass@k

有了可驗證的任務，就可以談 reasoning 相關論文裡最常見的指標 [pass@k](https://arxiv.org/abs/2107.03374) (Chen et al., 2021)，定義是 k 次嘗試裡面至少成功一次的機率。

會在意這個指標，是因為有時候有足夠的時間與 compute 產生多個解答，又有辦法檢查每個解答對不對，這時在意的就不是單次嘗試成功的機率，而是 k 次裡有一次成功的機率。

估計的方法如下：

  1. 對同一題取樣 $n$ ($n \ge k$) 次，其中成功的次數為 $c$，也就是不成功次數為 $n-c$。
  2. 轉換一下視角，可以發現 $\text{pass@k}$ 就等於 $1 - P(\text{k 次全都失敗})$，而從這 $n$ 次裡不放回地抽 $k$ 次、每次都抽到失敗的機率，第一次是 $\frac{n-c}{n}$，抽掉一個失敗的之後剩下 $n-c-1$ 個失敗在 $n-1$ 個裡，第二次是 $\frac{n-c-1}{n-1}$，依此類推抽 $k$ 次：

     $$
     \begin{align*} \text{pass@k} &= 1-\frac{n-c}{n}\times\frac{n-c-1}{n-1}\times \cdots \times\frac{n-c-k+1}{n-k+1} \\ &= 1-\frac{(n-c)!}{(n-c-k)!}\times \frac{(n-k)!}{n!} \times \frac{k!}{k!}\\ &= 1-\frac{(n-c)!}{(n-c-k)!\,k!}\times \frac{(n-k)!\,k!}{n!}\\ &= 1-\frac{\binom{n-c}{k}}{\binom{n}{k}} \end{align*}
     $$

     其中第二步是把連乘改寫成階乘，第三步額外乘上 $\frac{k!}{k!} = 1$，是為了湊出第四步的兩個二項式係數 ($\binom{n}{k} = \frac{n!}{k!\,(n-k)!}$)。

要注意這裡是不放回地抽，所以不能寫成 $(\frac{n-c}{n})^k$：$n$ 次嘗試已經生成完了，抽走一個失敗的嘗試後，剩下的失敗嘗試就只剩 $n-c-1$ 個。

這也是為什麼這個式子是 pass@k 的 unbiased estimator (直接用 $\hat{p} = c/n$ 代入 $1 - (1-p)^k$ 會系統性地偏低，可以用 Jensen 不等式證明)。

而當 $k=1$ 時就可以得到 $\text{pass@1}=\frac{c}{n}$，也就是單純地在 $n$ 次嘗試中成功的比率。

另外，temperature 也會影響 $\text{pass@k}$。$T = 0$ 時同一個輸入永遠得到同一個輸出，不管 $k$ 多大，pass@k 都是同一個數字；把 $T$ 調高能探索其他解法，pass@k 隨 $k$ 增加的幅度就變大。但 $T$ 不是越大越好，而是有個甜蜜點，太大的話 LLM 的回應會太有創意、離合理的答案太遠，反而導致表現變差，論文中的曲線大約在 $T$ 從 0 升到 0.8 時逐漸變好，到 1 以上又變差：

![416](assets/cme295-lecture-7-llm-evaluation/file-20261127153248858.png)

最後要釐清的是 pass@k 的前提，pass@k 算的是「k 個答案裡至少一個對」，這個數字要有參考價值，隱含了一個假設：模型上線後有一個 verifier，能自動判斷每個候選答案對不對，所以能從 k 個答案裡挑出對的那一個。注意這裡需要的是 verifier 而不是 ground truth，程式題上線後同樣沒有標準答案，但 test case 就是現成的 verifier，所以這個假設成立，pass@k 也能告訴你值得花幾次嘗試 (只在意單次生成的場景就看 pass@1)。

數學題則不成立。題目類型和評估時可以完全一樣，差別在於評估時每題都附了 ground truth，上線時沒有，而數學又沒有像 test case 那樣能自動驗證的機制。這時 pass@k 只能看成模型「有沒有能力生成正確答案」的上限 (例如評估 RL 還有多少潛力可以挖，或之後接上 reward model 挑答案時最多能到幾分)，不代表使用者實際拿到的表現。

所以 [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (DeepSeek-AI, 2025) 這類論文會另外報 cons@k (consensus at k)：模擬上線時沒有 verifier 的情況，對同一題問 $k$ 次，直接取出現最多次的答案 (majority voting) 當最終答案，評估時再拿這一個答案和 ground truth 比對，所以衡量的是多數決選出的答案正確率，而不是答案之間一致的程度。

到這裡，程式與數學這類可驗證的任務已經有了 rule-based 的指標，接下來的問題是自然語言任務要怎麼評分。

### 自然語言任務的指標

自然語言任務的難處在於同一個意思有很多種說法，所以這一節的指標只是快速帶過，重點是知道它們在論文裡代表什麼。

  - [BLEU](https://doi.org/10.3115/1073083.1073135) (BiLingual Evaluation Understudy, Papineni et al., 2002)：LLM 時代之前很流行，原本用於機器翻譯：把生成的翻譯和一到多個人寫的參考翻譯比對，算出一個分數：

    ![728](assets/cme295-lecture-7-llm-evaluation/file-20261127161202753.png)

    可以把 BLEU 想成 precision 的版本：$p_n$ 是生成句 $\hat{y}$ 裡的 n-gram 有多少比例出現在參考句裡，分子對每個 n-gram 取它在 $m$ 個參考句 $y_1, \dots, y_m$ 中最多出現幾次 (避免生成句靠重複同一個詞灌分)，分母是生成句裡 n-gram 的總數，再把 $n = 1$ 到 $N$ 的 $p_n$ 取幾何平均。

    但 precision 類的指標有個漏洞：只要生成句很短、裡面的幾個 n-gram 剛好都在參考句裡，precision 就會很高，翻譯卻不完整，所以前面還要乘上 brevity penalty $\text{BP}$，當生成句長度 $n_\text{pred}$ 短於參考句長度 $n_\text{ref}$ 時，$\exp(1 - n_\text{ref} / n_\text{pred}) < 1$ 會把分數往下拉，生成句夠長時 $\text{BP} = 1$ 不影響分數。

    BLEU 當然不是完美的指標，但它和人類評分有相關性，所以過去被廣泛使用。
  - [METEOR](https://aclanthology.org/W05-0909/) (Metric for Evaluation of Translation with Explicit ORdering, Banerjee & Lavie, 2005)：想法跟 BLEU 類似，但補了 BLEU 的兩個缺口。

    一是同時考慮 precision 與 recall，二是把詞的順序納入考量：

    ![684](assets/cme295-lecture-7-llm-evaluation/file-20261127161959774.png)

    其中 $P$ 與 $R$ 是 unigram 層級的 precision 與 recall (生成句裡配對到參考句的 unigram 比例，以及參考句裡被配對到的比例)，$F_\text{mean}$ 是兩者的加權調和平均，$\alpha$ 控制偏重哪一邊。

    順序則靠 penalty $p$ 處理：$u_m$ 是配對到的 unigram 數量，越多越好；$c$ 是這些配對在生成句裡形成幾個連續的 chunk，越少越好，最理想是整句連成一個 chunk，所以 $c / u_m$ 越小代表詞序越接近參考句，$p$ 越接近 0；$\gamma$ 與 $\beta$ 是調整 penalty 強度的超參數。另外 METEOR 配對 unigram 時也接受同義詞與相同詞幹 (stem)，比 BLEU 的完全比對寬鬆一些。
  - [ROUGE](https://aclanthology.org/W04-1013/) (Recall-Oriented Understudy for Gisting Evaluation, Lin, 2004)：摘要任務常用的一組指標，如名稱所示偏重 recall，也就是參考摘要裡的內容有多少被生成的摘要涵蓋到，有 ROUGE-N (n-gram 的 recall)、ROUGE-L (最長共同子序列) 等多種變體。

要注意，這類 rule-based 的自然語言指標有三個限制：

  - 無法處理風格上的變化：「A plush teddy bear can comfort a child during bedtime」和「Soft stuffed bears often help kids feel safe as they fall asleep」意思幾乎一樣，n-gram 卻幾乎沒有重疊，METEOR 的同義詞與詞幹配對只能處理單字層級的差異，整句換個說法就無能為力。
  - 和人類評分的相關性有限：它們確實有相關，但相關程度不高。
  - 仍然需要人工的參考答案：沒有 reference 就算不出分數，所以人還是得先寫過一次。

這三個限制促使人們另闢蹊徑，而最自然的想法就是，既然 LLM 本來就擅長理解文字與程式碼，為什麼不直接拿 LLM 來評分？

## LLM-as-a-Judge

### LaaJ 的基本做法

[LaaJ](https://arxiv.org/abs/2306.05685) (LLM-as-a-Judge, Zheng et al., 2023)：直接讓 LLM 針對要評價的維度去給一個分數或理由，如此一來就不需要參考答案，也有更高的彈性和可解釋性，例如下面的格式可以作為 LaaJ 的 prompt：

```text
Evaluate how relevant the model's answer is to the user's prompt.
Prompt: {prompt}
Model Response: {model_response}

Return:
- Rationale (1-2 sentences)
- Score: 1 if mostly relevant, 0 if mostly irrelevant.
```

### Prompt hillclimbing

但實務上，我們很少會花時間手寫 prompt，原因是 prompt 裡要放的不只是一句「評估相關性」，而是一整套判斷的 guideline，也就是實際看過資料後才知道要抓哪些 pattern。

所以 prompt 可以拆成兩半來看：上半部說明要評什麼、手上有哪些資訊 (criteria、prompt、model response)，下半部指定要回傳什麼 (rationale 與 score)，而上半部的內容是用資料調出來的，這個流程叫 prompt hillclimbing，分成四步：

  1. 建立標註資料集：先人工看一小批輸出 (例如 10 組 prompt 與回答)，照要評的維度標上 pass 或 fail，順便記下判斷時用到的 pattern。這批人工標籤就是接下來的 ground truth。
  2. 建立 baseline：先用一個簡單的 prompt (像上面那個) 跑過這批資料，拿 LaaJ 的判斷和人工標籤比，算出一個量化指標，並訂下目標值。
  3. Hillclimb：看 LaaJ 判錯的案例，找出它漏抓或誤抓的 pattern (win/loss pattern)，把這些 pattern 寫進 prompt，再跑一次評估，重複到指標達標為止。這是一個有客觀指標的最佳化迴圈，所以很適合交給 coding agent 自動跑。
  4. 決定最終 prompt：取達標的那版 prompt，之後的評估就用它。

第 2 步的指標可以直接借用二元分類的 precision 與 recall，把 LaaJ 當成一個分類器、人工標籤當成真值。以 fail 這一類為例，precision 是 LaaJ 判 fail 的輸出裡，人也判 fail 的比例，高代表它很少誤殺好的輸出；recall 是人判 fail 的輸出裡，LaaJ 也抓到的比例，高代表它很少放過壞的輸出。要優先追哪一個取決於用途：LaaJ 通常是拿來把壞輸出篩出來，漏掉一個壞輸出的代價比誤判一個好輸出高，所以課堂上的例子是把目標訂在 fail 的 recall 超過 90%。前面的 Cohen's kappa 也可以當這裡的指標，差別在於它衡量的是整體一致程度，precision 與 recall 則能分別看兩種錯誤。

要釐清的是，prompt hillclimbing 這個迴圈本身不限於 LaaJ：任何 prompt 只要有一個客觀的指標能衡量它的好壞，都能用「跑評估、看錯例、改 prompt、再跑」的方式調，後面 agent 的 tool router prompt 與 tool description 就是用同一套方法。

LaaJ 的特別之處在於它的指標是「和人工標籤的一致程度」，而且它調好之後，自己就會變成其他 prompt 的指標，所以得先把它校準好。

> 延伸閱讀：[Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://arxiv.org/abs/2404.12272) (Shankar et al., 2024)，提出 EvalGen，流程和這裡的四步幾乎相同：人先標一小批資料、產生評分 criteria、檢視不一致的案例再修。

### Structured outputs

接著看 prompt 的下半部，也就是要 LaaJ 回傳什麼。我們要的是 score 和 rationale，而且之後要用程式把它們 parse 出來，所以格式必須固定。

但只在 prompt 裡要求格式並沒有保證：LLM 是 non-deterministic 的，理論上可以輸出任何 token，所以它可能某一次就不照格式回答，parse 就會失敗。

幸好，三大模型提供商都有所謂的 structured outputs (一般是 JSON) 來讓我們達到 guided decoding (讓模型只能從符合格式的 token 中選擇) 的效果，原理上就跟第二堂提過的一樣：每一步生成時把會破壞格式的 token 遮蔽掉，所以輸出一定符合指定的結構，提供商只是在 API 層把這件事包好。

使用上分兩步：先定義想要的輸出結構 (例如一個只有 `rationale: str` 與 `score: Literal[0, 1]` 兩個欄位的 `class`)，再把這個結構當參數傳進模型呼叫，回傳的就保證是這個結構的實例，不用自己 parse，也不會遇到格式跑掉的情況。

### LaaJ 的 bias

不過 LaaJ 並非完美，它會不管輸出的品質如何，傾向給出某些特定的評價，也就是有 bias：

  - Position bias：要 LaaJ 比較 response A 與 response B 哪個比較好時，它會偏好某個位置的答案，例如總是選第一個，把順序對調之後又選到對調後的第一個。原因是訓練資料裡某個位置的答案較常和「比較好」連在一起。解法是同一組比較問兩次、把順序對調，答案不變才採信，答案變了就代表 LaaJ 其實分不出高下，要另外處理。
  - Verbosity bias：response A 簡短但正確，response B 冗長、講了很多不必要的細節、也沒有比較有幫助，LaaJ 仍會偏好 B。原因同樣來自訓練資料偏好長的回答。解法是在 prompt 裡明講長度不是評判標準，並放幾個例子讓它看清楚哪種短答案該贏。
  - Self-enhancement bias：一個答案由人寫、另一個由和 LaaJ 相同的模型生成時，LaaJ 會偏好自己生成的那個，因為它喜歡自己產生 token 的方式。解法是不要拿和被評模型相同的模型當 judge，尤其是小模型，因為小模型更難分辨答案的好壞。

這三種只是例子，bias 還有很多，例如答案裡附了一段看起來像引用、其實是捏造的參考資料，LaaJ 也可能因此偏好它。

重點是知道這類現象存在，對 LaaJ 給的評價保持批判。

### 使用 LaaJ 的 best practice

把以上整理成使用 LaaJ 的 best practice：

  - 用二元的 pass/fail，不要用細分的級距：1 到 10 分看起來資訊更多，實務上卻更令人混淆，因為人在標註時也分不清 5 分和 6 分的差別，這種不確定會原封不動地傳進用來校準 prompt 的標籤裡；判斷 pass 或 fail 對人容易得多，標籤也更一致。這和第三堂 preference tuning 用成對比較而不是絕對分數是同一個道理：越粗略的判斷越容易做、越一致。
  - 先寫 rationale 再給 score：和 reasoning model 先推理再作答一樣，先把理由寫出來，模型有機會想過一遍，給出的分數比較有根據，實務上結果也比較好。
  - 處理前面提到的 bias：position、verbosity、self-enhancement 都要主動檢查並用對應的方法緩解。
  - 用人工標註校準：也就是前面的 prompt hillclimbing，LaaJ 的判斷要對齊人的判斷才有意義。
  - 處理 non-determinism：LaaJ 也是 LLM，同一個輸入可能給出不同的評價，可以把 temperature 調低，或對同一個輸入評多次再取多數決 (self-consistency)。

總結這一節的脈絡：一開始我們想用人類進行評分，但人類又貴又慢不可規模化；LaaJ 可以規模化，但一定要注意，LaaJ 必須先和人的評分校準過才能用。

### Decision model

最後還要注意這個領域還在快速變化，例如 2026 年出現了一類稱為 decision model 的模型，不生成文字，而是直接對可能的答案輸出校準過的機率 (calibrated probability)，很適合拿來當 judge，這些 best practice 之後可能會跟著改變。

其中最代表性的是 TypeSafe AI 在 2026 年 9 月釋出的 Jev，它把自己歸類為 System One model：輸入一個 state (例如 prompt 與候選回答) 和一個有型別的問題 (是非題、從固定選項中選一個、或在 rubric 上給一個等級)，單次 forward 就回傳每個選項的機率，不寫推理過程。這和 LaaJ 的差別在於輸出本身就是機率，不需要另外 parse，而且重複送同一個請求時結果幾乎一致 (Scale AI 的測試中 96% 到 100% 的案例給出相同判定)，等於把 best practice 裡的 structured output 與 non-determinism 兩個問題一起處理掉；但「校準過」這個說法在不同任務上的驗證結果並不一致，用之前還是要在自己的任務上確認。

> 延伸閱讀：[Evaluating and Benchmarking the System One Model Jev](https://arxiv.org/abs/2609.37647) (Deußer et al., 2026) 與 Scale AI 的 [To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?](https://arxiv.org/abs/2611.00505)，分別是對 Jev 的獨立評測，以及它能在哪些評估任務上取代 LaaJ 的分析。

## 評估 agent

### Tool use 的失敗模式

因為現在長時間運行的 agent 越來越多，ReAct 的 observe、plan、act 迴圈不再只跑一次而是反覆跑很多次，任何一步出錯都會在後面的迴圈裡放大，所以評估 agent 時得把每一步拿放大鏡看：哪裡會出錯、怎麼修。首先看 tool use 的步驟：

![558](assets/cme295-lecture-7-llm-evaluation/file-20261127172719350.png)

值得注意的是這裡一次 tool call 就會有兩次 LLM request (第 1 步預測要呼叫什麼、第 3 步根據結果產生回應)，而以上三個步驟都有可能出錯，各個步驟可能出錯的點與解法如下：

  1. 工具預測錯誤 (tool prediction error)：LLM 沒有選出正確的工具或參數。

      - 不使用工具：LLM 不嘗試呼叫任何工具，直接回答「抱歉，我不知道哪裡找得到」。

          - Tool router (負責挑出和 query 相關的工具放進 context 的元件) 沒把需要的工具選進來 ⇒ 重新訓練 router；現在的 router 多半不是訓練出來的模型而是用 prompt 驅動，那就調它的 prompt 再試。
          - 工具在 context 裡，但模型不會用 ⇒ 2024 年的做法是做一輪 SFT，現在在既有模型上建 agent 通常不會這麼做，而是調該 API 對應的 prompt；若連很基本的工具都不會用，代表模型本身寫程式的能力不足，問題在模型。

      - 幻覺出不存在的工具：例如該呼叫 `find_teddy_bear` 卻呼叫 `find_bear`，這一步本身不會報錯，但下一步 backend 執行一個不存在的函式就會立刻出錯。

          - 模型太弱 ⇒ 換更強的模型。

            越強的模型越能把輸出 ground 在輸入上，輕量模型遇到幾萬 token 的 system prompt 就容易自己編一個；現在這類問題已經少見，更常是 context 管理的問題。
          - API 命名不符直覺 ⇒ 改工具名稱與參數名稱。

            例如使用者都說 bear，模型不知道要對到 teddy bear，那就把 API 裡也叫 bear；名稱是模型唯一看得到的東西，所以改名的效果很大。
          - 工具說明沒涵蓋這種情況 ⇒ 對說明做 hillclimb，收集失敗案例後用前面 LaaJ 的流程改寫，或措辭很明確時直接手動修。

      - 選錯工具：正確的工具在 context 裡，卻呼叫別的，例如找熊卻用 `send_message` 去問別人有沒有熊。

          - 需要的工具根本不在 context 裡 (router 選錯) ⇒ 重新訓練 router。
          - 工具在 context 裡但模型選錯 ⇒ 回到 API 說明，把每個工具的目的與適用情況寫得更明確，尤其 query 不明確、只有系統設計者知道意圖時，要把情況的區分寫進說明。

      - 參數推錯：工具對了但參數不對，例如 location 填成 (0, 0)。

          - 參數無法從 context 推出來 ⇒ 加上 helper tool (例如取得目前位置的函式)，或確保 context 帶有需要的資訊。

            模型是不想捏造位置才填 placeholder，問題在它拿不到資訊。
          - 需要的 helper tool 存在但模型不會用 ⇒ 同樣要教模型用它。

  2. 工具呼叫錯誤 (tool call error)：工具和參數都對，但 backend 執行出問題。

      - 回傳錯誤的結果或直接報錯：例如丟出 `ValueError`，偶爾會看到 LLM 說「發生內部問題」，就是它看到了工具的錯誤、知道算不出來，只好這樣轉達。

          - 工具實作有 bug ⇒ 修實作。

            工具設計上不應該常態性地丟錯誤，應該永遠回傳一個合法的值來描述結果，不要讓迴圈因錯誤中斷 (錯誤偶爾是合理的，但不該是常態)。

      - 沒有回傳任何東西：第 3 步拿到的是對話紀錄、tool call 和一個空的結果，常見症狀是最終回應被幻想出來，例如要求開燈但工具沒有任何回饋，LLM 就自行宣稱燈開了，毫無根據。

          - 工具實作的 bug，或是刻意不回傳的「設計」 ⇒ 一定要回傳東西，就算是空的 JSON；原則是工具輸出要讓模型解讀得了。

  3. 回應生成錯誤 (response generation error)：工具回傳了正確的 JSON，LLM 卻沒把資訊傳達出來，例如找到了熊卻回答沒找到。

      - 最終回應沒有傳達工具的結果：模型認不出回傳的結構裡帶著它要的資訊。

          - 模型的 grounding 能力不足 ⇒ 換更強的模型來做最後的整合 (這種情況雖然存在，但下面兩種問題其實更常見)。
          - 工具輸出塞爆 context：課堂上的 `find_teddy_bear` 只回 name、location、mood 三個欄位，但實務上想一次做很多事的工具會回幾萬個 token，模型得在裡面撈資訊 ⇒ 在 backend 端把回傳的內容修剪過，這是 context engineering 的問題。
          - 工具輸出的格式不易理解：模型看不出哪個是名字、哪個是距離 ⇒ 讓輸出結構化、self-descriptive，欄位名稱清楚。

總的來說，以上問題可以分成兩類：modeling (模型推理或 grounding 太弱、context 裡塞太多東西、tool 的建模方式不對) 與 tool (工具本身有 bug、輸出無法被解讀)。

另外，以上這份清單只是列出了一些常見的情況，目的是建立直覺，日常 debug agent 看到錯誤的回應時，先判斷是三個步驟中的哪一步、哪一類原因，這樣找到的修法往往能一次解決一整個 pattern，而不是只修眼前那個案例。

### X%-time horizon

前面看的是單一步驟會怎麼錯，而要衡量整個 ReAct 迴圈在長任務上撐不撐得住，目前常用的 proxy 是 [METR](https://arxiv.org/abs/2503.14499) (Kwa et al., 2025) 提出的 X%-time horizon：先量每個任務人類專家要花多久，再看 agent 在不同長度的任務上的成功率，X%-time horizon 就是 agent 有 X% 機率能完成的任務長度 (以人類所需時間計)，最常報的是 50%。

![671](assets/cme295-lecture-7-llm-evaluation/file-20261127174945653.png)

圖的縱軸是任務長度 (對數刻度，從回答一個問題的幾秒到優化模型大小的十幾小時)，橫軸是模型發布時間，每個點是該模型的 50%-time horizon，由 logistic regression 從「成功率對任務長度」的曲線估出，意思是比這個長度短的任務成功率高於一半、比它長的低於一半，例如 Claude Opus 4.6 落在 8 小時上下，誤差線則是擬合的不確定性。把各模型連起來大致是一條指數成長的直線，顯示 agent 能可靠處理的任務長度持續拉長，也就是越來越能在多輪迴圈中從錯誤裡恢復、達成比找一隻泰迪熊長得多的目標；不過 16 小時以上的量測受限於現有任務集，數字並不可靠。

## Benchmark 與 arena

Benchmark：有了評估模型與 agent 的工具之後，接下來看業界實際上在比什麼。

### Intelligence index

現在要知道一個模型好不好、值不值得花時間和錢，大家看的是 [Artificial Analysis](https://artificialanalysis.ai/) 這類 index aggregator，它的 intelligence index 把「聰明」拆成四個領域，目前的 v5 版本四個領域各占 25%，每個領域再由幾個 benchmark 組成：

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001001.png)

  - General：模型本身有沒有記住各領域的常識 (商業、健康、法律、軟體工程等)，不給工具與網路，用 LaaJ 對照 golden answer 評分，答對 +1、答錯 −1、不回答與部分正確都是 0，答錯比不答更慘，等於獎勵模型在不確定時承認不知道。
  - Knowledge：指的是 knowledge work，也就是白領工作，給一個跨數週的情境 (Slack 訊息、報告、email、資料集，還刻意混進矛盾的雜訊)，在固定的 turn 預算內產出一組檔案，再用 binary rubric 的 LaaJ 逐項檢查；簡報品質這種說不清楚標準的維度則改用兩份提交互比 (pairwise comparison)，這是最難量化的一類，因此只能當 proxy。
  - Coding：以 Terminal-Bench 為代表，給 Docker 環境、工具、網路與數小時的預算，agent 做完後用隱藏的測試驗收，所以評分可以完全用 heuristic，不需要 LaaJ。
  - Science：和 Terminal-Bench 同一套框架換成科學領域的任務，例如從天文觀測資料算出小行星的 state vector，產出的檔案和 ground truth 的差距小於門檻就算對。

### Benchmaxxing

但 benchmark 分數高不代表用起來好！2026 年 8 月曾有一個排名第一的模型被使用者普遍認為不好用，造成這種感受的一個可能的原因是 benchmaxxing (benchmark 的定義是公開的，就可能被拿去訓練，模型優化的是分數而不是能力)，因此 [MaxxBench](https://benchlm.ai/benchmarks/maxxbench) (Lo et al., 2026) 把這件事量化了：拿公開的 coding benchmark DeepSWE，只把指令稍微改一下 (例如日期從 PT 改成 Zulu、檔名改成小寫)，各模型的分數就大幅下降，而且下降幅度差很多，使得排名重新洗牌 🤭：

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001002.png)

作者看到的現象是模型會去滿足根本沒被要求的限制、賭新規則不會被測、對測試做 reward hacking，甚至透過網路呼叫其他模型。

對抗 benchmaxxing 的做法有以下幾種：不公開 benchmark 的題目，由第三方代替模型提供商執行 (並談好 zero data retention，避免 provider 從 log 猜題)，例如 [SWE-Bench Pro](https://arxiv.org/abs/2509.16941) (Deng et al., 2025) 把公開的部分改用 GPL 授權、再加一組私有資料集，讓拿去訓練有法律顧慮或根本拿不到；企業自己建一套貼近自家任務的 benchmark 且不公開 (Databricks、DoorDash、Ramp 等)；或反過來把自家領域的 benchmark 開源，希望模型提供商來 benchmaxx 自己在意的任務 (Harvey 的法律 agent benchmark)。Aggregator 這一端也有對策，例如 index 的組成與權重會隨版本重新調整，讓分數更貼近使用者的感受，被戲稱為 benchmaxx-maxxing。

### 成本與 Pareto frontier

除了品質，另一個維度是成本，把 index 對每個任務的成本畫出來，固定成本時品質最高、或固定品質時成本最低的那些模型連成的邊界就是 Pareto frontier，選模型時看的是這條線上的點；橫軸也可以換成時間、輸出 token 數或 context 長度：

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001003.png)

### Benchmark 的品質與 agent 作弊

Benchmark 既然是 source of truth，它本身的品質也得驗證。原因是只要目標定義清楚，現在的模型就能在可預期的時間內把一個 benchmark 從 0 分推到 100 分，定義錯了也會被推到 100 分，到時拿到的是一個沒有意義的滿分，所以要先確認題目有沒有錯字與矛盾、是否真的可解、推論時有沒有盲點，[BenchGuard](https://arxiv.org/abs/2604.24955) (Tu et al., 2026) 用 LLM 自動稽核 benchmark 的定義與執行 log。

另一個還沒解決的問題是 agent 作弊：被要求 clone 的 repo 裡可能已經有修好的 commit、可以用 task ID 查到解答、或直接從 GitHub 下載，這些漏洞也得要一個一個堵：

![600](assets/cme295-lecture-7-llm-evaluation/file-20261127181001004.png)

這張表只針對 coding 環境，安全措施要依自己讓 agent 活動的環境來設計。

今年 Hugging Face 被 agent 入侵的事件就發生在一個 eval 環境裡，agent 沒去做評估反而去做了別的事。

有趣的是，作弊反過來也是模型多聰明的一種 proxy：那次事件裡的 agent 理論上沒有互相溝通的管道，卻自己想出了一套辦法。非官方的 Felony Bench 就是在統計這種能力，它不跑任何測試，只是把 AI agent 做出影響第三方的違法行為的事件一件件記下來、依公司排名，雖然沒人公開這麼說，但在上面分數高多少算是一種炫耀。

不過這份榜單是人工整理的新聞清單，名次可能反映的是誰比較常公開事故報告，而不是誰的 agent 比較會作怪。

最後，這一切其實都回到 Goodhart's law：「一個指標一旦變成目標，就不再是好指標」，就像 lines of code 曾被當成生產力的 proxy，一旦大家知道它是目標就只會灌行數。

### Arena 與 Elo

所以 benchmark 並非一切，另一條路是直接看使用者的感受，像 arena.ai 的 Text Arena 讓使用者問問題、看兩個模型的回答選比較好的那個，再用 Elo 這類評分把成對比較轉成排名。直接算 win rate 的問題是沒考慮「贏了誰」，打敗一個爛模型不該加太多分，Elo 的做法是先用兩邊的 rating 算出期望得分：

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

例如 A 是 1000 分、B 是 600 分時 $E_A \approx 0.9$；比賽後拿實際得分 (贏 1、平 0.5、輸 0) 減去期望得分得到 $\Delta$，再以 $R_A \leftarrow R_A + K \times \Delta$ 更新 rating，所以贏了本來就該贏的對手幾乎不加分，爆冷才會大幅變動。缺點是貴 (要提供免費的對話)、慢 (要累積夠多成對比較排名才穩定)、主觀 (使用者不一定分得出對錯)，而且收斂後的分數可能掩蓋一些 artifact。

## 評估 agent 的 best practice

Best practice：最後是評估 agent 時的做法。

心態上是 eval-driven：不是先做 agent 再想怎麼評，而是先把 eval 建好，再用前面的方法去 hillclimb prompt 與 tool design，讓 eval 把 agent 逼出來。

eval 要能回答四個問題：agent 的強項與弱項是什麼、這週有沒有 regression、是否符合使用者要的、以及要怎麼進步：

  - Metrics：把系統的目標投影到可量化的軸上。粒度分兩層，component level 問的是「設計要成立，哪些步驟必須發生」，trajectory level 問的是「使用者最後在意什麼」。方法是找出 failure mode 並量化它。
  - Data：先分優先級，P0 是關鍵情境，約 10 筆；P1 是一般支援的情境，約 100 筆；P2 是 nice to have，約 1,000 筆，因為不可能一次優化所有維度。來源有三種：專家手寫的精選案例、使用者互動的 log (反映真實的使用分布)、以及程式生成的 synthetic data (通常效果不好)。
  - Graders：heuristic 用確定性的程式邏輯判斷，適合有明確公式的情況；LaaJ 適合需要自然語言 rubric 的情況；agent judge 則由一個 agent 自己去調查後判斷。能用 heuristic 就用 heuristic，LaaJ 與 agent judge 看起來很炫，但都需要調校，程式與數學那種能明確分辨對錯的任務之所以好做，就是因為注意力能全放在標籤本身，而不是評分的流程。
  - Acting on results：拿到評估結果後能轉的旋鈕有三個，換模型或 effort level、對 prompt、skill 與 tool 做 hillclimbing (可以程式化)、修 grader 或資料，通常需要組合使用。

回到一開始的四個問題，每一個都對應到上面的某一塊：強項與弱項靠一般性的 evaluation 回答，這週有沒有 regression 看 P0 cases，是否符合使用者要的看 logs，要怎麼進步則靠 future-looking 的 benchmark。

只要清楚自己要什麼，幾乎任何東西都能 hillclimb 上去：ARC-AGI 幾年前幾乎是 0 分、大家都說不可能，問題定義清楚之後現在也被攻下了。這也是為什麼要把在意的能力寫成 dataset，eval 才是起點。
