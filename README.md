# Does Cleaning Help or Hurt?

文字探勘初論（2026 秋）第 22 組期末專題：文字前處理對影評情感分類的影響。

**問題**：做情感分類前，大家習慣先刪停用詞、標點，再做詞形還原。這些清理到底是幫忙，還是幫倒忙？

**結論**：不要把清理當成預設步驟。長影評只用單字時，刪停用詞對 Naive Bayes 有幫助，對 SVM 沒有差別；加了 bigram 之後，SVM 刪停用詞反而變差。我們推薦的做法（下面叫「完整做法」）是停用詞全部留著、加 bigram，再把否定詞後面最多 5 個字標上 `NOT_`，IMDb 上 SVM 準確率 90.94%。換到短評，刪停用詞對兩個分類器都有害；換到中文 PTT，SVM 一樣變差，Naive Bayes 的差距則不穩定。bigram 在 PTT 上對 SVM 沒有明顯幫助，所以換資料要重新驗證。

## 結果

除了特別說明，`*` 都表示 McNemar 檢定經 Holm 校正後 p < 0.05。

### 1. 十一組前處理（IMDb，測試準確率 %）

| 前處理 | NB | SVM | NB＋bigram | SVM＋bigram |
|---|---|---|---|---|
| Baseline（不刪字） | 83.19 | 88.70 | 87.21 | 90.61 |
| 刪停用詞 | 84.37 | 88.70 | 86.81 | 89.62 |
| 刪停用詞、保留否定詞 | 84.04 | 88.83 | 86.88 | 89.97 |
| `NOT_` 標記＋刪停用詞 | 85.44 | 89.29 | 87.46 | 90.13 |
| 保留標點 | 83.03 | 88.78 | | |
| Stemming | 82.56 | 88.46 | | |
| Lemmatization | 82.70 | 88.65 | | |

![各步驟跟 baseline 的差距](figures/steps.png)

### 2. 消融：從完整做法一次改一件事

第一列是完整做法的準確率（%），其他列是準確率變化（百分點）。短評和 PTT 只跑三個主要改動；PTT 是 10 次抽樣的平均，沒有做檢定。

| 改動 | IMDb NB | IMDb SVM | 短評 NB | 短評 SVM | PTT NB | PTT SVM |
|---|---|---|---|---|---|---|
| 完整做法 | 87.69 | 90.94 | 79.24 | 78.38 | 76.56 | 80.76 |
| 拿掉 bigram | −3.49* | −1.23* | −0.41 | −0.29 | −1.77 | +0.29 |
| 刪標準停用詞 | −0.05 | −0.60* | −1.55* | −1.19* | −1.46 | −1.62 |
| 刪停用詞、保留否定詞 | −0.16 | −0.55* | | | | |
| 拿掉否定標記 | −0.48* | −0.34* | −0.63 | −0.29 | −0.83 | −0.17 |
| 改回一路標到標點 | −0.35* | −0.10 | | | | |
| 多保留標點 | +0.07 | +0.04 | | | | |
| 多做 stemming | −0.11 | −0.05 | | | | |

![消融結果](figures/ablation.png)

一次改一件事看不出這幾個做法怎麼互相影響，所以再把標記、停用詞、bigram 三個選擇的八種組合兩兩比較（IMDb 準確率變化，百分點）。這張表的 `*` 用最嚴格的算法：IMDb 各設定之間的 64 個比較全部放在一起校正。

| 改動 | 其他設定 | NB | SVM |
|---|---|---|---|
| 加 `NOT_` 標記（5 個字） | 單字、不刪字 | +1.00* | +1.01* |
| | 單字、刪停用詞 | +1.37* | +0.74* |
| | bigram、不刪字 | +0.48* | +0.34* |
| | bigram、刪停用詞 | +0.83* | +0.72* |
| 刪停用詞 | 單字、不標記 | +1.18* | +0.00 |
| | 單字、標記 | +1.54* | −0.26 |
| | bigram、不標記 | −0.40 | −0.99* |
| | bigram、標記 | −0.05 | −0.60* |
| 加 bigram | 不刪字、不標記 | +4.02* | +1.91* |
| | 不刪字、標記 | +3.49* | +1.23* |
| | 刪停用詞、不標記 | +2.44* | +0.91* |
| | 刪停用詞、標記 | +1.90* | +0.89* |

標記和 bigram 每次都有幫助，但功能有一部分重疊：不刪字時，加了 bigram，標記的好處從 1.00、1.01 降到 0.48、0.34，兩個下降都顯著（`imdb_interactions.csv`）。對 SVM 來說，有 bigram 的時候，留著停用詞才有顯著的好處。

### 3. TF-IDF 已經壓低停用詞，還需要刪嗎

只用單字。「佔向量」是停用詞佔每則影評向量的平方和，取平均；準確率是不刪 → 刪停用詞。

| 權重公式 | 停用詞佔向量 | NB | SVM |
|---|---|---|---|
| 只算詞頻 | 74.3% | 83.96 → 84.92* | 88.59 → 88.43 |
| 課堂的 log(N/df) | 5.2% | 83.27 → 84.30* | 89.03 → 88.85 |
| scikit-learn 預設 | 19.5% | 83.19 → 84.37* | 88.70 → 88.70 |

三種公式的結論一樣：Naive Bayes 刪掉比較好；SVM 刪不刪都沒有顯著差別，連完全不壓低停用詞的「只算詞頻」也是。

線性模型的判斷是每個字投票的總和。在 Naive Bayes 裡，停用詞的票把 320 則翻對、565 則翻錯；在 SVM 裡是 798 則翻對、552 則翻錯。這些變化大多只是判斷門檻被移動：如果留下停用詞票數的平均、只拿掉每則影評之間的差別，NB 是 83.08%（原本 83.19%），SVM 是 88.44%（原本 88.70%）。

課堂的 Naive Bayes 直接用詞頻，沒有 IDF，也沒有把向量長度正規化。換成這種算法，單字刪停用詞的幫助更大（81.98 → 84.44*），而且加了 bigram 還是有幫助（85.80 → 86.25*），這點跟 TF-IDF 不同。

完整做法換公式：只算詞頻時 SVM −0.66*；用課堂的公式 SVM +0.22，到 91.16%，在這四個檢定裡顯著（p = 0.036），但跟上面 64 個比較一起校正就不顯著（p = 0.30）。NB 的變化都不到 0.1。

### 4. 換資料，結論還成立嗎

- **短評**（Rotten Tomatoes，10,662 句，單字）：刪停用詞讓 NB −0.88*、SVM −1.44*。
- **中文**（PTT 電影版，870 篇，抽樣 10 次平均，單字）：刪停用詞讓 NB −1.55、SVM −2.47，加標記讓 SVM 補回 +1.01。影片講的 −2.1、+1.3 是舊版結果，當時簽名檔沒刪乾淨，片名也分得比較粗。
- **資料量**（IMDb 1,000 到 25,000 則）：SVM＋bigram 刪停用詞的影響從 +0.10 變成 −0.99。

## 小工具

在 `src/` 執行 `python demo.py`，再用瀏覽器打開 <http://localhost:8000>。貼上英文影評，就能比較兩種清理方式留下哪些字、兩個分類器怎麼判斷。第一次會先下載 IMDb、訓練模型。

![小工具畫面](figures/demo.png)

## 做法重點

- 特徵是 TF-IDF，分類器是 Multinomial Naive Bayes 和線性 SVM。
- 超參數只用訓練資料的交叉驗證選；字典和 IDF 在每個 fold 內重算。
- 同一部電影的影評放在同一個 fold。隨機分的話，驗證分數會虛高（NB 是 86.4%，實際測試 83.2%）。
- PTT 最後一篇好雷在 2013 年 8 月 12 日，之後全是負雷，模型光猜時間就能得分。所以只取 2013 年第三季以前的文章，每一季好壞各半，同一部電影放在同一個 fold。再把最後一篇好雷之後的負雷也拿掉，重做一次當對照（`chinese_cutoff_*.csv`）：SVM 的結論一樣（−3.80、+1.43），NB 的差距縮到 −0.25，不能當真。

## 資料夾

| 檔案 | 內容 |
|---|---|
| `src/pipeline.py` | 共用流程：前處理、TF-IDF、選超參數、統計檢定 |
| `src/stopwords_en.txt` | 英文停用詞清單（NLTK 3.10.4） |
| `src/imdb.py` | IMDb 所有設定的準確率和預測 |
| `src/imdb_tests.py` | IMDb 的檢定、消融、交互作用、否定詞分組 |
| `src/scope.py` | 否定標記該標幾個字 |
| `src/stopword_role.py` | 權重公式、停用詞的票 |
| `src/nb_counts.py` | Naive Bayes 改用詞頻的對照 |
| `src/diagnostics.py` | 補充診斷與錯誤分析 |
| `src/short.py`、`curve.py` | 短評、資料量 |
| `src/chinese_data.py`、`chinese.py` | PTT 中文實驗 |
| `src/figures.py`、`report_figures.py` | 這一頁的圖、書面報告的圖 |
| `src/demo.py`、`demo.html` | 小工具 |
| `src/test_*.py` | 自動測試 |
| `results/` | 所有結果；`imdb_accuracy.csv` 是總表，`imdb_test_*.csv` 是檢定 |

設定名稱的意思：

| 名稱 | 做法 |
|---|---|
| `baseline` | 轉小寫、去標點，不刪字 |
| `stop`、`stop_keep_negation` | 刪停用詞；刪停用詞但保留否定詞 |
| `not_stop`、`not5_stop` | 先標 `NOT_` 再刪停用詞：標到標點為止；最多標 5 個字 |
| `not`、`not5` | 只標 `NOT_`、不刪字 |
| `punct`、`stem`、`lemma` | 保留標點、stemming、lemmatization |
| `-uni`、`-bi`（短評和中文是 `-1`、`-2`） | 單字；單字加 bigram |

完整做法是 `not5-bi`。

## 怎麼跑

需要 Python 3.10 到 3.13。用 Python 3.10.12（SciPy 1.15.3）和 3.13.18（SciPy 1.18.1）各跑過一次，結果檔完全相同。

```bash
pip install -r requirements.txt
cd src
python -m pytest           # 自動測試
python imdb.py             # 第一次會自動下載 IMDb
python imdb_tests.py
python scope.py
python diagnostics.py
python curve.py
python stopword_role.py
python nb_counts.py
python short.py            # 要先準備短評資料，見下面
python chinese.py          # 要先準備 PTT 資料，見下面
python figures.py
python report_figures.py
python demo.py             # 小工具，打開 http://localhost:8000
```

`python imdb.py not5-bi` 可以只跑一個設定。IMDb 的部分用 2 個核心跑完大約一小時，中文的部分另外要二十多分鐘；記憶體夠的話，可以用環境變數 `WORKERS` 調高同時執行的數量。`lemma-uni` 會自動下載 WordNet，網路被擋的話要先自己執行 `nltk.download("wordnet")`。

短評和中文的資料不放在這個 repo，要自己下載到 `data/`：

- `short.py`：Hugging Face 的 `cornell-movie-review-data/rotten_tomatoes`，存成 `data/rt_train.parquet`、`rt_validation.parquet`、`rt_test.parquet`。
- `chinese.py`：[johannchu/PTT_movie_review](https://github.com/johannchu/PTT_movie_review) 的兩個 zip 和 [jieba](https://github.com/fxsjy/jieba) 的 `extra_dict/dict.txt.big` 放在 `data/ptt/`；[goto456/stopwords](https://github.com/goto456/stopwords) 的四個 txt 放在 `data/ptt/stopwords/`。

## 資料來源

- IMDb：Maas et al. 2011. Learning Word Vectors for Sentiment Analysis. ACL-HLT.
- 短評：Pang and Lee. 2005. Seeing Stars. ACL.
- PTT：Chu et al. 2016. Sentiment Analysis on Chinese Movie Review with Distributed Keyword Vector Representation. TAAI.
- 英文停用詞清單：[NLTK](https://www.nltk.org/) 的 stopwords 語料，原始來源是 [Snowball](https://snowballstem.org/)。

## AI 使用說明

程式、實驗、圖和文件有使用 Anthropic 的 Claude 協助。數字都由 `src/` 的程式算出，存在 `results/`，內容由組員負責。
