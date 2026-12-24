# Does Cleaning Help or Hurt?

文字探勘初論（2026 秋）第 22 組期末專題：文字前處理對影評情感分類的影響。

**問題**：做情感分類前，大家習慣先刪停用詞、標點，再做詞形還原。這些清理到底是幫忙，還是幫倒忙？

**結論**：不要把清理當成預設步驟。Naive Bayes 配長影評的單字時，刪停用詞有幫助；SVM 加了 bigram 之後，刪停用詞反而有害。我們推薦的做法是停用詞全部留著、加 bigram，再把否定詞後面最多 5 個字標上 `NOT_`，SVM 準確率 90.94%。

## 結果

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

### 2. 消融：從推薦的做法一次改一件事

起點是 NB 87.69%、SVM 90.94%。數字是準確率變化（百分點），`*` 表示 McNemar 檢定經 Holm 校正後顯著。

| 改動 | NB | SVM |
|---|---|---|
| 拿掉 bigram | −3.49* | −1.23* |
| 刪標準停用詞 | −0.05 | −0.60* |
| 刪停用詞、保留否定詞 | −0.16 | −0.55* |
| 拿掉否定標記 | −0.48* | −0.34* |
| 改回一路標到標點 | −0.35* | −0.10 |
| 多保留標點 | +0.07 | +0.04 |
| 多做 stemming | −0.11 | −0.05 |

![消融結果](figures/ablation.png)

### 3. TF-IDF 已經壓低停用詞，還需要刪嗎

只用單字。「佔向量」是停用詞佔每則影評向量的平方和，取平均；準確率是不刪 → 刪停用詞，`*` 表示差異顯著。

| 權重公式 | 停用詞佔向量 | NB | SVM |
|---|---|---|---|
| 只算詞頻 | 74.3% | 83.96 → 84.92* | 88.59 → 88.43 |
| 課堂的 log(N/df) | 5.2% | 83.27 → 84.30* | 89.03 → 88.85 |
| scikit-learn 預設 | 19.5% | 83.19 → 84.37* | 88.70 → 88.70 |

停用詞的權重被壓低後，SVM 刪不刪都沒差，Naive Bayes 還是刪掉比較好。線性模型的判斷是每個字投票的總和：在 Naive Bayes 裡，停用詞的票把 320 則翻對、565 則翻錯；在 SVM 裡是 798 則翻對、552 則翻錯。

### 4. 換資料，結論還成立嗎

- **短評**（Rotten Tomatoes，10,662 句，單字）：刪停用詞讓 NB −0.88、SVM −1.44。
- **中文**（PTT 電影版，870 篇，抽樣 10 次平均，單字）：刪停用詞讓 SVM −2.10，加標記補回 +1.26。
- **資料量**（IMDb 1,000 到 25,000 則）：SVM＋bigram 刪停用詞的影響從 +0.10 變成 −0.99。

## 小工具

`python demo.py` 會在自己的電腦開一個網頁。貼上英文影評，就能比較兩種清理方式留下哪些字、兩個分類器怎麼判斷。

![小工具畫面](figures/demo.png)

## 做法重點

- 特徵是 TF-IDF，分類器是 Multinomial Naive Bayes 和線性 SVM。
- 超參數只用訓練資料的交叉驗證選；字典和 IDF 在每個 fold 內重算。
- 同一部電影的影評放在同一個 fold。隨機分的話，驗證分數會虛高（86.4%，實際測試 83.2%）。
- PTT 資料從 2013 年第四季起全是負雷，所以只取之前的文章，每季好壞各半。

## 資料夾

| 檔案 | 內容 |
|---|---|
| `src/pipeline.py` | 共用流程：前處理、TF-IDF、選超參數、統計檢定 |
| `src/imdb.py`、`imdb_tests.py` | IMDb 所有設定的準確率、檢定、消融 |
| `src/scope.py` | 否定標記該標幾個字 |
| `src/stopword_role.py` | 權重公式和停用詞的關係 |
| `src/diagnostics.py` | 補充診斷與錯誤分析 |
| `src/short.py`、`curve.py` | 短評、資料量 |
| `src/chinese_data.py`、`chinese.py` | PTT 中文實驗 |
| `src/demo.py`、`demo.html` | 小工具 |
| `src/test_*.py` | 自動測試 |
| `results/` | 所有結果；`imdb_accuracy.csv` 是總表 |

設定名稱的意思：`stop` 是刪停用詞，`keep_negation` 是保留否定詞，`not` 是標到標點為止，`not5` 是最多標 5 個字，`uni`／`bi` 是單字／加 bigram。推薦的做法是 `not5-bi`。

## 怎麼跑

需要 Python 3.10 到 3.13。

```bash
pip install -r requirements.txt
cd src
python -m pytest       # 自動測試
python imdb.py         # 第一次會自動下載 IMDb
python imdb_tests.py
python scope.py
python diagnostics.py
python curve.py
python stopword_role.py
python figures.py
python demo.py         # 小工具，打開 http://localhost:8000
```

`python imdb.py not5-bi` 可以只跑一個設定。用 2 個核心全部跑完大約 55 分鐘；記憶體夠的話，可以用環境變數 `WORKERS` 調高同時執行的數量。

短評和中文的資料不放在這個 repo，要自己下載到 `data/`：

- `short.py`：Hugging Face 的 `cornell-movie-review-data/rotten_tomatoes`，存成 `data/rt_train.parquet`、`rt_validation.parquet`、`rt_test.parquet`。
- `chinese.py`：[johannchu/PTT_movie_review](https://github.com/johannchu/PTT_movie_review) 的兩個 zip 和 [jieba](https://github.com/fxsjy/jieba) 的 `extra_dict/dict.txt.big` 放在 `data/ptt/`；[goto456/stopwords](https://github.com/goto456/stopwords) 的四個 txt 放在 `data/ptt/stopwords/`。

## 資料來源

- Maas et al. 2011. Learning Word Vectors for Sentiment Analysis. ACL-HLT.
- Pang and Lee. 2005. Seeing Stars. ACL.
- Chu et al. 2016. Sentiment Analysis on Chinese Movie Review with Distributed Keyword Vector Representation. TAAI.
