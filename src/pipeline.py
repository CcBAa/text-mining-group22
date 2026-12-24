"""共用流程：讀資料、前處理、TF-IDF、選超參數、統計檢定。"""
import csv
import json
import os
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SRC = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_DIR", SRC.parent / "data"))
RESULTS = Path(os.environ.get("RESULTS_DIR", SRC.parent / "results"))
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

SEED = 22
WORKERS = int(os.environ.get("WORKERS", 2))
MIN_DF = 2
NO_LIMIT = 10**9
MARK = "NOT_"

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)*|[^\sa-z0-9]")
WORD = re.compile(r"[a-z0-9]")
SCOPE_END = set(".,;:!?()\"")
NEGATIONS = {"not", "no", "nor", "never", "neither", "none", "nobody",
             "nothing", "nowhere", "cannot", "without"}

MODELS = {
    "NB": (lambda alpha: MultinomialNB(alpha=alpha), [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]),
    "SVM": (lambda C: LinearSVC(C=C, random_state=SEED), [0.03, 0.1, 0.3, 1.0, 3.0]),
}


def load_imdb():
    """回傳 {"train": [(id, 內文, 標籤)], "test": [...], "movie": 每則訓練影評的電影編號}。"""
    path = DATA / "aclImdb_v1.tar.gz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(IMDB_URL, partial)
        partial.rename(path)
    data, urls = {"train": [], "test": []}, {}
    review = re.compile(r"aclImdb/(train|test)/(pos|neg)/(\d+_\d+)\.txt$")
    url_list = re.compile(r"aclImdb/train/urls_(pos|neg)\.txt$")
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if hit := url_list.match(member.name):
                urls[hit[1]] = tar.extractfile(member).read().decode("utf-8").splitlines()
            elif hit := review.match(member.name):
                text = tar.extractfile(member).read().decode("utf-8")
                data[hit[1]].append((f"{hit[2]}/{hit[3]}", text, int(hit[2] == "pos")))
    for split in ("train", "test"):
        data[split].sort()
        assert len(data[split]) == 25000 and sum(r[2] for r in data[split]) == 12500
    data["movie"] = []
    for name, _, _ in data["train"]:
        label, number = name.split("/")
        # urls_pos.txt 第 i 行對應編號 i 的影評
        data["movie"].append(re.search(r"tt\d+", urls[label][int(number.split("_")[0])])[0])
    return data


def tokenize(text):
    text = text.lower().replace("<br />", " ").replace("\u2019", "'").replace("\u0092", "'")
    return TOKEN.findall(text)


def is_negation(token):
    return token in NEGATIONS or token.endswith("n't")


def mark_negation(tokens, limit=NO_LIMIT, is_cue=is_negation, ends_scope=SCOPE_END.__contains__, is_word=WORD.search):
    """否定詞之後的字加上 NOT_，標滿 limit 個字或遇到標點就停。"""
    out, left = [], 0
    for token in tokens:
        if ends_scope(token):
            left = 0
        elif is_cue(token):
            left = limit
        elif left > 0 and is_word(token):
            token = MARK + token
            left -= 1
        out.append(token)
    return out


def load_stopwords():
    """回傳 (NLTK 3.10.4 英文停用詞, 同一份清單去掉否定詞)。"""
    standard = set((SRC / "stopwords_en.txt").read_text(encoding="utf-8").split())
    return standard, {w for w in standard if not is_negation(w)}


def make_normalizer(kind):
    if kind == "stem":
        from nltk.stem import PorterStemmer
        normalize = PorterStemmer().stem
    elif kind == "lemma":
        import nltk
        nltk.download("wordnet", quiet=True)
        from nltk.stem import WordNetLemmatizer
        lemmatize = WordNetLemmatizer().lemmatize

        def normalize(word):
            return lemmatize(lemmatize(word, "n"), "v")
    else:
        raise ValueError(f"未知的詞形處理：{kind}")
    cache = {}

    def cached(token):
        if token not in cache:
            marked = token.startswith(MARK)
            cache[token] = MARK + normalize(token[len(MARK):]) if marked else normalize(token)
        return cache[token]
    return cached


def preprocess(token_lists, stop=None, limit=None, punct=False, norm=None):
    """stop：None、"standard" 或 "keep_negation"；limit：None 表示不標記否定。"""
    standard, keep_negation = load_stopwords()
    stopwords = {None: set(), "standard": standard, "keep_negation": keep_negation}[stop]
    normalize = make_normalizer(norm) if norm else None
    documents = []
    for tokens in token_lists:
        if limit is not None:
            # 標記範圍靠標點和停用詞判斷，所以要在刪除之前做
            tokens = mark_negation(tokens, limit)
        tokens = [t for t in tokens
                  if (punct or WORD.search(t)) and t.removeprefix(MARK) not in stopwords]
        documents.append([normalize(t) for t in tokens] if normalize else tokens)
    return documents


def count_vectorizer(ngram):
    return CountVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, ngram), dtype=np.int32)


def count_matrix(documents, ngram):
    return count_vectorizer(ngram).fit_transform(" ".join(d) for d in documents)


def document_frequency(counts):
    return np.bincount(counts.indices, minlength=counts.shape[1])


def tfidf(train_counts, test_counts):
    """字典門檻與 IDF 只由 train_counts 決定。"""
    columns = np.flatnonzero(document_frequency(train_counts) >= MIN_DF)
    transformer = TfidfTransformer()
    return transformer.fit_transform(train_counts[:, columns]), transformer.transform(test_counts[:, columns])


def make_splits(y, groups=None, folds=10, seed=SEED):
    if groups is None:
        return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))
    return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(y, y, groups))


def cross_validate(counts, y, splits, weigh=tfidf):
    """回傳每個分類器在各超參數下的平均驗證準確率。"""
    scores = {name: np.zeros(len(grid)) for name, (_, grid) in MODELS.items()}
    for train, valid in splits:
        a, b = weigh(counts[train], counts[valid])
        for name, (make, grid) in MODELS.items():
            for i, value in enumerate(grid):
                scores[name][i] += np.mean(make(value).fit(a, y[train]).predict(b) == y[valid]) / len(splits)
    return scores


def tune_and_predict(train_counts, y, test_counts, splits, weigh=tfidf):
    """用交叉驗證選超參數，整份訓練資料重訓後預測測試資料。"""
    scores = cross_validate(train_counts, y, splits, weigh)
    a, b = weigh(train_counts, test_counts)
    result = {}
    for name, (make, grid) in MODELS.items():
        best = int(scores[name].argmax())
        result[name] = {"param": grid[best], "cv": float(scores[name][best]),
                        "pred": make(grid[best]).fit(a, y).predict(b)}
    return result


def nested_predict(counts, y, groups=None, seed=SEED):
    """外層 10-fold 讓每筆資料各被預測一次，超參數在外層訓練部分內用 5-fold 選。"""
    predictions = {name: np.zeros(len(y), int) for name in MODELS}
    for train, test in make_splits(y, groups, 10, seed):
        inner = make_splits(y[train], None if groups is None else groups[train], 5, seed)
        result = tune_and_predict(counts[train], y[train], counts[test], inner)
        for name in MODELS:
            predictions[name][test] = result[name]["pred"]
    return predictions


def mcnemar(correct_a, correct_b):
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    p = binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def holm(p_values):
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(np.argsort(p_values, kind="stable")):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def compare(correct, pairs):
    """correct[設定][分類器] 是布林陣列；所有比較一起做 Holm 校正。"""
    rows = []
    for a, b in pairs:
        for model in MODELS:
            only_a, only_b, p = mcnemar(correct[a][model], correct[b][model])
            size = len(correct[a][model])
            rows.append({"A": a, "B": b, "model": model, "diff_pp": round((only_b - only_a) / size * 100, 3),
                         "only_A_correct": only_a, "only_B_correct": only_b, "p": p})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        # 只留 6 位有效數字，不同版本的 SciPy 才會存出相同的檔案
        row["p"], row["p_holm"] = float(f"{row['p']:.6g}"), float(f"{adjusted:.6g}")
    return rows


def save_csv(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(name, value):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
