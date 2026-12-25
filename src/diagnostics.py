"""補充診斷：相同超參數的對照、隨機與按電影分 fold 的差距、標記前後的字詞意義、預測改變的影評。

這裡會直接看測試集，只用來解釋結果，不用來選模型。要先跑 imdb.py。
"""
from collections import Counter

import numpy as np

from imdb import load_predictions
from pipeline import (MARK, MODELS, NO_LIMIT, count_matrix, count_vectorizer, cross_validate, load_imdb, make_splits,
                      preprocess, save_csv, save_json, tfidf, tokenize)

WORDS = ["recommend", "worth", "funny", "good", "bad"]


def same_parameters(train_tokens, test_tokens, y_train, y_test):
    rows = []
    for name, options in (("baseline", {}), ("stop", {"stop": "standard"}),
                          ("stop_keep_negation", {"stop": "keep_negation"}),
                          ("not_stop", {"stop": "standard", "limit": NO_LIMIT}), ("not", {"limit": NO_LIMIT})):
        vectorizer = count_vectorizer(1)
        train = vectorizer.fit_transform(" ".join(d) for d in preprocess(train_tokens, **options))
        test = vectorizer.transform(" ".join(d) for d in preprocess(test_tokens, **options))
        a, b = tfidf(train, test)
        for model, (make, grid) in MODELS.items():
            for value in grid:
                accuracy = np.mean(make(value).fit(a, y_train).predict(b) == y_test)
                rows.append({"config": name, "model": model, "param": value, "acc": round(float(accuracy), 5)})
    return rows


def fold_gap(train_tokens, y, movies):
    counts = count_matrix(preprocess(train_tokens), 1)
    result = {}
    for label, groups in (("random", None), ("by_movie", movies)):
        scores = cross_validate(counts, y, make_splits(y, groups))
        result[label] = {m: {str(v): round(float(x), 4) for v, x in zip(MODELS[m][1], s, strict=True)}
                         for m, s in scores.items()}
    return result


def positive_share(train_tokens, y):
    rows = []
    for label, limit in (("before", None), ("after", NO_LIMIT)):
        documents = [set(d) for d in preprocess(train_tokens, stop="standard", limit=limit)]
        for word in WORDS + ([MARK + w for w in WORDS] if limit else []):
            contains = np.array([word in d for d in documents])
            rows.append({"marking": label, "word": word, "reviews": int(contains.sum()),
                         "positive_share": round(float(y[contains].mean()), 4)})
    return rows


def marking_and_labels(train_tokens, y, least=100):
    """標記之後，沒被否定的字是不是整體更偏正面？看所有出現在至少 least 則訓練影評的字。"""
    share = {}
    for label, limit in (("before", None), ("after", NO_LIMIT)):
        seen, positive = Counter(), Counter()
        for document, is_positive in zip(preprocess(train_tokens, stop="standard", limit=limit), y, strict=True):
            words = set(document)
            seen.update(words)
            if is_positive:
                positive.update(words)
        share[label] = {w: (n, positive[w] / n) for w, n in seen.items()}
    words = [w for w, (n, _) in share["before"].items() if n >= least]
    marked = np.array([sum(t.startswith(MARK) for t in d) for d in preprocess(train_tokens, limit=NO_LIMIT)])
    total = np.array([len(d) for d in preprocess(train_tokens)])
    return {
        "words": len(words),
        "positive_share_rises": sum(share["after"][w][1] > share["before"][w][1] for w in words),
        "positive_share_falls": sum(share["after"][w][1] < share["before"][w][1] for w in words),
        "tokens_marked_in_positive_reviews": round(float(marked[y == 1].sum() / total[y == 1].sum()), 4),
        "tokens_marked_in_negative_reviews": round(float(marked[y == 0].sum() / total[y == 0].sum()), 4),
    }


def changed_predictions(test_ids):
    saved = load_predictions()
    right = {c: {m: saved[c][m] == saved[c]["y"] for m in MODELS} for c in ("stop-uni", "not_stop-uni", "not5_stop-uni")}
    both = {c: r["NB"] & r["SVM"] for c, r in right.items()}
    neither = {c: ~r["NB"] & ~r["SVM"] for c, r in right.items()}
    fixed, broken = neither["stop-uni"] & both["not_stop-uni"], both["stop-uni"] & neither["not_stop-uni"]
    return {
        "fixed_by_marking": [test_ids[i] for i in np.flatnonzero(fixed)],
        "broken_by_marking": [test_ids[i] for i in np.flatnonzero(broken)],
        "broken_then_repaired_by_limit_5": int(np.sum(broken & both["not5_stop-uni"])),
        "fixed_and_still_correct_with_limit_5": int(np.sum(fixed & both["not5_stop-uni"])),
    }


def main():
    data = load_imdb()
    train_tokens, test_tokens = ([tokenize(r[1]) for r in data[s]] for s in ("train", "test"))
    y_train, y_test = (np.array([r[2] for r in data[s]]) for s in ("train", "test"))
    save_csv("diagnostic_same_parameters.csv", same_parameters(train_tokens, test_tokens, y_train, y_test))
    save_json("diagnostic_fold_gap.json", fold_gap(train_tokens, y_train, data["movie"]))
    save_csv("diagnostic_words.csv", positive_share(train_tokens, y_train))
    save_json("diagnostic_marking_and_labels.json", marking_and_labels(train_tokens, y_train))
    save_json("diagnostic_changed_reviews.json", changed_predictions([r[0] for r in data["test"]]))


if __name__ == "__main__":
    main()
