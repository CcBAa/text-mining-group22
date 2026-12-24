"""為什麼刪停用詞對兩個分類器的影響不同？只用 IMDb 單字特徵。

1. 換三種權重公式，看停用詞佔向量多少、刪掉後準確率差多少。
2. 線性模型的判斷是每個字投票的總和，把停用詞的票拿掉，看多少判斷會翻對或翻錯。
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.sparse import diags
from sklearn.preprocessing import normalize

from pipeline import (MIN_DF, MODELS, WORKERS, compare, count_vectorizer, document_frequency, load_imdb, load_stopwords,
                      make_splits, preprocess, save_csv, tfidf, tokenize, tune_and_predict)

IDF = {
    "term_frequency": lambda n, df: np.ones(len(df)),
    "course_formula": lambda n, df: np.log(n / df),
    "scikit_learn": lambda n, df: np.log((1 + n) / (1 + df)) + 1,
}


def weighting(idf):
    def weigh(train_counts, test_counts):
        frequency = document_frequency(train_counts)
        columns = np.flatnonzero(frequency >= MIN_DF)
        scale = diags(idf(train_counts.shape[0], frequency[columns]))
        return tuple(normalize((counts[:, columns] @ scale).tocsr()) for counts in (train_counts, test_counts))
    return weigh


def vectorize(train_tokens, test_tokens, stop=None):
    vectorizer = count_vectorizer(1)
    train = vectorizer.fit_transform(" ".join(d) for d in preprocess(train_tokens, stop=stop))
    test = vectorizer.transform(" ".join(d) for d in preprocess(test_tokens, stop=stop))
    is_stopword = np.isin(vectorizer.get_feature_names_out(), list(load_stopwords()[0]))
    return train, test, is_stopword[document_frequency(train) >= MIN_DF]


def run_formula(train_tokens, test_tokens, y_train, y_test, splits, formula, stop):
    train, test, is_stopword = vectorize(train_tokens, test_tokens, stop)
    weigh = weighting(IDF[formula])
    share = float(weigh(train, test)[0][:, is_stopword].power(2).sum() / train.shape[0])
    result = tune_and_predict(train, y_train, test, splits, weigh)
    return (formula, stop), share, {m: result[m]["pred"] == y_test for m in MODELS}


def count_votes(train_tokens, test_tokens, y_train, y_test, splits):
    train, test, is_stopword = vectorize(train_tokens, test_tokens)
    params = {m: r["param"] for m, r in tune_and_predict(train, y_train, test, splits).items()}
    train, test = tfidf(train, test)
    rows = []
    for name, (make, _) in MODELS.items():
        model = make(params[name]).fit(train, y_train)
        if name == "NB":
            weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
            bias = model.class_log_prior_[1] - model.class_log_prior_[0]
        else:
            weights, bias = model.coef_[0], model.intercept_[0]
        with_votes = (test @ weights + bias > 0) == y_test
        without_votes = (test[:, ~is_stopword] @ weights[~is_stopword] + bias > 0) == y_test
        rows.append({"model": name, "param": params[name],
                     "acc_with_stopword_votes": round(float(with_votes.mean()), 5),
                     "acc_without_stopword_votes": round(float(without_votes.mean()), 5),
                     "turned_right": int(np.sum(with_votes & ~without_votes)),
                     "turned_wrong": int(np.sum(~with_votes & without_votes))})
    return rows


def main():
    data = load_imdb()
    train_tokens, test_tokens = ([tokenize(r[1]) for r in data[s]] for s in ("train", "test"))
    y_train, y_test = (np.array([r[2] for r in data[s]]) for s in ("train", "test"))
    inputs = train_tokens, test_tokens, y_train, y_test, make_splits(y_train, data["movie"])

    parts = Parallel(WORKERS)(delayed(run_formula)(*inputs, formula, stop)
                              for formula in IDF for stop in (None, "standard"))
    share = {key: value for key, value, _ in parts}
    correct = {key: value for key, _, value in parts}
    rows = compare(correct, [((formula, None), (formula, "standard")) for formula in IDF])
    save_csv("stopword_weighting.csv", [
        {"formula": r["A"][0], "stopword_share_of_vector": round(share[r["A"]], 4), "model": r["model"],
         "acc_kept": round(float(correct[r["A"]][r["model"]].mean()), 5),
         "acc_removed": round(float(correct[r["B"]][r["model"]].mean()), 5),
         **{k: r[k] for k in ("diff_pp", "only_A_correct", "only_B_correct", "p", "p_holm")}} for r in rows])
    save_csv("stopword_votes.csv", count_votes(*inputs))


if __name__ == "__main__":
    main()
