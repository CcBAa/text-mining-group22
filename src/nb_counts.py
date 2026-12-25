"""課堂的 Multinomial NB 直接用詞頻，我們的主實驗用 TF-IDF。換成詞頻，看結論一不一樣。"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.naive_bayes import MultinomialNB

from imdb import CONFIGS
from pipeline import (MIN_DF, WORKERS, count_vectorizer, document_frequency, holm, load_imdb, make_splits, mcnemar,
                      preprocess, save_csv, tokenize)

ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]  # 詞頻的數字比 TF-IDF 大很多，α 要試到更大
PAIRS = [("baseline-uni", "stop-uni"), ("stop-uni", "stop_keep_negation-uni"), ("stop-uni", "not_stop-uni"),
         ("baseline-bi", "stop-bi"), ("baseline-bi", "not5-bi")]


def frequent(train, test):
    columns = np.flatnonzero(document_frequency(train) >= MIN_DF)
    return train[:, columns], test[:, columns]


def run(name, train_tokens, test_tokens, y_train, y_test, splits):
    options = dict(CONFIGS[name])
    vectorizer = count_vectorizer(options.pop("ngram"))
    train = vectorizer.fit_transform(" ".join(d) for d in preprocess(train_tokens, **options))
    test = vectorizer.transform(" ".join(d) for d in preprocess(test_tokens, **options))
    scores = np.zeros(len(ALPHAS))
    for a, b in splits:
        inner, valid = frequent(train[a], train[b])
        scores += [np.mean(MultinomialNB(alpha=alpha).fit(inner, y_train[a]).predict(valid) == y_train[b]) for alpha in ALPHAS]
    best = int(scores.argmax())
    train, test = frequent(train, test)
    return ALPHAS[best], scores[best] / len(splits), MultinomialNB(alpha=ALPHAS[best]).fit(train, y_train).predict(test) == y_test


def main():
    data = load_imdb()
    train_tokens, test_tokens = ([tokenize(r[1]) for r in data[s]] for s in ("train", "test"))
    y_train, y_test = (np.array([r[2] for r in data[s]]) for s in ("train", "test"))
    splits = make_splits(y_train, data["movie"])
    names = list(dict.fromkeys(name for pair in PAIRS for name in pair))
    results = dict(zip(names, Parallel(WORKERS)(
        delayed(run)(n, train_tokens, test_tokens, y_train, y_test, splits) for n in names), strict=True))
    save_csv("nb_counts_accuracy.csv", [
        {"config": n, "param": param, "cv": round(float(cv), 5), "acc": round(float(correct.mean()), 5)}
        for n, (param, cv, correct) in results.items()])

    tests = [mcnemar(results[a][2], results[b][2]) for a, b in PAIRS]
    save_csv("nb_counts_tests.csv", [
        {"A": a, "B": b, "diff_pp": round((only_b - only_a) / len(y_test) * 100, 3), "only_A_correct": only_a,
         "only_B_correct": only_b, "p": float(f"{p:.6g}"), "p_holm": float(f"{adjusted:.6g}")}
        for (a, b), (only_a, only_b, p), adjusted in zip(PAIRS, tests, holm([t[2] for t in tests]), strict=True)])


if __name__ == "__main__":
    main()
