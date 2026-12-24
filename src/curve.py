"""訓練資料量：每個量抽 5 次，測試集固定 25,000 則。25,000 則訓練的結果在 imdb_accuracy.csv。"""
import numpy as np
from joblib import Parallel, delayed

from imdb import VARIANTS
from pipeline import (MODELS, WORKERS, count_vectorizer, load_imdb, make_splits, preprocess, save_csv, tokenize,
                      tune_and_predict)

SIZES = [1000, 2500, 5000, 10000]
REPEATS = 5


def sample(y, size, repeat):
    rng = np.random.default_rng(100 * repeat + 7)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), size // 2, replace=False) for c in (0, 1)]))


def run(train_tokens, test_tokens, y_train, y_test, movies, name, ngram):
    vectorizer = count_vectorizer(ngram)
    train = vectorizer.fit_transform(" ".join(d) for d in preprocess(train_tokens, **VARIANTS[name]))
    test = vectorizer.transform(" ".join(d) for d in preprocess(test_tokens, **VARIANTS[name]))
    rows = []
    for size in SIZES:
        for repeat in range(REPEATS):
            chosen = sample(y_train, size, repeat)
            splits = make_splits(y_train[chosen], movies[chosen], 5)
            result = tune_and_predict(train[chosen], y_train[chosen], test, splits)
            rows += [{"config": name, "ngram": ngram, "size": size, "repeat": repeat, "model": m,
                      "acc": round(float(np.mean(result[m]["pred"] == y_test)), 5)} for m in MODELS]
    return rows


def main():
    data = load_imdb()
    train_tokens, test_tokens = ([tokenize(r[1]) for r in data[s]] for s in ("train", "test"))
    y_train, y_test = (np.array([r[2] for r in data[s]]) for s in ("train", "test"))
    movies = np.array(data["movie"])
    parts = Parallel(WORKERS)(delayed(run)(train_tokens, test_tokens, y_train, y_test, movies, name, n)
                              for name in ("baseline", "stop") for n in (1, 2))
    save_csv("curve.csv", [row for part in parts for row in part])


if __name__ == "__main__":
    main()
