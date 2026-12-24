"""否定標記最多標幾個字：只用 IMDb 訓練集的交叉驗證選。"""
import numpy as np
from joblib import Parallel, delayed

from pipeline import (NO_LIMIT, WORKERS, count_matrix, cross_validate, load_imdb, make_splits, preprocess, save_csv,
                      tokenize)

LIMITS = [1, 2, 3, 4, 5, 7, 10, NO_LIMIT]


def run(tokens, y, splits, stop, ngram, limit):
    scores = cross_validate(count_matrix(preprocess(tokens, stop=stop, limit=limit), ngram), y, splits)
    return {"stopwords": "removed" if stop else "kept", "ngram": ngram,
            "limit": "none" if limit == NO_LIMIT else limit,
            **{f"{m}_cv": round(float(s.max()), 5) for m, s in scores.items()}}


def main():
    data = load_imdb()
    tokens = [tokenize(r[1]) for r in data["train"]]
    y = np.array([r[2] for r in data["train"]])
    splits = make_splits(y, data["movie"])
    rows = Parallel(WORKERS)(delayed(run)(tokens, y, splits, stop, ngram, limit)
                             for stop in ("standard", None) for ngram in (1, 2) for limit in LIMITS)
    save_csv("scope_cv.csv", rows)


if __name__ == "__main__":
    main()
