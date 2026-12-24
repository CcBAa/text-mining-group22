"""IMDb 主實驗：所有前處理設定的準確率與預測。

python imdb.py                    跑全部設定
python imdb.py baseline-uni ...   只跑指定設定，其餘沿用已存的結果
"""
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from pipeline import (MODELS, NO_LIMIT, RESULTS, WORKERS, count_vectorizer, load_imdb, make_splits, preprocess,
                      save_csv, tokenize, tune_and_predict)

VARIANTS = {
    "baseline": {},
    "stop": {"stop": "standard"},
    "stop_keep_negation": {"stop": "keep_negation"},
    "not_stop": {"limit": NO_LIMIT, "stop": "standard"},
    "not5_stop": {"limit": 5, "stop": "standard"},
    "not5": {"limit": 5},
}
CONFIGS = {f"{name}-{label}": {**options, "ngram": n}
           for name, options in VARIANTS.items() for label, n in (("uni", 1), ("bi", 2))}
CONFIGS |= {
    "punct-uni": {"punct": True, "ngram": 1},
    "stem-uni": {"norm": "stem", "ngram": 1},
    "lemma-uni": {"norm": "lemma", "ngram": 1},
    "not-bi": {"limit": NO_LIMIT, "ngram": 2},
    "not5_stop_keep_negation-bi": {"limit": 5, "stop": "keep_negation", "ngram": 2},
    "not5_punct-bi": {"limit": 5, "punct": True, "ngram": 2},
    "not5_stem-bi": {"limit": 5, "norm": "stem", "ngram": 2},
}
PREDICTIONS = RESULTS / "imdb_predictions"


def run(name, train_tokens, test_tokens, y_train, y_test, splits):
    options = dict(CONFIGS[name])
    vectorizer = count_vectorizer(options.pop("ngram"))
    train = vectorizer.fit_transform(" ".join(d) for d in preprocess(train_tokens, **options))
    test = vectorizer.transform(" ".join(d) for d in preprocess(test_tokens, **options))
    result = tune_and_predict(train, y_train, test, splits)
    np.savez_compressed(PREDICTIONS / f"{name}.npz", y=y_test, **{m: result[m]["pred"] for m in MODELS},
                        **{f"{m}_{key}": result[m][key] for m in MODELS for key in ("param", "cv")})
    print(name, {m: round(float(np.mean(result[m]["pred"] == y_test)), 5) for m in MODELS}, flush=True)


def load_predictions():
    return {name: dict(np.load(PREDICTIONS / f"{name}.npz")) for name in CONFIGS}


def summarize():
    if missing := [n for n in CONFIGS if not (PREDICTIONS / f"{n}.npz").exists()]:
        print("還沒跑的設定，先不寫總表：", missing)
        return
    rows = []
    for name, saved in load_predictions().items():
        row = {"config": name}
        for m in MODELS:
            row |= {f"{m}_param": float(saved[f"{m}_param"]), f"{m}_cv": round(float(saved[f"{m}_cv"]), 5),
                    f"{m}_acc": round(float(np.mean(saved[m] == saved["y"])), 5),
                    f"{m}_macro_f1": round(float(f1_score(saved["y"], saved[m], average="macro")), 5)}
        rows.append(row)
    save_csv("imdb_accuracy.csv", rows)


def main():
    names = sys.argv[1:] or list(CONFIGS)
    if unknown := set(names) - set(CONFIGS):
        sys.exit(f"沒有這些設定：{sorted(unknown)}\n可用的設定：{list(CONFIGS)}")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    data = load_imdb()
    train_tokens, test_tokens = ([tokenize(r[1]) for r in data[s]] for s in ("train", "test"))
    y_train, y_test = (np.array([r[2] for r in data[s]]) for s in ("train", "test"))
    splits = make_splits(y_train, data["movie"])
    Parallel(WORKERS)(delayed(run)(n, train_tokens, test_tokens, y_train, y_test, splits) for n in names)
    summarize()


if __name__ == "__main__":
    main()
