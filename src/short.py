"""短評（Rotten Tomatoes 10,662 句）：結論換到短文字還成立嗎？"""
import numpy as np
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from imdb import VARIANTS
from pipeline import DATA, MODELS, WORKERS, compare, count_matrix, nested_predict, preprocess, save_csv, tokenize

PAIRS = [("baseline", "stop"), ("stop", "stop_keep_negation"), ("stop", "not_stop"), ("not_stop", "not5_stop"),
         ("stop", "not5_stop"), ("baseline", "not5_stop"), ("baseline", "not_stop"), ("baseline", "not5")]
# 完整做法拿掉 bigram、拿掉停用詞；拿掉標記就是上面的 baseline-2 和 not5-2，不重複檢定
ABLATION = [("not5-2", "not5-1"), ("not5-2", "not5_stop-2")]


def run(tokens, y, name, ngram):
    # 這份資料沒有電影編號，只能隨機分 fold
    return f"{name}-{ngram}", nested_predict(count_matrix(preprocess(tokens, **VARIANTS[name]), ngram), y)


def main():
    texts, labels = [], []
    for split in ("train", "validation", "test"):
        table = pq.read_table(DATA / f"rt_{split}.parquet").to_pydict()
        texts += table["text"]
        labels += table["label"]
    tokens, y = [tokenize(t) for t in texts], np.array(labels)
    predictions = dict(Parallel(WORKERS)(delayed(run)(tokens, y, name, n) for n in (1, 2) for name in VARIANTS))
    correct = {name: {m: p[m] == y for m in MODELS} for name, p in predictions.items()}
    save_csv("short_accuracy.csv", [{"config": name, **{f"{m}_acc": round(float(c[m].mean()), 5) for m in MODELS}}
                                    for name, c in correct.items()])
    save_csv("short_tests.csv", compare(correct, [(f"{a}-{n}", f"{b}-{n}") for n in (1, 2) for a, b in PAIRS] + ABLATION))


if __name__ == "__main__":
    main()
