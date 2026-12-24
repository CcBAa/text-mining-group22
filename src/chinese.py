"""PTT 中文影評實驗。

主要結果是配平版：2013 年第四季起的文章全是負雷，所以只取之前的文章，每一季正負評各半，
同一部電影不跨 fold，重複抽樣 10 次。另外跑全部文章（按作者、按季度分 fold），用來呈現偏差有多大。
"""
from collections import defaultdict

import numpy as np
from joblib import Parallel, delayed

from chinese_data import film_groups, load_posts, preprocess
from imdb import VARIANTS
from pipeline import MODELS, WORKERS, compare, count_matrix, nested_predict, save_csv

LAST_MIXED_QUARTER = (2013, 3)
DRAWS = 10
PAIRS = [("baseline", "stop"), ("stop", "stop_keep_negation"), ("stop", "not_stop"), ("stop", "not5_stop"),
         ("baseline", "not5")]


def balanced_sample(posts, seed):
    rng = np.random.RandomState(seed)
    quarters = defaultdict(lambda: ([], []))
    for i, post in enumerate(posts):
        quarters[post["quarter"]][post["label"]].append(i)
    chosen = []
    for _, by_label in sorted(quarters.items()):
        size = min(map(len, by_label))
        for indices in by_label:
            chosen += list(rng.choice(indices, size, replace=False)) if size else []
    return np.array(chosen)


def run_all_posts(documents, y, groups, name, ngram):
    return f"{name}-{ngram}", nested_predict(count_matrix(documents[name], ngram), y, groups)


def run_draw(documents, y, groups, posts, seed):
    chosen = balanced_sample(posts, seed)
    rows = []
    for name in VARIANTS:
        for n in (1, 2):
            counts = count_matrix([documents[name][i] for i in chosen], n)
            predictions = nested_predict(counts, y[chosen], groups[chosen], seed)
            rows += [{"draw": seed, "posts": len(chosen), "config": name, "ngram": n, "model": m,
                      "acc": round(float(np.mean(predictions[m] == y[chosen])), 5)} for m in MODELS]
    return rows


def group_ids(values):
    return np.unique(values, return_inverse=True)[1]


def main():
    posts = load_posts()
    y = np.array([p["label"] for p in posts])
    documents = {name: preprocess([p["tokens"] for p in posts], **options) for name, options in VARIANTS.items()}
    print("文章數", len(posts), "好雷", int(y.sum()))

    for label, groups in (("author", group_ids([p["author"] for p in posts])),
                          ("quarter", group_ids(["{}-{}".format(*p["quarter"]) for p in posts]))):
        predictions = dict(Parallel(WORKERS)(delayed(run_all_posts)(documents, y, groups, name, n)
                                             for n in (1, 2) for name in VARIANTS))
        correct = {name: {m: p[m] == y for m in MODELS} for name, p in predictions.items()}
        save_csv(f"chinese_all_by_{label}.csv",
                 [{"config": name, **{f"{m}_acc": round(float(c[m].mean()), 5) for m in MODELS}}
                  for name, c in correct.items()])
        save_csv(f"chinese_all_by_{label}_tests.csv",
                 compare(correct, [(f"{a}-{n}", f"{b}-{n}") for n in (1, 2) for a, b in PAIRS]))

    keep = [i for i, p in enumerate(posts) if p["quarter"] <= LAST_MIXED_QUARTER]
    early = [posts[i] for i in keep]
    early_documents = {name: [d[i] for i in keep] for name, d in documents.items()}
    films = np.array(film_groups(early))
    parts = Parallel(WORKERS)(delayed(run_draw)(early_documents, y[keep], films, early, seed) for seed in range(DRAWS))
    rows = [row for part in parts for row in part]
    save_csv("chinese_balanced_draws.csv", rows)

    accuracy = defaultdict(list)
    for row in rows:
        accuracy[row["config"], row["ngram"], row["model"]].append(row["acc"] * 100)
    summary = []
    for n in (1, 2):
        for m in MODELS:
            for a, b in PAIRS:
                difference = np.array(accuracy[b, n, m]) - np.array(accuracy[a, n, m])
                summary.append({"A": a, "B": b, "ngram": n, "model": m, "A_acc": round(np.mean(accuracy[a, n, m]), 2),
                                "B_acc": round(np.mean(accuracy[b, n, m]), 2), "diff_pp": round(difference.mean(), 2),
                                "draws_B_higher": int(np.sum(difference > 0)),
                                "draws_B_lower": int(np.sum(difference < 0))})
    save_csv("chinese_balanced_summary.csv", summary)


if __name__ == "__main__":
    main()
