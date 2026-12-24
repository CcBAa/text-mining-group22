"""IMDb 的 McNemar 檢定、否定詞分組錯誤率與重複影評檢查。要先跑 imdb.py。"""
import numpy as np

from imdb import load_predictions
from pipeline import MODELS, compare, is_negation, load_imdb, save_csv, tokenize

PRIMARY = [("stop-uni", "stop_keep_negation-uni")]
STEPS = [
    ("baseline-uni", "stop-uni"), ("baseline-uni", "stop_keep_negation-uni"), ("baseline-uni", "not_stop-uni"),
    ("stop-uni", "not_stop-uni"), ("stop_keep_negation-uni", "not_stop-uni"),
    ("baseline-uni", "punct-uni"), ("baseline-uni", "stem-uni"), ("baseline-uni", "lemma-uni"),
    ("baseline-uni", "baseline-bi"),
    ("baseline-bi", "stop-bi"), ("baseline-bi", "stop_keep_negation-bi"), ("baseline-bi", "not_stop-bi"),
    ("stop-bi", "stop_keep_negation-bi"), ("stop-bi", "not_stop-bi"),
]
IMPROVED = [(f"{a}-{n}", f"{b}-{n}") for n in ("uni", "bi") for a, b in
            (("not_stop", "not5_stop"), ("stop", "not5_stop"), ("baseline", "not5_stop"),
             ("baseline", "not5"), ("not5_stop", "not5"))]
ABLATION = [("not5-bi", other) for other in
            ("not5-uni", "not5_stop-bi", "not5_stop_keep_negation-bi", "baseline-bi", "not-bi",
             "not5_punct-bi", "not5_stem-bi")]


def main():
    predictions = load_predictions()
    correct = {name: {m: p[m] == p["y"] for m in MODELS} for name, p in predictions.items()}
    for filename, pairs in (("imdb_test_primary.csv", PRIMARY), ("imdb_test_steps.csv", STEPS),
                            ("imdb_test_improved.csv", IMPROVED), ("imdb_test_ablation.csv", ABLATION)):
        rows = compare(correct, pairs)
        if pairs is PRIMARY:
            # proposal 事先指定的比較，不做多重校正
            rows = [{k: v for k, v in row.items() if k != "p_holm"} for row in rows]
        save_csv(filename, rows)

    data = load_imdb()
    test_tokens = [tokenize(r[1]) for r in data["test"]]
    cues = np.array([sum(map(is_negation, tokens)) for tokens in test_tokens])
    groups = {"0": cues == 0, "1-2": (cues >= 1) & (cues <= 2), "3-5": (cues >= 3) & (cues <= 5),
              "6+": cues >= 6, ">=1": cues >= 1}
    save_csv("imdb_negation_groups.csv", [
        {"negations": label, "reviews": int(mask.sum()), "config": name,
         **{f"{m}_error": round(float(np.mean(~correct[name][m][mask])), 5) for m in MODELS}}
        for label, mask in groups.items() for name in ("stop-uni", "not_stop-uni")])

    train_texts = {tuple(tokenize(r[1])) for r in data["train"]}
    unique = np.array([tuple(tokens) not in train_texts for tokens in test_tokens])
    print("測試集中與訓練集重複的影評：", int(np.sum(~unique)))
    kept = {name: {m: c[m][unique] for m in MODELS} for name, c in correct.items()}
    rows = compare(kept, [("baseline-bi", "not5-bi"), ("baseline-bi", "stop-bi"),
                          ("stop-uni", "not_stop-uni"), ("baseline-uni", "stop-uni")])
    for row in rows:
        row |= {f"{side}_acc": round(float(np.mean(kept[row[side]][row["model"]])), 5) for side in "AB"}
    save_csv("imdb_without_duplicates.csv", rows)


if __name__ == "__main__":
    main()
