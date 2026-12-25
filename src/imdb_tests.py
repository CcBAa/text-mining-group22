"""IMDb 的 McNemar 檢定、交互作用、否定詞分組錯誤率與重複影評檢查。要先跑 imdb.py。"""
import numpy as np
from scipy.stats import norm

from imdb import load_predictions
from pipeline import MODELS, compare, holm, is_negation, load_imdb, save_csv, tokenize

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
# 標記、停用詞、bigram 八種組合裡，前面還沒比過的兩對
FACTORS = [("stop-uni", "stop-bi"), ("not5_stop-uni", "not5_stop-bi")]


def interactions(correct):
    """兩個選擇一起用的效果，減去各自單獨用的效果相加（第三個選擇固定），以同一則影評配對做 z 檢定。"""
    names = {(0, 0): "baseline", (0, 1): "stop", (1, 0): "not5", (1, 1): "not5_stop"}
    choices, rows = ("marking", "removal", "bigrams"), []
    for third in reversed(choices):
        first, second = (c for c in choices if c != third)
        for value in (0, 1):
            for m in MODELS:
                cell = {}
                for i in (0, 1):
                    for j in (0, 1):
                        on = {first: i, second: j, third: value}
                        name = f'{names[on["marking"], on["removal"]]}-{"bi" if on["bigrams"] else "uni"}'
                        cell[i, j] = correct[name][m].astype(int)
                change = cell[1, 1] - cell[1, 0] - cell[0, 1] + cell[0, 0]
                error = change.std(ddof=1) / np.sqrt(len(change))
                rows.append({"choices": f"{first} x {second}", "fixed": f"{third}={value}", "model": m,
                             "interaction_pp": round(float(change.mean()) * 100, 3),
                             "ci95_pp": round(1.96 * float(error) * 100, 3),
                             "p": 2 * norm.sf(abs(change.mean() / error))})
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p"], row["p_holm"] = float(f"{row['p']:.6g}"), float(f"{adjusted:.6g}")
    return rows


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
    # 最嚴格的做法：設定之間的所有比較合成一組校正，同一對只算一次
    distinct = {frozenset(pair): pair for pair in PRIMARY + STEPS + IMPROVED + ABLATION + FACTORS}
    save_csv("imdb_test_all.csv", compare(correct, list(distinct.values())))
    save_csv("imdb_interactions.csv", interactions(correct))

    data = load_imdb()
    test_tokens = [tokenize(r[1]) for r in data["test"]]
    cues = np.array([sum(map(is_negation, tokens)) for tokens in test_tokens])
    groups = {"0": cues == 0, "1-2": (cues >= 1) & (cues <= 2), "3-5": (cues >= 3) & (cues <= 5),
              "6+": cues >= 6, ">=1": cues >= 1}
    save_csv("imdb_negation_groups.csv", [
        {"negations": label, "reviews": int(mask.sum()), "config": name,
         **{f"{m}_error": round(float(np.mean(~correct[name][m][mask])), 5) for m in MODELS}}
        for label, mask in groups.items() for name in ("stop-uni", "not_stop-uni")])
    # 沒有否定詞的那一組，兩種設定看到的影評一模一樣，差別只來自訓練
    grouped = {(name, label): {m: correct[name][m][mask] for m in MODELS}
               for label, mask in groups.items() for name in ("stop-uni", "not_stop-uni")}
    rows = compare(grouped, [(("stop-uni", label), ("not_stop-uni", label)) for label in ("0", "1-2", "3-5", "6+")])
    for row in rows:
        label, m = row.pop("A")[1], row["model"]
        before, after = (predictions[name][m][groups[label]] for name in ("stop-uni", "not_stop-uni"))
        row |= {"B": label, "to_positive": int(np.sum(after > before)), "to_negative": int(np.sum(after < before))}
    save_csv("imdb_test_negation_groups.csv", [{"negations": r.pop("B"), **r} for r in rows])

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
