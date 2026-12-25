"""畫書面報告的 Figure 1 到 3。數字和顯著與否都直接讀 results/。要先跑 imdb_tests.py 和 diagnostics.py。"""
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from pipeline import RESULTS, SRC

FIGURES = SRC.parent / "figures"
DARK = {"NB": "#2F6DB5", "SVM": "#D8702A"}
PALE = {"NB": "#B5CCE8", "SVM": "#F3C5A6"}
TITLES = {"NB": "Naïve Bayes", "SVM": "Linear SVM"}
GREY = "#9AA3B2"

STEPS = [
    ("Unigrams", [("Remove stopwords", "baseline-uni", "stop-uni"),
                  ("Remove, keep negation", "baseline-uni", "stop_keep_negation-uni"),
                  ("NOT_ + remove", "baseline-uni", "not_stop-uni"), ("Keep punctuation", "baseline-uni", "punct-uni"),
                  ("Stemming", "baseline-uni", "stem-uni"), ("Lemmatization", "baseline-uni", "lemma-uni")]),
    ("Unigrams + bigrams", [("Remove stopwords", "baseline-bi", "stop-bi"),
                            ("Remove, keep negation", "baseline-bi", "stop_keep_negation-bi"),
                            ("NOT_ + remove", "baseline-bi", "not_stop-bi")]),
]
CHOICES = [
    ("Add NOT_5 marking", [("Unigrams, words kept", "baseline-uni", "not5-uni"),
                           ("Unigrams, stopwords cut", "stop-uni", "not5_stop-uni"),
                           ("Bigrams, words kept", "baseline-bi", "not5-bi"),
                           ("Bigrams, stopwords cut", "stop-bi", "not5_stop-bi")]),
    ("Remove stopwords", [("Unigrams, no marking", "baseline-uni", "stop-uni"),
                          ("Unigrams, NOT_5", "not5-uni", "not5_stop-uni"),
                          ("Bigrams, no marking", "baseline-bi", "stop-bi"),
                          ("Bigrams, NOT_5", "not5-bi", "not5_stop-bi")]),
    ("Add bigrams", [("Words kept, no marking", "baseline-uni", "baseline-bi"),
                     ("Words kept, NOT_5", "not5-uni", "not5-bi"),
                     ("Stopwords cut, no marking", "stop-uni", "stop-bi"),
                     ("Stopwords cut, NOT_5", "not5_stop-uni", "not5_stop-bi")]),
]


def read(name):
    with open(RESULTS / name, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def differences(name):
    """(A, B, 分類器) → (準確率差, 是否顯著)；反方向的比較把正負號反過來。"""
    found = {}
    for r in read(name):
        value, significant = float(r["diff_pp"]), float(r["p_holm"]) < 0.05
        found[r["A"], r["B"], r["model"]] = value, significant
        found[r["B"], r["A"], r["model"]] = -value, significant
    return found


def bars(groups, found, size, limits, ticks, margins, filename):
    figure, axes = plt.subplots(1, 2, figsize=size, sharey=True, sharex=True)
    names, y = [], 0
    for title, rows in groups:
        names.append((y, title, "bold"))
        y += 1
        for label, a, b in rows:
            names.append((y, label, "normal"))
            for axis, model in zip(axes, DARK, strict=True):
                value, significant = found[a, b, model]
                axis.barh(y, value, height=0.62, color=(DARK if significant else PALE)[model], zorder=2)
                axis.annotate(f"{value:+.2f}".replace("-", "−"), (value, y), xytext=(1.8 if value >= 0 else -1.8, 0),
                              textcoords="offset points", va="center", ha="left" if value >= 0 else "right",
                              fontsize=6.2, fontweight="bold" if significant else "normal")
            y += 1
        y += 0.35
    for axis, model in zip(axes, DARK, strict=True):
        axis.axvline(0, color="#555555", linewidth=0.7, zorder=3)
        axis.set_title(TITLES[model], fontsize=7.8, pad=3)
        axis.set_xlim(*limits)
        axis.set_xticks(ticks)
        axis.set_xlabel("Δ accuracy (pp)", fontsize=6.8, labelpad=2)
        axis.tick_params(axis="x", length=2.2, width=0.8, labelsize=6.8, pad=2)
        axis.tick_params(axis="y", length=0, pad=2)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks([at for at, _, _ in names], [text for _, text, _ in names])
    for tick, (_, _, weight) in zip(axes[0].get_yticklabels(), names, strict=True):
        tick.set_fontweight(weight)
    axes[0].set_ylim(names[-1][0] + 0.6, -0.7)
    figure.subplots_adjust(**margins, wspace=0.03)
    figure.savefig(FIGURES / filename, dpi=300)
    plt.close(figure)


def words(filename):
    share = {(r["marking"], r["word"]): float(r["positive_share"]) * 100 for r in read("diagnostic_words.csv")}
    figure, axis = plt.subplots(figsize=(3.4, 1.55))
    names = ["recommend", "worth", "funny", "good", "bad"]
    for y, word in enumerate(names):
        axis.axhline(y, color="#DDDDDD", linewidth=0.8, zorder=1)
        axis.scatter(share["before", word], y, s=26, color=GREY, zorder=3)
        axis.scatter(share["after", word], y, s=26, color=DARK["NB"], zorder=3)
        axis.scatter(share["after", f"NOT_{word}"], y, s=26, color=DARK["SVM"], marker="s", zorder=3)
    axis.set_yticks(range(len(names)), names, fontsize=7.4)
    axis.set_xlim(0, 100)
    axis.set_ylim(len(names) - 0.6, -0.4)
    axis.set_xticks(range(0, 101, 20))
    axis.tick_params(axis="x", length=2.5, labelsize=7)
    axis.tick_params(axis="y", length=0)
    axis.set_xlabel("Positive share of reviews containing the token (%)", fontsize=7.2, labelpad=2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    figure.legend([Line2D([], [], color=c, marker=m, linestyle="", markersize=5) for c, m in
                   ((GREY, "o"), (DARK["NB"], "o"), (DARK["SVM"], "s"))],
                  ["Before marking", "After, not negated", "After, NOT_ form"], loc="upper right", ncols=3,
                  fontsize=6.6, frameon=False, handletextpad=0.2, columnspacing=1.2, bbox_to_anchor=(1.0, 1.01))
    figure.subplots_adjust(left=0.205, right=0.965, top=0.87, bottom=0.235)
    figure.savefig(FIGURES / filename, dpi=300)
    plt.close(figure)


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.4, "axes.linewidth": 0.8})
    bars(STEPS, differences("imdb_test_steps.csv"), (3.4, 2.5), (-3.3, 4.9), [-2, 0, 2],
         {"left": 0.355, "right": 0.995, "top": 0.93, "bottom": 0.125}, "report_steps.png")
    words("report_words.png")
    bars(CHOICES, differences("imdb_test_all.csv"), (3.4, 3.1), (-3.6, 6.9), [0, 2, 4],
         {"left": 0.375, "right": 0.995, "top": 0.94, "bottom": 0.102}, "report_choices.png")


if __name__ == "__main__":
    main()
