"""畫 README 的圖。要先跑 imdb_tests.py。"""
import csv

import matplotlib.pyplot as plt

from pipeline import RESULTS, SRC

FIGURES = SRC.parent / "figures"
COLORS = {"NB": ("#1F4650", "#A9BCBD"), "SVM": ("#B4532A", "#DDB29C")}
TITLES = {"NB": "Naive Bayes", "SVM": "Linear SVM"}
STEPS = {"stop-uni": "Remove stopwords", "stop_keep_negation-uni": "Remove, keep negation",
         "not_stop-uni": "NOT_ + remove", "punct-uni": "Keep punctuation", "stem-uni": "Stemming",
         "lemma-uni": "Lemmatization", "stop-bi": "Remove stopwords (+bigram)",
         "stop_keep_negation-bi": "Remove, keep negation (+bigram)", "not_stop-bi": "NOT_ + remove (+bigram)"}
ABLATION = {"not5-uni": "No bigrams", "not5_stop-bi": "Remove stopwords",
            "not5_stop_keep_negation-bi": "Remove, keep negation", "baseline-bi": "No negation marking",
            "not-bi": "Mark to punctuation", "not5_punct-bi": "Keep punctuation", "not5_stem-bi": "Stemming"}


def read(name):
    with open(RESULTS / name, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def draw(rows, labels, title, filename):
    figure, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(labels) + 1.6), sharey=True, sharex=True)
    for axis, model in zip(axes, COLORS, strict=True):
        found = {r["B"]: r for r in rows if r["model"] == model and r["B"] in labels}
        for y, name in enumerate(labels):
            value, significant = float(found[name]["diff_pp"]), float(found[name]["p_holm"]) < 0.05
            axis.barh(y, value, height=0.6, color=COLORS[model][0 if significant else 1])
            axis.annotate(f"{value:+.2f}", (value, y), xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                          va="center", ha="left" if value >= 0 else "right", fontsize=9,
                          fontweight="bold" if significant else "normal")
        axis.set_title(TITLES[model], fontsize=11)
        axis.axvline(0, color="#1D2B30", linewidth=1)
        axis.set_yticks(range(len(labels)), labels.values())
        axis.tick_params(left=False)
        axis.margins(x=0.22)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    figure.suptitle(title, fontsize=12, x=0.01, ha="left")
    figure.supxlabel("Change in test accuracy (percentage points). Dark = significant after Holm correction", fontsize=9)
    figure.tight_layout()
    figure.savefig(FIGURES / filename, dpi=150)
    plt.close(figure)


def main():
    FIGURES.mkdir(exist_ok=True)
    steps = [r for r in read("imdb_test_steps.csv") if r["A"].startswith("baseline")]
    draw(steps, STEPS, "Each step compared with the baseline", "steps.png")
    draw(read("imdb_test_ablation.csv"), ABLATION, "Changing one part of the recommended setup", "ablation.png")


if __name__ == "__main__":
    main()
