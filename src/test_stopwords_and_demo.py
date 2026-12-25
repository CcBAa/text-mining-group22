import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from demo import Handler, classify, train
from pipeline import MODELS, count_matrix, tfidf, tokenize, tune_and_predict
from stopword_role import IDF, count_votes, vectorize, weighting

REVIEWS = ["a good film", "good and fun", "a good story", "so good", "a good film",
           "it is not good", "a bad story", "bad film"]
LABELS = np.array([1, 1, 1, 1, 1, 0, 0, 0])


@pytest.fixture(scope="module")
def models():
    params = {name: {"NB": 1.0, "SVM": 1.0} for name in ("stop-uni", "not5-bi")}
    return train([tokenize(r) for r in REVIEWS] * 3, np.tile(LABELS, 3), params)


def test_scikit_learn_formula_matches_the_main_pipeline():
    counts = count_matrix([r.split() for r in REVIEWS], 1)
    train_counts, test_counts = counts[:6], counts[6:]
    ours = weighting(IDF["scikit_learn"])(train_counts, test_counts)
    for expected, actual in zip(tfidf(train_counts, test_counts), ours, strict=True):
        assert np.allclose(expected.toarray(), actual.toarray())


def test_course_formula_gives_zero_weight_to_words_in_every_document():
    counts = count_matrix([["the", "good"], ["the", "good"], ["the", "bad"], ["the", "bad"]], 1)
    weighted, _ = weighting(IDF["course_formula"])(counts, counts)
    assert weighted.toarray()[:, -1].tolist() == [0, 0, 0, 0]


def test_stopword_columns_line_up_with_the_vocabulary():
    documents = [["the", "good", "rare"], ["the", "good"], ["the", "bad"], ["the", "bad"]]
    _, _, is_stopword = vectorize(documents, documents, "baseline-uni")
    assert is_stopword.tolist() == [False, False, True]


def test_tuning_uses_the_given_weighting():
    counts = count_matrix([r.split() for r in REVIEWS], 1)
    sizes = []

    def weigh(train_counts, test_counts):
        sizes.append((train_counts.shape[0], test_counts.shape[0]))
        return tfidf(train_counts, test_counts)

    tune_and_predict(counts, LABELS, counts[:2], [(np.array([0, 1, 2, 5, 6]), np.array([3, 4, 7]))], weigh)
    assert sizes == [(5, 3), (8, 2)]


def test_votes_match_blanking_the_stopword_columns():
    train_documents = [["the", "good"], ["not", "good"], ["the", "fun"], ["not", "bad"], ["bad"]] * 2
    test_documents = [["not", "good"], ["the", "good"], ["not", "fun"], ["the", "bad"], ["good"]]
    y_train, y_test = np.array([1, 0, 1, 0, 0] * 2), np.array([0, 1, 1, 1, 1])
    train_counts, test_counts, is_stopword = vectorize(train_documents, test_documents, "baseline-uni")
    x, x_test = tfidf(train_counts, test_counts)
    blanked, blanked_train = x_test.toarray() * ~is_stopword, x.toarray() * ~is_stopword

    def score(model, data):
        if hasattr(model, "decision_function"):
            return model.decision_function(data)
        return np.diff(model.predict_joint_log_proba(data))[:, 0]

    rows = count_votes(train_documents, test_documents, y_train, y_test, [(np.arange(5), np.arange(5, 10))])
    for row in rows:
        model = MODELS[row["model"]][0](row["param"]).fit(x, y_train)
        right, right_blanked = model.predict(x_test) == y_test, model.predict(blanked) == y_test
        assert row["acc_with_stopword_votes"] == right.mean()
        assert row["acc_without_stopword_votes"] == right_blanked.mean()
        assert row["turned_right"] == np.sum(right & ~right_blanked)
        assert row["turned_wrong"] == np.sum(~right & right_blanked)
        average = (score(model, x) - score(model, blanked_train)).mean()
        assert row["average_vote"] == round(average, 3)
        assert row["acc_with_average_vote"] == np.mean((score(model, blanked) + average > 0) == y_test)
    assert sum(r["turned_right"] for r in rows) and sum(r["turned_wrong"] for r in rows)


def test_demo_shows_what_each_approach_keeps_and_how_it_decides(models):
    common, ours = classify("It is not good!", models)
    assert [t["text"] for t in common["tokens"] if t["kept"]] == ["good"]
    assert [t["text"] for t in ours["tokens"] if t["kept"]] == ["it", "is", "not", "NOT_good"]
    assert common["verdicts"]["SVM"] == "正評" and ours["verdicts"]["SVM"] == "負評"


def test_demo_does_not_guess_without_known_words(models):
    assert all(set(a["verdicts"].values()) == {"看不出來"} for a in classify("？？？", models))


def test_demo_server_answers_requests(models):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.models = models
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assert "影評清理比較" in opener.open(address).read().decode("utf-8")
    answer = json.loads(opener.open(f"{address}/classify", "not good".encode()).read())
    server.shutdown()
    assert [a["title"] for a in answer] == ["常見的清理", "我們的做法"]
