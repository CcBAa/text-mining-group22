import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from imdb import CONFIGS, VARIANTS
from pipeline import (NO_LIMIT, compare, count_matrix, holm, load_stopwords, make_splits, mark_negation, mcnemar,
                      nested_predict, preprocess, tfidf, tokenize)

SENTENCE = tokenize("It is not a good movie, but I like the actors.")


def test_tokenize_keeps_contractions_and_splits_punctuation():
    assert tokenize("Don\u2019t<br />GO!") == ["don't", "go", "!"]


def test_marking_stops_at_punctuation():
    assert mark_negation(SENTENCE) == ["it", "is", "not", "NOT_a", "NOT_good", "NOT_movie", ",", "but", "i", "like",
                                       "the", "actors", "."]


def test_marking_stops_at_limit_and_restarts_at_next_cue():
    tokens = "not a b c never d e f".split()
    assert mark_negation(tokens, 2) == ["not", "NOT_a", "NOT_b", "c", "never", "NOT_d", "NOT_e", "f"]


def test_marking_happens_before_stopword_removal():
    assert preprocess([SENTENCE], stop="standard", limit=NO_LIMIT) == [["NOT_good", "NOT_movie", "like", "actors"]]


def test_keep_negation_only_keeps_negation_words():
    standard, keep_negation = load_stopwords()
    assert (len(standard), len(standard - keep_negation)) == (198, 21)
    assert preprocess([SENTENCE], stop="keep_negation") == [["not", "good", "movie", "like", "actors"]]


def test_punctuation_and_stemming():
    documents = preprocess([["not", "loving", "it", "!"]], limit=5, norm="stem", punct=True)
    assert documents == [["not", "NOT_love", "NOT_it", "!"]]


def test_configs_change_only_known_options():
    assert len(CONFIGS) == 19
    assert all(set(c) <= {"stop", "limit", "punct", "norm", "ngram"} for c in CONFIGS.values())
    assert VARIANTS["baseline"] == {}


def test_tfidf_matches_sklearn_and_ignores_test_vocabulary():
    train, test = [["a", "b"], ["a", "c", "b"], ["a", "d"]], [["a", "c", "d", "z", "z"], ["b", "z"]]
    reference = TfidfVectorizer(analyzer=lambda d: d, min_df=2)
    expected_train, expected_test = reference.fit_transform(train), reference.transform(test)
    counts = count_matrix(train + test, 1)
    actual_train, actual_test = tfidf(counts[:3], counts[3:])
    assert np.allclose(actual_train.toarray(), expected_train.toarray())
    assert np.allclose(actual_test.toarray(), expected_test.toarray())


def test_groups_never_cross_folds():
    rng = np.random.default_rng(0)
    groups, y = rng.integers(0, 40, 400), rng.integers(0, 2, 400)
    splits = make_splits(y, groups)
    assert all(not set(groups[a]) & set(groups[b]) for a, b in splits)
    assert sorted(np.concatenate([b for _, b in splits])) == list(range(400))


def test_nested_predictions_do_not_leak_labels():
    rng = np.random.default_rng(1)
    y = np.tile([0, 1], 150)
    counts = csr_matrix(rng.poisson(0.3, (300, 60)).astype(np.int32))
    for prediction in nested_predict(counts, y).values():
        assert 0.35 < np.mean(prediction == y) < 0.65


def test_mcnemar_and_holm():
    a = np.array([1, 1, 1, 0, 1], bool)
    b = np.array([0, 0, 0, 0, 1], bool)
    assert mcnemar(a, b) == (3, 0, 0.25)
    assert mcnemar(a, a) == (0, 0, 1.0)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_compare_reports_b_minus_a():
    correct = {"x": {m: np.array([True, False, False, False]) for m in ("NB", "SVM")},
               "y": {m: np.array([True, True, True, False]) for m in ("NB", "SVM")}}
    assert [r["diff_pp"] for r in compare(correct, [("x", "y")])] == [50.0, 50.0]
