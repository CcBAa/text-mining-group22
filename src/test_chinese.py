import numpy as np
import pytest

import chinese_data
from chinese import balanced_sample
from chinese_data import clean_body, film_groups, label_matches, preprocess, remove_ending

DAY = 86400


def post(title, day, label=0, quarter=(2013, 1)):
    return {"title": title, "time": day * DAY, "label": label, "quarter": quarter}


def test_clean_body_removes_everything_the_author_did_not_write():
    text = ("這部片真的不好\n看，[負雷] 我給它負雷\n> 引用別人的話\nhttps://example.com/a\n"
            "結論\n--\n簽名檔第一行\n部落格 https://example.com/b\n--\n※ 發信站: 批踢踢\n推 someone: 好雷推")
    assert clean_body(text) == "這部片真的不好看， 我給它\n\n結論"


@pytest.mark.parametrize("ending, expected", [
    ("\n--\n※ 發信站: 批踢踢", ""), ("\n--\n簽名檔\n--\n※ 發信站: 批踢踢", ""),
    ("\n--\n" + "第二段\n" * 7 + "--\n※ 發信站: 批踢踢", "\n--\n" + "第二段\n" * 6 + "第二段"),
])
def test_only_a_short_block_before_the_end_is_a_signature(ending, expected):
    assert remove_ending("內文" + ending) == "內文" + expected


@pytest.mark.parametrize("title, positive, expected", [
    ("[好雷] 露西", True, True), ("[負雷] 露西", False, True), ("［ 超好雷 ］露西", True, True),
    ("[無雷] 露西", False, False), ("[好負雷] 露西", True, False), ("露西 好雷", True, False),
])
def test_label_must_come_from_the_title_tag(title, positive, expected):
    assert label_matches(title, positive) is expected


def test_film_groups_join_same_film_released_together():
    groups = film_groups([post("[好雷] 鋼鐵人3 很讚", 0), post("[負雷] 我看鋼鐵人3", 10), post("[好雷] 天台愛情", 12)])
    assert groups[0] == groups[1] != groups[2]


def test_film_groups_find_two_character_names_and_second_names():
    titles = ["[好雷] 天台", "[負雷] 拍得很美的天台", "[好雷] 超人：鋼鐵英雄", "[負雷] 超人 鋼鐵英雄", "[好雷] 鋼鐵英雄"]
    groups = film_groups([post(title, day) for day, title in enumerate(titles)])
    assert groups[0] == groups[1] != groups[2] == groups[3] == groups[4]


def test_a_post_about_two_films_does_not_join_them():
    titles = ["[好雷] 鋼鐵人"] * 3 + ["[負雷] 環太平洋"] * 2 + ["[好雷] 鋼鐵人 環太平洋"]
    groups = film_groups([post(title, day) for day, title in enumerate(titles)])
    assert groups == [0, 0, 0, 1, 1, 0]


def test_film_groups_ignore_phrases_spread_over_years():
    groups = film_groups([post("[好雷] 週末夜晚", 400 * i) for i in range(4)])
    assert len(set(groups)) == 4


def test_preprocess_marks_chinese_negation_then_removes_stopwords(monkeypatch):
    monkeypatch.setattr(chinese_data, "load_stopwords", lambda: {"不", "的", "我"})
    tokens = ["我", "覺得", "不", "好看", "的", "電影", "，", "推"]
    assert preprocess([tokens], stop="standard") == [["覺得", "好看", "電影", "推"]]
    assert preprocess([tokens], stop="keep_negation") == [["覺得", "不", "好看", "電影", "推"]]
    assert preprocess([tokens], stop="standard", limit=2) == [["覺得", "NOT_好看", "電影", "推"]]
    assert preprocess([tokens], limit=5) == [["我", "覺得", "不", "NOT_好看", "NOT_的", "NOT_電影", "推"]]


def test_balanced_sample_has_equal_labels_in_every_quarter():
    posts = [post("", 0, label, (2013, q)) for q, counts in ((1, (3, 8)), (2, (5, 2)), (3, (4, 0)))
             for label in (0, 1) for _ in range(counts[label])]
    chosen = balanced_sample(posts, seed=0)
    assert len(chosen) == len(set(chosen)) == 10
    for quarter, size in (((2013, 1), 3), ((2013, 2), 2), ((2013, 3), 0)):
        labels = np.array([posts[i]["label"] for i in chosen if posts[i]["quarter"] == quarter])
        assert (np.sum(labels == 0), np.sum(labels == 1)) == (size, size)
