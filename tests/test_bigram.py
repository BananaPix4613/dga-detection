"""Tests for dga_detection.bigram."""

import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

from dga_detection.bigram import BigramModel
from dga_detection.features import normalize_domain

SAMPLE_CSV = Path(__file__).parent.parent / "data" / "samples" / "sample.csv"


@pytest.fixture
def tiny_model():
    # Pairs: "ab" twice(in "ab" and "abc"), "bc" once.
    # Characters seen: a, b, c -> vocab size 3 + 1 unseen slot = 4.
    return BigramModel().fit(["ab", "abc"])


def test_fit_counts_pairs(tiny_model):
    assert dict(tiny_model.pair_counts) == {"ab": 2, "bc": 1}
    assert dict(tiny_model.first_counts) == {"a": 2, "b": 1}
    assert tiny_model.vocab_size == 4


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("a", "b", 3 / 6),   # seen twice:  (2 + 1) / (2 + 4)
        ("b", "c", 2 / 5),   # seen once:   (1 + 1) / (1 + 4)
        ("b", "a", 1 / 5),   # unseen pair: (0 + 1) / (1 + 4)
        ("c", "a", 1 / 4),   # "c" never starts a pair: (0 + 1) / (0 + 4)
        ("z", "z", 1 / 4),   # characters never seen in training
    ],
)
def test_probability(tiny_model, first, second, expected):
    assert tiny_model.probability(first, second) == pytest.approx(expected)


def test_probabilities_after_a_character_sum_to_one(tiny_model):
    # Every seen character, plus the one slot shared by unseen characters.
    total = sum(tiny_model.probability("a", ch) for ch in "abc")
    total += tiny_model.probability("a", "z")
    assert total == pytest.approx(1.0)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("ab", math.log(0.5)),
        ("abc", (math.log(0.5) + math.log(0.4)) / 2),
        ("ba", math.log(0.2)),
        ("zz", math.log(0.25)),   # unseen pair and characters: no crash
    ],
)
def test_score(tiny_model, name, expected):
    assert tiny_model.score(name) == pytest.approx(expected)


def test_mean_score_is_average_of_training_scores(tiny_model):
    expected = (math.log(0.5) + (math.log(0.5) + math.log(0.4)) / 2) / 2
    assert tiny_model.mean_score == pytest.approx(expected)


@pytest.mark.parametrize("name", ["a", "z", "7", ""])
def test_short_names_get_mean_score(tiny_model, name):
    assert tiny_model.score(name) == tiny_model.mean_score


def test_score_depends_on_order(tiny_model):
    # Unlike entropy, the bigram score notices character order.
    assert tiny_model.score("ab") > tiny_model.score("ba")


def test_unseen_pairs_score_lower_than_seen_pairs(tiny_model):
    assert tiny_model.score("ab") > tiny_model.score("zz")


def test_scores_are_negative(tiny_model):
    for name in ["ab", "abc", "ba", "zz", "abcabc"]:
        assert tiny_model.score(name) < 0


def test_word_like_name_beats_random_letters():
    names = ["google", "facebook", "youtube", "amazon", "wikipedia", "twitter",
             "instagram", "linkedin", "netflix", "yahoo", "microsoft", "apple",
             "reddit", "github", "office", "bing", "ebay", "paypal"]
    model = BigramModel().fit(names)
    assert model.score("bookface") > model.score("xqzvkj")


def test_refit_starts_fresh():
    model = BigramModel().fit(["xyz"])
    model.fit(["ab", "abc"])
    assert "xy" not in model.pair_counts
    assert model.vocab_size == 4


@pytest.mark.parametrize("names", [[], ["a", "b"], [""]])
def test_fit_without_pairs_raises(names):
    with pytest.raises(ValueError):
        BigramModel().fit(names)


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError):
        BigramModel().score("google")


def test_saved_model_scores_the_same(tiny_model, tmp_path):
    path = tmp_path / "bigram.joblib"
    joblib.dump(tiny_model, path)
    loaded = joblib.load(path)
    assert loaded.score("abc") == tiny_model.score("abc")
    assert loaded.mean_score == tiny_model.mean_score


def test_sample_file_legit_scores_higher_than_dga():
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    sample["name"] = [normalize_domain(d) for d in sample["domain"]]
    sample = sample[sample["name"] != ""]
    legit = sample[sample["is_dga"] == 0]["name"]
    dga = sample[sample["is_dga"] == 1]["name"]

    model = BigramModel().fit(legit)
    legit_scores = [model.score(name) for name in legit]
    dga_scores = [model.score(name) for name in dga]

    assert all(math.isfinite(s) and s < 0 for s in legit_scores + dga_scores)
    # The model was fit on these same legit names, so this is only a sanity
    # check that the code runs on real data, not an evaluation.
    assert sum(legit_scores) / len(legit_scores) > sum(dga_scores) / len(dga_scores)
