"""Tests for dga_detection.features."""

import math
from pathlib import Path

import pandas as pd
import pytest

from dga_detection.bigram import BigramModel
from dga_detection.features import (
    FEATURE_COLUMNS,
    build_feature_frame,
    digit_ratio,
    entropy,
    hyphen_count,
    length,
    max_consonant_run,
    normalize_domain,
    vowel_ratio,
)

SAMPLE_CSV = Path(__file__).parent.parent / "data" / "samples" / "sample.csv"


@pytest.mark.parametrize(
    "domain, expected",
    [
        ("google.com", "google"),
        ("mail.google.com", "google"),        # one subdomain
        ("a.b.mail.google.com", "google"),    # several subdomains
        ("www.example.org", "example"),
        ("bbc.co.uk", "bbc"),                 # multi-part suffix
        ("news.bbc.co.uk", "bbc"),
        ("example.com.br", "example"),
        ("abc123.ddns.net", "abc123"),        # dynamic-DNS (private) suffix
        ("myblog.blogspot.com", "myblog"),
    ],
)
def test_keeps_only_registered_name(domain, expected):
    assert normalize_domain(domain) == expected


@pytest.mark.parametrize(
    "domain",
    [
        "Google.COM",         # uppercase
        "MAIL.Google.Com",
        "google.com.",        # trailing dot
        "  google.com  ",     # surrounding spaces
        " Google.com. \n",    # all of the above
        ".google.com",        # leading dot
    ],
)
def test_cleans_case_whitespace_and_dots(domain):
    assert normalize_domain(domain) == "google"


@pytest.mark.parametrize(
    "domain",
    ["", "   ", ".", "com", "co.uk", None, float("nan"), 12345],
)
def test_invalid_input_returns_empty_string(domain):
    assert normalize_domain(domain) == ""


@pytest.mark.parametrize("domain", ["128.238.197.33", "204.12.226.68", "::1"])
def test_ip_address_returns_empty_string(domain):
    assert normalize_domain(domain) == ""


@pytest.mark.parametrize(
    "domain, expected",
    [("blogspot.com", "blogspot"), ("ddns.net", "ddns")],
)
def test_bare_private_suffix_falls_back_to_public_list(domain, expected):
    assert normalize_domain(domain) == expected


@pytest.mark.parametrize(
    "domain, expected",
    [
        ("localhost", "localhost"),
        # Real rows cut off at 45 characters (from notebooks/01_explore.ipynb).
        ("friendlytambayaninternationalannex1.blogspot.",
         "friendlytambayaninternationalannex1"),
        ("a67ctn10f32d40hup42k37m19kwh24e61myf32o21h14.",
         "a67ctn10f32d40hup42k37m19kwh24e61myf32o21h14"),
        ("1027977498317036114_a559d1b6c22b2bef28ff70bff",
         "1027977498317036114_a559d1b6c22b2bef28ff70bff"),
    ],
)
def test_name_without_known_suffix(domain, expected):
    assert normalize_domain(domain) == expected


def test_sample_file_normalizes_without_errors():
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    names = [normalize_domain(domain) for domain in sample["domain"]]
    assert len(names) == len(sample)
    for name in names:
        assert isinstance(name, str)
        assert "." not in name
        assert name == name.strip().lower()


# ---------------------------------------------------------------------------
# Simple features. Inputs are already-normalized names.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [("google", 6), ("a", 1), ("abc-123", 7), ("", 0)],
)
def test_length(name, expected):
    assert length(name) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("aaaa", 0.0),
        ("a", 0.0),
        ("ab", 1.0),
        ("aabb", 1.0),
        ("abcd", 2.0),
        ("abcdefgh", 3.0),    # 8 equally common characters -> log2(8)
        ("google", 1.9182958340544893),
        ("", 0.0),
    ],
)
def test_entropy(name, expected):
    assert entropy(name) == pytest.approx(expected)


def test_entropy_is_never_negative_zero():
    # -0.0 == 0.0 is True, but it prints as "-0.0"; make sure we return 0.0.
    assert str(entropy("aaaa")) == "0.0"


def test_entropy_order_does_not_matter():
    assert entropy("abcabc") == pytest.approx(entropy("aabbcc"))


@pytest.mark.parametrize(
    "name, expected",
    [
        ("google", 0.0),
        ("abc123", 0.5),
        ("a1b2c3d4", 0.5),
        ("1234", 1.0),
        ("", 0.0),
    ],
)
def test_digit_ratio(name, expected):
    assert digit_ratio(name) == pytest.approx(expected)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("google", 0.5),
        ("aeiou", 1.0),
        ("rhythm", 0.0),      # "y" is not a vowel
        ("xkcd", 0.0),
        ("a1b2", 0.25),       # digits count toward the length
        ("", 0.0),
    ],
)
def test_vowel_ratio(name, expected):
    assert vowel_ratio(name) == pytest.approx(expected)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("google", 2),        # "gl"
        ("strength", 4),      # "ngth"
        ("rhythm", 6),        # "y" counts as a consonant
        ("xkcd", 4),
        ("aeiou", 0),
        ("bc1df", 2),         # a digit ends a run
        ("bc-df", 2),         # a hyphen ends a run
        ("12345", 0),
        ("", 0),
    ],
)
def test_max_consonant_run(name, expected):
    assert max_consonant_run(name) == expected


@pytest.mark.parametrize(
    "name, expected",
    [("google", 0), ("my-site", 1), ("a--b-c", 3), ("", 0)],
)
def test_hyphen_count(name, expected):
    assert hyphen_count(name) == expected


def test_features_on_sample_file():
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    for domain in sample["domain"]:
        name = normalize_domain(domain)
        assert length(name) == len(name)
        assert entropy(name) >= 0.0
        assert 0.0 <= digit_ratio(name) <= 1.0
        assert 0.0 <= vowel_ratio(name) <= 1.0
        assert 0 <= max_consonant_run(name) <= length(name)
        assert 0 <= hyphen_count(name) <= length(name)


# ---------------------------------------------------------------------------
# Feature table. Inputs are already-normalized names.
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model():
    # Same tiny model as tests/test_bigram.py: score("ab") is log(0.5).
    return BigramModel().fit(["ab", "abc"])


def test_frame_has_one_column_per_feature_in_order(tiny_model):
    frame = build_feature_frame(["ab", "google"], tiny_model)
    assert list(frame.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 7


def test_frame_has_one_row_per_name(tiny_model):
    frame = build_feature_frame(["ab", "google", "x1-y"], tiny_model)
    assert len(frame) == 3


def test_frame_known_values(tiny_model):
    row = build_feature_frame(["ab"], tiny_model).iloc[0]
    assert row["length"] == 2
    assert row["entropy"] == pytest.approx(1.0)
    assert row["digit_ratio"] == pytest.approx(0.0)
    assert row["vowel_ratio"] == pytest.approx(0.5)
    assert row["max_consonant_run"] == 1
    assert row["hyphen_count"] == 0
    assert row["bigram_score"] == pytest.approx(math.log(0.5))


def test_frame_empty_name_does_not_crash(tiny_model):
    row = build_feature_frame([""], tiny_model).iloc[0]
    assert row["length"] == 0
    assert row["entropy"] == 0.0
    assert row["digit_ratio"] == 0.0
    assert row["vowel_ratio"] == 0.0
    assert row["max_consonant_run"] == 0
    assert row["hyphen_count"] == 0
    assert row["bigram_score"] == tiny_model.mean_score


def test_frame_matches_single_functions(tiny_model):
    names = ["google", "abc123", "my-site", "xkcd", "a"]
    frame = build_feature_frame(names, tiny_model)
    for i, name in enumerate(names):
        row = frame.iloc[i]
        assert row["length"] == length(name)
        assert row["entropy"] == pytest.approx(entropy(name))
        assert row["digit_ratio"] == pytest.approx(digit_ratio(name))
        assert row["vowel_ratio"] == pytest.approx(vowel_ratio(name))
        assert row["max_consonant_run"] == max_consonant_run(name)
        assert row["hyphen_count"] == hyphen_count(name)
        assert row["bigram_score"] == pytest.approx(tiny_model.score(name))


def test_frame_keeps_series_index(tiny_model):
    # Rows must stay lined up with their labels after a split or a filter.
    names = pd.Series(["google", "ab"], index=[10, 42])
    frame = build_feature_frame(names, tiny_model)
    assert list(frame.index) == [10, 42]
    assert frame.loc[42, "length"] == 2


def test_frame_empty_input(tiny_model):
    frame = build_feature_frame([], tiny_model)
    assert len(frame) == 0
    assert list(frame.columns) == FEATURE_COLUMNS


@pytest.mark.parametrize("bad", ["google.com", "mail.google.com", None, 123])
def test_frame_rejects_names_that_were_not_normalized(tiny_model, bad):
    with pytest.raises(ValueError):
        build_feature_frame(["google", bad], tiny_model)


def test_frame_needs_fitted_bigram_model():
    with pytest.raises(RuntimeError):
        build_feature_frame(["google"], BigramModel())


def test_frame_on_sample_file():
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    names = sample["domain"].map(normalize_domain)
    names = names[names != ""]
    is_dga = sample.loc[names.index, "is_dga"]
    model = BigramModel().fit(names[is_dga == 0])

    frame = build_feature_frame(names, model)

    assert list(frame.columns) == FEATURE_COLUMNS
    assert len(frame) == len(names)
    assert frame.index.equals(names.index)
    assert frame.notna().all().all()
    assert (frame["length"] >= 1).all()
    assert frame["digit_ratio"].between(0.0, 1.0).all()
    assert frame["vowel_ratio"].between(0.0, 1.0).all()
    assert (frame["bigram_score"] < 0).all()
