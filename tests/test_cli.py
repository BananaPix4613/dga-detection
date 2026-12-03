"""Tests for dga_detection.model and dga_detection.cli.

Most tests use a tiny stand-in model fit in a fraction of a second on the
300-row sample, so they pass on a fresh clone without the 63 MB real model.
The last two tests use the real model and are skipped if it isn't in models/.
"""

from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dga_detection.bigram import BigramModel
from dga_detection.cli import format_result, main, read_domain_file
from dga_detection.features import (FEATURE_COLUMNS, build_feature_frame,
                                    normalize_domain)
from dga_detection.model import (DEFAULT_MODEL_PATH, DGA, INVALID, LEGIT,
                                 classify, load_model)

SAMPLE_CSV = Path(__file__).parent.parent / "data" / "samples" / "sample.csv"

# Clear-cut examples. The stand-in model gives them DGA probabilities of about
# 0.03 and 0.998, and the real model 0.015 and 1.000.
LEGIT_DOMAIN = "google.com"
DGA_DOMAIN = "xjwqkzpvbtrm.biz"

needs_real_model = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(),
    reason="models/dga_model.joblib not downloaded",
)


@pytest.fixture(scope="module")
def bundle():
    """A small bundle shaped like the one the training notebook saves."""
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)
    sample["name"] = sample["domain"].map(normalize_domain)
    sample = sample[sample["name"] != ""]
    bigram_model = BigramModel().fit(sample.loc[sample["is_dga"] == 0, "name"])
    classifier = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    classifier.fit(build_feature_frame(sample["name"], bigram_model), sample["is_dga"])
    return {
        "classifier": classifier,
        "classifier_name": "logistic_regression",
        "bigram_model": bigram_model,
        "feature_columns": list(FEATURE_COLUMNS),
        "sklearn_version": version("scikit-learn"),
        "tldextract_version": version("tldextract"),
        "code_commit": "test",
        "trained_on": "2026-12-03",
        "train_rows": len(sample),
    }


@pytest.fixture(scope="module")
def model_path(bundle, tmp_path_factory):
    """The stand-in bundle saved to a temporary file, as the CLI expects."""
    path = tmp_path_factory.mktemp("models") / "test_model.joblib"
    joblib.dump(bundle, path)
    return path


def run_cli(model_path, *args):
    """Run the CLI with the stand-in model and return its exit code."""
    return main([*args, "--model", str(model_path)])


# ---- load_model ----

def test_load_model_returns_the_bundle(model_path):
    loaded = load_model(model_path)
    assert loaded["feature_columns"] == FEATURE_COLUMNS
    assert loaded["classifier_name"] == "logistic_regression"


def test_load_model_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="no model file"):
        load_model(tmp_path / "missing.joblib")


def test_load_model_rejects_a_file_that_is_not_a_bundle(tmp_path):
    path = tmp_path / "list.joblib"
    joblib.dump(["not", "a", "bundle"], path)
    with pytest.raises(ValueError, match="not a model bundle"):
        load_model(path)


def test_load_model_rejects_missing_keys(bundle, tmp_path):
    path = tmp_path / "partial.joblib"
    joblib.dump({"classifier": bundle["classifier"]}, path)
    with pytest.raises(ValueError, match="missing"):
        load_model(path)


def test_load_model_rejects_other_feature_columns(bundle, tmp_path):
    path = tmp_path / "reordered.joblib"
    joblib.dump({**bundle, "feature_columns": FEATURE_COLUMNS[::-1]}, path)
    with pytest.raises(ValueError, match="expects features"):
        load_model(path)


def test_load_model_warns_on_other_versions(bundle, tmp_path):
    path = tmp_path / "old.joblib"
    joblib.dump({**bundle, "sklearn_version": "0.0"}, path)
    with pytest.warns(UserWarning, match="scikit-learn 0.0"):
        loaded = load_model(path)
    assert loaded["sklearn_version"] == "0.0"  # still loads


# ---- classify ----

def test_classify_labels_clear_examples(bundle):
    results = classify([LEGIT_DOMAIN, DGA_DOMAIN], bundle)
    assert [r["label"] for r in results] == [LEGIT, DGA]
    assert [r["name"] for r in results] == ["google", "xjwqkzpvbtrm"]


def test_confidence_is_the_probability_of_the_label(bundle):
    for result in classify([LEGIT_DOMAIN, DGA_DOMAIN, "wikipedia.org"], bundle):
        p = result["dga_probability"]
        assert 0.0 <= p <= 1.0
        if result["label"] == DGA:
            assert result["confidence"] == p
        else:
            assert result["confidence"] == pytest.approx(1.0 - p)
        assert result["confidence"] >= 0.5


def test_classify_marks_invalid_input_and_keeps_order(bundle):
    domains = [LEGIT_DOMAIN, "", "1.2.3.4", "co.uk", "   ", DGA_DOMAIN]
    results = classify(domains, bundle)
    assert [r["domain"] for r in results] == domains
    assert [r["label"] for r in results] == [LEGIT, INVALID, INVALID, INVALID, INVALID, DGA]
    for result in results[1:5]:
        assert result["dga_probability"] is None
        assert result["confidence"] is None


def test_classify_normalizes_raw_domains(bundle):
    plain, messy = classify([LEGIT_DOMAIN, "  MAIL.Google.COM. "], bundle)
    assert messy["name"] == "google"
    assert messy["dga_probability"] == pytest.approx(plain["dga_probability"])


def test_batch_gives_the_same_answers_as_one_at_a_time(bundle):
    domains = [LEGIT_DOMAIN, "", DGA_DOMAIN, "1.2.3.4", "wikipedia.org", "abc123.ddns.net"]
    batch = classify(domains, bundle)
    single = [classify([domain], bundle)[0] for domain in domains]
    for in_batch, alone in zip(batch, single):
        assert in_batch["label"] == alone["label"]
        if alone["dga_probability"] is not None:
            assert in_batch["dga_probability"] == pytest.approx(alone["dga_probability"])


@pytest.mark.parametrize(
    "domain",
    ["x.com", "7.com", "123456.com", "a1b2c3.net", "my-site.com",
     "a-b-c-d.org", "under_score.com", "abc123.ddns.net"],
)
def test_classify_short_digit_and_hyphen_names_do_not_crash(bundle, domain):
    [result] = classify([domain], bundle)
    assert result["label"] in (LEGIT, DGA)
    assert 0.5 <= result["confidence"] <= 1.0


def test_classify_nothing_valid_skips_the_model(bundle):
    assert classify([], bundle) == []
    results = classify(["", "1.2.3.4"], bundle)
    assert [r["label"] for r in results] == [INVALID, INVALID]


# ---- format_result ----

@pytest.mark.parametrize(
    "result, expected",
    [
        ({"domain": "google.com", "label": LEGIT, "confidence": 0.98456},
         "legit    0.985  google.com"),
        ({"domain": "xjwqkzpvbtrm.biz", "label": DGA, "confidence": 1.0},
         "DGA      1.000  xjwqkzpvbtrm.biz"),
        ({"domain": "1.2.3.4", "label": INVALID, "confidence": None},
         "invalid    -    1.2.3.4  (not a domain name)"),
        ({"domain": "", "label": INVALID, "confidence": None},
         "invalid    -    ''  (not a domain name)"),
    ],
)
def test_format_result(result, expected):
    assert format_result(result) == expected


# ---- read_domain_file ----

def test_read_domain_file_skips_blanks_and_comments(tmp_path):
    path = tmp_path / "domains.txt"
    # utf-8-sig writes the byte-order mark that PowerShell adds.
    path.write_text("# my list\ngoogle.com\n\n  xjwqkzpvbtrm.biz  \n",
                    encoding="utf-8-sig")
    assert read_domain_file(path) == ["google.com", "xjwqkzpvbtrm.biz"]


# --- the command line ----

def test_cli_one_domain(model_path, capsys):
    assert run_cli(model_path, LEGIT_DOMAIN) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(LEGIT)
    assert lines[0].endswith(LEGIT_DOMAIN)


def test_cli_several_domains_in_order(model_path, capsys):
    assert run_cli(model_path, LEGIT_DOMAIN, DGA_DOMAIN, "1.2.3.4") == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [LEGIT, DGA, INVALID]
    assert "not a domain name" in lines[2]


def test_cli_file(model_path, tmp_path, capsys):
    path = tmp_path / "domains.txt"
    path.write_text(f"# test list\n{LEGIT_DOMAIN}\n\n{DGA_DOMAIN}\n", encoding="utf-8")
    assert run_cli(model_path, "--file", str(path)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[-1] for line in lines] == [LEGIT_DOMAIN, DGA_DOMAIN]


def test_cli_domains_and_file_together(model_path, tmp_path, capsys):
    path = tmp_path / "domains.txt"
    path.write_text(f"{DGA_DOMAIN}\n", encoding="utf-8")
    assert run_cli(model_path, LEGIT_DOMAIN, "--file", str(path)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[-1] for line in lines] == [LEGIT_DOMAIN, DGA_DOMAIN]


@pytest.mark.parametrize("domain", ["", "   ", "1.2.3.4", "co.uk", "."])
def test_cli_invalid_input_is_reported_not_crashed(model_path, capsys, domain):
    assert run_cli(model_path, domain) == 0
    out = capsys.readouterr().out
    assert out.startswith(INVALID)
    assert "not a domain name" in out


@pytest.mark.parametrize("domain", ["x.com", "123456.com", "my-site.com", "a-b-c-d.org"])
def test_cli_edge_cases_get_a_label(model_path, capsys, domain):
    assert run_cli(model_path, domain) == 0
    label, confidence, shown = capsys.readouterr().out.split()
    assert label in (LEGIT, DGA)
    assert 0.5 <= float(confidence) <= 1.0
    assert shown == domain


def test_cli_without_domains_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2
    assert "give at least one domain" in capsys.readouterr().err


def test_cli_missing_model_file(tmp_path, capsys):
    code = main([LEGIT_DOMAIN, "--model", str(tmp_path / "missing.joblib")])
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no model file" in captured.err


def test_cli_missing_domain_file(model_path, tmp_path, capsys):
    assert run_cli(model_path, "--file", str(tmp_path / "missing.txt")) == 1
    assert "can't read" in capsys.readouterr().err


def test_cli_empty_domain_file(model_path, tmp_path, capsys):
    path = tmp_path / "empty.txt"
    path.write_text("# nothing here\n\n", encoding="utf-8")
    assert run_cli(model_path, "--file", str(path)) == 1
    assert "no domains to check" in capsys.readouterr().err


# ---- the real model, only if it has been downloaded ----

@needs_real_model
def test_real_model_labels_clear_examples():
    results = classify([LEGIT_DOMAIN, DGA_DOMAIN], load_model())
    assert [r["label"] for r in results] == [LEGIT, DGA]


@needs_real_model
def test_cli_uses_the_real_model_by_default(capsys):
    assert main([LEGIT_DOMAIN]) == 0
    assert capsys.readouterr().out.startswith(LEGIT)
