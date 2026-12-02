"""Tests for dga_detection.features."""

from pathlib import Path

import pandas as pd
import pytest

from dga_detection.features import normalize_domain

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
