"""Feature extraction for DGA detection.

Every function here is pure: it takes a string and returns a value with no side
effects, so the same code runs in the Colab notebooks and in the CLI.

The feature functions (length, entropy, ...) take a name that has already been
through normalize_domain(): lowercase, no subdomains, no suffix. An empty name
never raises an error; counts return 0 and ratios return 0.0.
"""

import ipaddress
import math
import string
from collections import Counter

import pandas as pd
import tldextract

# Use the public suffix list bundled with tldextract instead of downloading the
# latest one, so results are the same offline, in tests, and in Colab.
# Private suffixes (ddns.net, blogspot.com, ...) count as suffixes, so
# "abc123.ddns.net" becomes "abc123".
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)

# "y" is not a vowel. Only plain ASCII letters count as consonants, so
# digits, hyphens and underscores are neither.
VOWELS = frozenset("aeiou")
CONSONANTS = frozenset(string.ascii_lowercase) - VOWELS

# Column order of the feature table. Training and the CLI both use this list,
# so the model always sees the features in the same order.
FEATURE_COLUMNS = [
    "length",
    "entropy",
    "digit_ratio",
    "vowel_ratio",
    "max_consonant_run",
    "hyphen_count",
    "bigram_score",
]


def _is_ip_address(text):
    """Return True if text is an IPv4 or IPv6 address."""
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return True


def normalize_domain(domain):
    """Reduce a domain to its registered name, without subdomains or suffix.
    
    Lowercases, strips whitespace and dots from both ends, then uses the public
    suffix list to keep only the registered name:
    
        "mail.google.com" -> "google"
        "bbc.co.uk"       -> "bbc"
        "abc123.ddns.net" -> "abc123"
        "Google.COM."     -> "google"
        
    Returns "" when there is no name to judge: non-string or empty input, an IP
    address, or a bare suffix such as "co.uk". Callers treat "" as invalid input.
    """
    if not isinstance(domain, str):
        return ""
    text = domain.strip().lower().strip(".")
    if not text or _is_ip_address(text):
        return ""

    parts = _EXTRACT(text)

    # A private suffix on its own, like "blogspot.com", leaves no name.
    # Fall back to the public list so the result is "blogspot".
    if not parts.domain and parts.suffix:
        parts = _EXTRACT(text, include_psl_private_domains=False)

    # No known suffix, like a name cut off at "example.blogspot". The public
    # suffix list's default rule treats the last label as the suffix, so the
    # registered name is the label just before it.
    if not parts.suffix and parts.subdomain:
        return parts.subdomain.split(".")[-1]

    return parts.domain


def length(name):
    """Return the number of characters in the name.
    
        "google" -> 6
    """
    return len(name)


def entropy(name):
    """Return the Shannon entropy of the name in bits per character.
    
    Measures how unpredictable the characters are. Each distinct character c
    with share p(c) of the name adds -p(c) * log2(p(c)):
    
        "aaaa" -> 0.0   (one character, no surprise)
        "aabb" -> 1.0   (two characters, equally common)
        "abcd" -> 2.0   (four characters, equally common)

    Random-looking DGA names tend to score higher than real words.
    Returns 0.0 for an empty name.
    """
    if not name:
        return 0.0
    total = len(name)
    result = 0.0
    for count in Counter(name).values():
        p = count / total
        result -= p * math.log2(p)
    return result


def digit_ratio(name):
    """Return the share of characters that are digits 0-9.

        "abc123" -> 0.5

    Returns 0.0 for an empty name.
    """
    if not name:
        return 0.0
    digits = sum(1 for ch in name if ch in string.digits)
    return digits / len(name)


def vowel_ratio(name):
    """Return the share of characters that are vowels a, e, i, o, u.

    "y" is not a vowel. Digits and hyphens count toward the length.

        "google" -> 0.5
        "rhythm" -> 0.0

    Returns 0.0 for an empty name.
    """
    if not name:
        return 0.0
    vowels = sum(1 for ch in name if ch in VOWELS)
    return vowels / len(name)


def max_consonant_run(name):
    """Return the length of the longest run on consecutive consonants.

    A consonant is a letter a-z that is not a vowel ("y" counts). Any other
    character (vowel, digit, hyphen) ends the run.

        "google"   -> 2  ("gl")
        "strength" -> 4  ("ngth")
        "bc1df"    -> 2  (the digit splits "bc" and "df")

    Returns 0 for an empty name or a name with no consonants.
    """
    longest = 0
    current = 0
    for ch in name:
        if ch in CONSONANTS:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def hyphen_count(name):
    """Return the number of "-" characters in the name.

        "my-site" -> 1
    """
    return name.count("-")


def build_feature_frame(names, bigram_model):
    """Return a DataFrame with one row per name and one column per feature.

    names: a list or pandas Series of names already passed through
        normalize_domain(). Don't pass raw domains, and don't normalize twice:
        "info.com" -> "info" is right, but normalizing "info" again gives "".
    bigram_model: a fitted BigramModel (fit on legitimate training names only).

    Columns follow FEATURE_COLUMNS. If names is a Series, the result keeps its
    index, so the rows still line up with the labels. An empty name gets the
    same values the single functions give it (0, 0.0, and the model's
    mean_score), so callers should drop "" names before training.

    Raises ValueError if a name is not a string or still contains a dot, which
    means it was not normalized.
    """
    names = pd.Series(names, dtype=object)
    for name in names:
        if not isinstance(name, str) or "." in name:
            raise ValueError(
                f"expected a name from normalize_domain(), got {name!r}"
            )

    columns = {
        "length": [length(name) for name in names],
        "entropy": [entropy(name) for name in names],
        "digit_ratio": [digit_ratio(name) for name in names],
        "vowel_ratio": [vowel_ratio(name) for name in names],
        "max_consonant_run": [max_consonant_run(name) for name in names],
        "hyphen_count": [hyphen_count(name) for name in names],
        "bigram_score": [bigram_model.score(name) for name in names],
    }
    return pd.DataFrame(columns, index=names.index, columns=FEATURE_COLUMNS)
