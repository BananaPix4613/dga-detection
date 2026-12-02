"""Feature extraction for DGA detection.

Every function here is pure: it takes a string and returns a value with no side
effects, so the same code runs in the Colab notebooks and in the CLI.
"""

import ipaddress

import tldextract

# Use the public suffix list bundled with tldextract instead of downloading the
# latest one, so results are the same offline, in tests, and in Colab.
# Private suffixes (ddns.net, blogspot.com, ...) count as suffixes, so
# "abc123.ddns.net" becomes "abc123".
_EXTRACT = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True,
)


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
