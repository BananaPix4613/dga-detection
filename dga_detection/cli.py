"""Command-line checker: label domains as legitimate or DGA.

    python -m dga_detection.cli google.com
    python -m dga_detection.cli google.com xjwqkzpvbtrm.biz
    python -m dga_detection.cli --file domains.txt

Prints one line per domain: the label (legit, DGA or invalid), the confidence
in that label, and the domain.
"""

import argparse
import sys
from pathlib import Path

from dga_detection.model import DEFAULT_MODEL_PATH, INVALID, classify, load_model


def read_domain_file(path):
    """Return the domains in a text file, one per line.

    Whitespace around each line is removed. Blank lines and lines starting
    with "#" are skipped. "utf-8-sig" also reads files that start with the
    byte-order mark PowerShell adds when writing UTF-8.
    """
    domains = []
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#"):
                domains.append(line)
    return domains


def format_result(result):
    """Return one output line for a result from classify().

        legit    0.985  google.com
        DGA      1.000  xjwqkzpvbtrm.biz
        invalid    -    1.2.3.4  (not a domain name)
    """
    domain = result["domain"]
    if not domain.strip():
        domain = repr(domain)  # show '' or '   ' instead of nothing
    if result["label"] == INVALID:
        return f"{INVALID:<8} {'-':^5}  {domain}  (not a domain name)"
    return f"{result['label']:<8} {result['confidence']:.3f}  {domain}"


def build_parser():
    """Return the argument parser for the checker."""
    parser = argparse.ArgumentParser(
        prog="python -m dga_detection.cli",
        description="Label domain names as legitimate (legit) or generated "
                    "by malware (DGA), with a confidence score.",
    )
    parser.add_argument("domains", nargs="*", help="one or more domains to check")
    parser.add_argument("--file", type=Path,
                        help="text file with one domain per line")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH,
                        help="model file to use (default: models/dga_model.joblib)")
    return parser


def main(argv=None):
    """Run the checker and return the exit code.

    0: every domain was checked. 1: the model or the domain file could not be
    used. 2: bad arguments (argparse prints the usage and exits).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.domains and args.file is None:
        parser.error("give at least one domain or --file")

    domains = list(args.domains)
    if args.file is not None:
        try:
            domains += read_domain_file(args.file)
        except OSError as error:
            print(f"error: can't read {args.file}: {error.strerror}", file=sys.stderr)
            return 1
        if not domains:
            print(f"error: no domains to check in {args.file}", file=sys.stderr)
            return 1

    try:
        bundle = load_model(args.model)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    for result in classify(domains, bundle):
        print(format_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
