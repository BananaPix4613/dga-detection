"""Load the saved model bundle and label domains with it.

The training notebook saves one joblib file, models/dga_model.joblib, holding
the classifier, the bigram model, and facts about how it was trained. This
module loads that file and turns raw domains into labels with a confidence
score. The CLI uses it, and the evaluation notebooks can too.
"""

import warnings
from importlib.metadata import version
from pathlib import Path

import joblib

from dga_detection.features import (FEATURE_COLUMNS, build_feature_frame,
                                    normalize_domain)

# models/dga_model.joblib in the repo, found from this file's location so the
# CLI works no matter which folder it is run from.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "dga_model.joblib"
)

# A domain is labeled DGA when its DGA probability is above this. It matches
# what the classifier's own predict() does with two classes.
THRESHOLD = 0.5

LEGIT = "legit"
DGA = "DGA"
INVALID = "invalid"

# Keys the CLI needs from the bundle saved by the training notebook.
REQUIRED_KEYS = {"classifier", "bigram_model", "feature_columns",
                 "sklearn_version", "tldextract_version"}


def load_model(path=DEFAULT_MODEL_PATH):
    """Load a model bundle saved by the training notebook and check it.

    Raises FileNotFoundError if the file is missing. Raises ValueError if the
    file is not a bundle, or if its feature columns differ from FEATURE_COLUMNS
    (the classifier would get its features in the wrong order). Warns, but
    still loads, if the installed scikit-learn or tldextract version differs
    from the one used in training.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"no model file at {path}. Download dga_model.joblib from Google "
            "Drive (My Drive > dga-detection) into the models folder."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise ValueError(f"{path} is not a model bundle")
    missing = REQUIRED_KEYS - bundle.keys()
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")

    if bundle["feature_columns"] != FEATURE_COLUMNS:
        raise ValueError(
            f"the model expects features {bundle['feature_columns']}, "
            f"but this code builds {FEATURE_COLUMNS}"
        )

    for package, key in [("scikit-learn", "sklearn_version"),
                         ("tldextract", "tldextract_version")]:
        installed = version(package)
        if installed != bundle[key]:
            warnings.warn(
                f"the model was trained with {package} {bundle[key]}, but "
                f"{installed} is installed, so results may differ. "
                "Run: pip install -r requirements.txt",
                stacklevel=2,
            )
    return bundle


def classify(domains, bundle):
    """Label each raw domain as legit, DGA or invalid, with a confidence score.

    domains: raw domains like "mail.google.com". They are normalized here, so
        don't normalize them first.
    bundle: a dict from load_model().

    Returns one dict per domain, in the same order as the input:

        {"domain": "google.com", "name": "google", "label": "legit",
         "dga_probability": 0.015, "confidence": 0.985}

    confidence is the probability of the label given: dga_probability for DGA,
    1 - dga_probability for legit. A domain that normalizes to "" (empty
    input, an IP address, a bare suffix like "co.uk") gets the label "invalid"
    and None for both numbers.
    """
    domains = list(domains)
    names = [normalize_domain(domain) for domain in domains]
    valid_names = [name for name in names if name]

    # Score every valid name in one batch, which is much faster than one at a
    # time when checking a whole file.
    probabilities = []
    if valid_names:
        classifier = bundle["classifier"]
        features = build_feature_frame(valid_names, bundle["bigram_model"])
        # predict_proba has one column per class, in the order of classes_.
        # Find the column for class 1 (DGA) instead of assuming it is second.
        dga_column = list(classifier.classes_).index(1)
        probabilities = classifier.predict_proba(features)[:, dga_column]

    results = []
    position = 0  # next unused entry in probabilities
    for domain, name in zip(domains, names):
        result = {"domain": domain, "name": name, "label": INVALID,
                  "dga_probability": None, "confidence": None}
        if name:
            p = float(probabilities[position])
            position += 1
            result["dga_probability"] = p
            if p > THRESHOLD:
                result["label"] = DGA
                result["confidence"] = p
            else:
                result["label"] = LEGIT
                result["confidence"] = 1.0 - p
        results.append(result)
    return results
