"""Character bigram model for the bigram_score feature.

A bigram is a pair of neighboring characters: "google" has the bigrams
"go", "oo", "og", "gl", "le". Real domain names are built from pieces of
words, so some pairs ("in", "er") are common and others ("qx", "zj") almost
never appear. DGA names are often random characters, so their pairs look
unusual.

The model learns how often each character follows another in legitimate
names, then scores a new name by how oridinary its pairs look. Fit it on
legitimate names from the training split only. Fitting on all data would
leak test information into the feature.
"""

import math
from collections import Counter


class BigramModel:
    """Character bigram model with add-one smoothing.

    Usage:
        model = BigramModel().fit(legit_training_names)
        model.score("google")    # close to 0: ordinary pairs
        model.score("xqzvkj")    # more negative: unusual pairs

    Names must already be normalized with normalize_domain().
    """

    def __init__(self):
        self.pair_counts = Counter()   # "go" -> times "o" followed "g"
        self.first_counts = Counter()  # "g"  -> pairs that start with "g"
        self.vocab_size = 0            # 0 means "not fitted yet"
        self.mean_score = None

    def fit(self, names):
        """Count the character pairs in names and return the fitted model.

        names: legitimate, normalized names from the training split only.
        Raises ValueError if no name has two or more characters.
        """
        names = list(names)
        self.pair_counts = Counter()
        self.first_counts = Counter()
        self.vocab_size = 0
        self.mean_score = None

        characters = set()
        for name in names:
            characters.update(name)
            for first, second in zip(name, name[1:]):
                self.pair_counts[first + second] += 1
                self.first_counts[first] += 1

        if not self.pair_counts:
            raise ValueError("need at least one name with two or more characters")

        # Every character seen in training, plus one slot shared by all
        # characters never seen in training.
        self.vocab_size = len(characters) + 1

        # Short names have no pairs; they will get the average training score.
        scores = [self._mean_log_probability(name)
                  for name in names if len(name) >= 2]
        self.mean_score = sum(scores) / len(scores)
        return self

    def probability(self, first, second):
        """Return the smoothed probability that `second` comes right after `first`.

        Add-one smoothing pretends every pair was seen one extra time:

            (times the pair was seen + 1) / (pairs starting with first + vocab size)

        The result is never 0, so a pair never seen in training still has a
        small probability instead of breaking the log.
        """
        self._check_fitted()
        pair = self.pair_counts[first + second]
        total = self.first_counts[first]
        return (pair + 1) / (total + self.vocab_size)

    def score(self, name):
        """Return the mean natural-log probability of the name's character pairs.

        Always negative. Closer to 0 means the pairs look like the training
        names; more negative means unusual pairs.

        A name with fewer than two characters has no pairs, so it gets
        mean_score, the average score of the training names.
        """
        self._check_fitted()
        if len(name) < 2:
            return self.mean_score
        return self._mean_log_probability(name)

    def _mean_log_probability(self, name):
        """Average log probability over the pairs of a name with 2+ characters."""
        logs = [math.log(self.probability(first, second))
                for first, second in zip(name, name[1:])]
        return sum(logs) / len(logs)

    def _check_fitted(self):
        if self.vocab_size == 0:
            raise RuntimeError("call fit() before using the model")
