"""Exact tests, intervals and length-normalised scores for the diagnostics.

Standard library only, so these helpers can be tested without the analysis
dependencies.
"""

import math

# Two-sided 95 percent normal quantile.
Z95 = 1.959963984540054


def wilson_interval(k, n, z=Z95):
    """Wilson score interval for the proportion k / n, as (low, high)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # The bounds are exactly 0 for k = 0 and exactly 1 for k = n.
    low = 0.0 if k == 0 else centre - half
    high = 1.0 if k == n else centre + half
    return low, high


def binom_pmf(k, n, p):
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def binom_test(k, n, p=0.5):
    """Exact two-sided binomial test of k successes in n trials.

    Sums the probabilities of all outcomes that are no more likely than the
    observed one. For p = 0.5 this is twice the smaller tail.
    """
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    # The small relative tolerance keeps outcomes exactly as likely as the
    # observed one when floating-point rounding separates them.
    observed = binom_pmf(k, n, p) * (1 + 1e-7)
    total = sum(
        q for q in (binom_pmf(i, n, p) for i in range(n + 1)) if q <= observed
    )
    return min(1.0, total)


def sign_test(n_plus, n_minus):
    """Exact two-sided sign test on the discordant pairs of a paired design."""
    if n_plus + n_minus == 0:
        return 1.0
    return binom_test(n_plus, n_plus + n_minus, 0.5)


def length_normalised(logprob, n_tokens, alpha):
    """Log probability divided by n_tokens ** alpha.

    alpha = 0 is the summed log probability, alpha = 1 the mean per-token
    log probability, and alpha = 0.5 the sub-linear normalisation SLLN-LP.
    """
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be positive, got {n_tokens}")
    return logprob / n_tokens**alpha


def choose(logprob_a, n_a, logprob_b, n_b, alpha=0.0):
    """Slot with the higher length-normalised score.

    Ties go to B, as in src/score.py.
    """
    score_a = length_normalised(logprob_a, n_a, alpha)
    score_b = length_normalised(logprob_b, n_b, alpha)
    return "A" if score_a > score_b else "B"
