"""Statistics for paired, small-sample evaluation (DESIGN.md §10).

Conventions:
- A *difference* is always challenger minus baseline, oriented so that higher is better.
  For a measure where lower is better (an error rate), pass the negated difference.
- Items are clustered (several facts or questions per document, documents per bank). Interval
  methods that take `clusters` resample whole clusters, and report how many there were.
- Proportions use Wilson or Beta intervals, never the normal approximation (Bowyer et al. 2025).
- Every resampling function takes a seed, so reports are reproducible.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

# ---------------------------------------------------------------------------------------------
# Proportions


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return (0.0, 1.0)
    z = sps.norm.ppf(0.5 + conf / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def beta_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Equal-tailed credible interval under a uniform Beta(1, 1) prior."""
    a, b = k + 1, n - k + 1
    return (float(sps.beta.ppf((1 - conf) / 2, a, b)), float(sps.beta.ppf(0.5 + conf / 2, a, b)))


# ---------------------------------------------------------------------------------------------
# Paired binary outcomes: sign test / McNemar


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on decisive pairs (ties excluded). Same as exact McNemar."""
    n = wins + losses
    if n == 0:
        return 1.0
    return float(sps.binomtest(wins, n, 0.5, alternative="two-sided").pvalue)


mcnemar_exact = sign_test  # b = baseline-wrong/challenger-right, c = the reverse


def sign_power(n_decisive: int, q: float, alpha: float = 0.05) -> float:
    """Power of the exact two-sided sign test when the true win share among decisive pairs is q."""
    reject = [k for k in range(n_decisive + 1) if sign_test(k, n_decisive - k) <= alpha]
    return float(sum(sps.binom.pmf(k, n_decisive, q) for k in reject))


# ---------------------------------------------------------------------------------------------
# Paired continuous differences


def paired_permutation(diffs: Sequence[float], n_perm: int = 100_000, seed: int = 0, *,
                       alternative: str = "two-sided", margin: float = 0.0) -> float:
    """Sign-flip permutation test for paired differences.

    - `alternative="two-sided"`: tests H0: mean(diffs) == 0 (with `margin=0.0`).
    - `alternative="less"`: shifts `diffs + margin` and tests H1: mean(diffs) < -margin.
    Exact `2^n` enumeration up to 20 non-zero pairs; Monte Carlo above that (with +1 correction).
    """
    if alternative not in ("two-sided", "less"):
        raise ValueError(f"unsupported alternative {alternative!r}; expected 'two-sided' or 'less'")
    d = np.asarray(diffs, dtype=float) + margin
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    if alternative == "less":
        observed = float(d.sum())
        if observed >= 0.0:
            return 1.0
        if n <= 20:
            signs = np.array(list(itertools.product((1, -1), repeat=n)))
            sums = signs @ d
            return float(np.mean(sums <= observed + 1e-12))
        rng = np.random.default_rng(seed)
        signs = rng.choice((1.0, -1.0), size=(n_perm, n))
        sums = signs @ d
        return float((np.sum(sums <= observed + 1e-12) + 1) / (n_perm + 1))
    observed = abs(d.sum())
    if n <= 20:
        signs = np.array(list(itertools.product((1, -1), repeat=n)))
        sums = np.abs(signs @ d)
        return float(np.mean(sums >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_perm, n))
    sums = np.abs(signs @ d)
    return float((np.sum(sums >= observed - 1e-12) + 1) / (n_perm + 1))


@dataclass
class Interval:
    estimate: float
    lo: float
    hi: float
    n_items: int
    n_clusters: int


def cluster_bootstrap(values: Sequence[float], clusters: Sequence | None = None,
                      stat: Callable[[np.ndarray], float] = np.mean, conf: float = 0.95,
                      B: int = 10_000, seed: int = 0, one_sided_lower: bool = False) -> Interval:
    """Percentile bootstrap resampling whole clusters (each item its own cluster if None).

    With one_sided_lower, `lo` is the one-sided lower bound at `conf` and `hi` is +inf.
    """
    v = np.asarray(values, dtype=float)
    ids = np.asarray(clusters if clusters is not None else np.arange(len(v)))
    groups = [v[ids == c] for c in dict.fromkeys(ids.tolist())]
    rng = np.random.default_rng(seed)
    k = len(groups)
    boots = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, k, size=k)
        boots[b] = stat(np.concatenate([groups[i] for i in pick]))
    est = float(stat(v))
    if one_sided_lower:
        return Interval(est, float(np.quantile(boots, 1 - conf)), math.inf, len(v), k)
    tail = (1 - conf) / 2
    return Interval(est, float(np.quantile(boots, tail)), float(np.quantile(boots, 1 - tail)), len(v), k)


@dataclass
class NonInferiority:
    estimate: float
    lower: float
    margin: float
    passed: bool
    n_items: int
    n_clusters: int


def non_inferior(diffs: Sequence[float], margin: float, clusters: Sequence | None = None,
                 conf: float = 0.95, B: int = 10_000, seed: int = 0) -> NonInferiority:
    """Challenger is no worse if the one-sided lower bound of the mean difference exceeds -margin.

    `diffs` are challenger minus baseline with higher = better; `margin` is positive (0.05 = 5 pts).
    """
    iv = cluster_bootstrap(diffs, clusters, conf=conf, B=B, seed=seed, one_sided_lower=True)
    return NonInferiority(iv.estimate, iv.lo, margin, iv.lo > -margin, iv.n_items, iv.n_clusters)


def tost_paired(diffs: Sequence[float], margin: float, alpha: float = 0.05) -> float:
    """Two one-sided t-tests for equivalence within ±margin. Returns the TOST p-value."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_low = sps.t.sf((d.mean() + margin) / se, n - 1)     # H0: mean <= -margin
    p_high = sps.t.cdf((d.mean() - margin) / se, n - 1)   # H0: mean >= +margin
    return float(max(p_low, p_high))


def paired_t_power(sd: float, delta: float, n: int, alpha: float = 0.05) -> float:
    """Power of a two-sided paired t-test to detect a mean difference `delta` with diff SD `sd`."""
    df = n - 1
    nc = delta / (sd / math.sqrt(n))
    crit = sps.t.ppf(1 - alpha / 2, df)
    return float(sps.nct.sf(crit, df, nc) + sps.nct.cdf(-crit, df, nc))


def n_for_power(sd: float, delta: float, power: float = 0.8, alpha: float = 0.05, n_max: int = 100_000) -> int:
    """Smallest n of pairs giving the requested paired t-test power."""
    n = 2
    while n <= n_max and paired_t_power(sd, delta, n, alpha) < power:
        n += 1
    return n


def detectable_effect(sd: float, n: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Smallest mean difference detectable at this n (reported when a comparison is underpowered)."""
    lo, hi = 0.0, 10 * sd + 1e-9
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if paired_t_power(sd, mid, n, alpha) < power else (lo, mid)
    return hi


# ---------------------------------------------------------------------------------------------
# Multiplicity


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


# ---------------------------------------------------------------------------------------------
# Agreement (judge vs judge, judge vs human)


def percent_agreement(a: Sequence, b: Sequence) -> float:
    return float(np.mean([x == y for x, y in zip(a, b, strict=True)]))


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa: chance agreement from each rater's own label distribution."""
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = percent_agreement(a, b)
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in labels)
    return 1.0 if pe == 1 else float((po - pe) / (1 - pe))


def scott_pi(a: Sequence, b: Sequence) -> float:
    """Scott's pi: chance agreement from the pooled label distribution (Thakur et al. 2025)."""
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = percent_agreement(a, b)
    pe = sum(((list(a).count(c) + list(b).count(c)) / (2 * n)) ** 2 for c in labels)
    return 1.0 if pe == 1 else float((po - pe) / (1 - pe))


def agreement_ci(a: Sequence, b: Sequence, measure: Callable[[Sequence, Sequence], float] = cohen_kappa,
                 conf: float = 0.95, B: int = 5_000, seed: int = 0) -> Interval:
    """Bootstrap interval for an agreement statistic, resampling items."""
    a, b = list(a), list(b)
    rng = np.random.default_rng(seed)
    n = len(a)
    boots = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        aa, bb = [a[i] for i in idx], [b[i] for i in idx]
        boots.append(measure(aa, bb))
    tail = (1 - conf) / 2
    return Interval(measure(a, b), float(np.quantile(boots, tail)), float(np.quantile(boots, 1 - tail)), n, n)


# ---------------------------------------------------------------------------------------------
# Prediction-powered inference (Angelopoulos et al. 2023)


def ppi_mean(y_human: Sequence[float], yhat_labeled: Sequence[float], yhat_unlabeled: Sequence[float],
             conf: float = 0.95) -> Interval:
    """Bias-corrected mean of a judge label, using a small human-labelled subset.

    estimate = mean(judge on all unlabelled items) + mean(human - judge on the labelled items).
    The interval combines both variances (normal approximation; the paper's mean estimator).
    """
    y = np.asarray(y_human, dtype=float)
    f_lab = np.asarray(yhat_labeled, dtype=float)
    f_unl = np.asarray(yhat_unlabeled, dtype=float)
    rectifier = y - f_lab
    est = f_unl.mean() + rectifier.mean()
    se = math.sqrt(f_unl.var(ddof=1) / len(f_unl) + rectifier.var(ddof=1) / len(y))
    z = sps.norm.ppf(0.5 + conf / 2)
    return Interval(float(est), float(est - z * se), float(est + z * se), len(y) + len(f_unl), len(y) + len(f_unl))


# ---------------------------------------------------------------------------------------------
# Length-controlled pairwise win rate (Dubois et al. 2024, simplified)


@dataclass
class LengthControlled:
    raw: float
    controlled: float
    lo: float
    hi: float
    length_coef: float
    n_items: int
    n_clusters: int


def length_controlled_winrate(outcomes: Sequence[float], dlen: Sequence[float], clusters: Sequence | None = None,
                              conf: float = 0.95) -> LengthControlled:
    """Win rate with the length difference regressed out.

    outcomes: 1 win, 0 loss, 0.5 tie (challenger's view). dlen: challenger minus baseline length.
    Fits logit P(win) = b0 + b1 * tanh(dlen / sd(dlen)) as a binomial GLM with cluster-robust
    errors, and reports expit(b0): the predicted win rate at equal length. Dubois et al. add
    per-instruction terms and a mixed model; this keeps their length term and clusters instead.
    """
    import statsmodels.api as sm

    y = np.asarray(outcomes, dtype=float)
    d = np.asarray(dlen, dtype=float)
    sd = d.std() or 1.0
    X = sm.add_constant(np.tanh(d / sd))
    groups = np.asarray(clusters) if clusters is not None else np.arange(len(y))
    _, group_codes = np.unique(groups, return_inverse=True)
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": group_codes})
    b0, b1 = fit.params
    se0 = fit.bse[0]
    z = sps.norm.ppf(0.5 + conf / 2)
    expit = lambda x: 1 / (1 + math.exp(-x))  # noqa: E731
    return LengthControlled(float(y.mean()), expit(b0), expit(b0 - z * se0), expit(b0 + z * se0), float(b1),
                            len(y), len(np.unique(groups)))
