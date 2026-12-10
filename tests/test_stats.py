"""Statistics checked against textbook values and independent implementations (statsmodels, scipy)."""

import math

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.weightstats import ttost_paired

from memdrift import stats


@pytest.mark.parametrize("k,n", [(8, 10), (0, 12), (12, 12), (37, 100), (1, 3)])
def test_wilson_matches_statsmodels(k, n):
    lo, hi = stats.wilson(k, n)
    ref = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert lo == pytest.approx(ref[0], abs=1e-9) and hi == pytest.approx(ref[1], abs=1e-9)


def test_beta_interval_uniform_prior():
    # Beta(1,1) with 0/0 is the uniform distribution: the 95% interval is (0.025, 0.975).
    assert stats.beta_interval(0, 0) == pytest.approx((0.025, 0.975))


def test_sign_test_known_values():
    assert stats.sign_test(12, 3) == pytest.approx(0.03515625)  # 2 * P(X >= 12 | 15, .5)
    assert stats.sign_test(0, 10) == pytest.approx(2 / 1024)
    assert stats.sign_test(0, 0) == 1.0


@pytest.mark.parametrize("n,q,expected", [(20, 0.75, 0.62), (40, 0.70, 0.70), (80, 0.65, 0.72), (10, 0.80, 0.38)])
def test_sign_power_matches_research_table(n, q, expected):
    # The power table in bench/v131/RESEARCH.md §6, computed independently there.
    assert stats.sign_power(n, q) == pytest.approx(expected, abs=0.006)


def test_paired_permutation_exact():
    # All five differences positive: only the all-plus and all-minus sign patterns are as extreme.
    assert stats.paired_permutation([1, 1, 1, 1, 1]) == pytest.approx(2 / 32)
    assert stats.paired_permutation([0, 0, 0]) == 1.0


def test_paired_permutation_monte_carlo_is_close_to_exact():
    rng = np.random.default_rng(3)
    d = rng.normal(0.3, 1, size=20)
    exact = stats.paired_permutation(d)
    mc = stats.paired_permutation(np.concatenate([d, [0.0]]), n_perm=200_000)  # 0 dropped, still 20 pairs
    assert mc == pytest.approx(exact)
    big = rng.normal(0.3, 1, size=30)
    assert 0 < stats.paired_permutation(big, n_perm=50_000) < 1


def test_cluster_bootstrap_counts_clusters_and_covers():
    # 10 documents x 10 facts; facts within a document are strongly correlated.
    rng = np.random.default_rng(2)
    doc_means = rng.normal(0, 1, 10)
    values = np.repeat(doc_means, 10) + rng.normal(0, 0.1, 100)
    clusters = np.repeat(np.arange(10), 10)
    iv = stats.cluster_bootstrap(values, clusters=clusters, B=4000)
    assert iv.n_items == 100 and iv.n_clusters == 10
    assert iv.lo <= iv.estimate <= iv.hi
    # Treating correlated facts as independent understates uncertainty by about sqrt(10).
    iv_items = stats.cluster_bootstrap(values, B=4000)
    assert (iv.hi - iv.lo) > 2 * (iv_items.hi - iv_items.lo)


def test_non_inferiority_direction():
    better = stats.non_inferior([0.02] * 40 + [0.0] * 40, margin=0.05)
    assert better.passed and better.lower > -0.05
    worse = stats.non_inferior([-0.10] * 40 + [-0.06] * 40, margin=0.05)
    assert not worse.passed


def test_tost_matches_statsmodels():
    rng = np.random.default_rng(7)
    base = rng.normal(0.7, 0.1, 60)
    chal = base + rng.normal(0.01, 0.05, 60)
    ours = stats.tost_paired(chal - base, margin=0.05)
    ref = ttost_paired(chal, base, -0.05, 0.05)[0]
    assert ours == pytest.approx(ref, rel=1e-9)


def test_power_and_sample_size_round_trip():
    # Normal-approximation check: sd 0.18, delta 0.05 needs about ((1.96+0.84)*0.18/0.05)^2 = 102 pairs.
    n = stats.n_for_power(0.18, 0.05)
    assert 100 <= n <= 106
    assert stats.paired_t_power(0.18, 0.05, n) >= 0.8 > stats.paired_t_power(0.18, 0.05, n - 1)
    assert stats.detectable_effect(0.18, n) == pytest.approx(0.05, abs=0.002)


def test_holm_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.005, 0.2]
    assert stats.holm(p) == pytest.approx(list(multipletests(p, method="holm")[1]))


def test_kappa_and_pi_textbook():
    # The common 2x2 example: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> kappa 0.4.
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert stats.percent_agreement(a, b) == pytest.approx(0.7)
    assert stats.cohen_kappa(a, b) == pytest.approx(0.4)
    # Scott's pi pools the marginals: pe = .55^2 + .45^2 = .505 -> (0.7 - .505) / .495.
    assert stats.scott_pi(a, b) == pytest.approx((0.7 - 0.505) / 0.495)
    assert stats.cohen_kappa(a, a) == 1.0


def test_agreement_interval_contains_estimate():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    iv = stats.agreement_ci(a, b, B=1000)
    assert iv.lo < 0.4 < iv.hi


def test_ppi_corrects_a_biased_judge():
    rng = np.random.default_rng(11)
    truth_all = (rng.random(5000) < 0.6).astype(float)  # true rate 0.6
    judge_all = np.clip(truth_all + (rng.random(5000) < 0.15), 0, 1)  # judge says "yes" too often
    lab = np.arange(300)
    unl = np.arange(300, 5000)
    naive = judge_all[unl].mean()
    iv = stats.ppi_mean(truth_all[lab], judge_all[lab], judge_all[unl])
    assert naive > 0.62  # the judge alone is biased upwards
    assert iv.lo < 0.6 < iv.hi
    assert abs(iv.estimate - 0.6) < abs(naive - 0.6)


def test_length_control_removes_a_pure_length_effect():
    rng = np.random.default_rng(5)
    n = 400
    dlen = rng.normal(0, 200, n)
    p_win = 1 / (1 + np.exp(-(0.0 + 2.0 * np.tanh(dlen / dlen.std()))))
    # The challenger is usually longer, so its raw win rate is inflated by length alone.
    dlen = dlen + 150
    p_win = 1 / (1 + np.exp(-(2.0 * np.tanh((dlen - 150) / 200 + 150 / 200))))
    y = (rng.random(n) < p_win).astype(float)
    res = stats.length_controlled_winrate(y, dlen, clusters=np.arange(n) // 4)
    assert res.raw > 0.6
    assert res.length_coef > 0
    assert res.controlled < res.raw
    assert res.n_clusters == 100
    assert 0 <= res.lo <= res.controlled <= res.hi <= 1
    assert math.isfinite(res.controlled)
