"""Fast unit tests (all CPU, < a few seconds total)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pilot"))

from coverage_threshold import distributions as dist
from coverage_threshold import estimation as est
from coverage_threshold.fitting import fit_kappa, fit_scalerl, onset_compute
from coverage_threshold.heldout import heldout_readout
from coverage_threshold.simulate import SimConfig, run
from coverage_threshold.subsets import spread_subsets
from coverage_threshold.theory import (constants_from_logistic, exact_readout, mixed_group_prob,
                                       readout_decomposition, relaxed_readout, s_eff,
                                       scalerl_sigmoid, step_response)


def test_mixed_group_prob_limits():
    assert mixed_group_prob(0.0, 8) == 0
    assert mixed_group_prob(1.0, 8) == 0
    assert mixed_group_prob(1e-4, 8) == pytest.approx(8e-4, rel=1e-2)


def test_exact_readout_limits_and_matches_step():
    p = dist.worked_example(20_000)
    C = np.array([1e-3, 5.0, 50.0, 1e9])
    R = exact_readout(p, C)
    assert R[0] == pytest.approx(p.mean())
    assert R[-1] == pytest.approx((p > 0).mean())
    assert np.all(np.diff(R) >= 0)
    np.testing.assert_allclose(R, step_response(p, C).mean(1))
    u, r = readout_decomposition(p, C)
    np.testing.assert_allclose(u + r, R)


def test_worked_example_constants():
    p = dist.worked_example(100_000)
    c = constants_from_logistic(0.35, np.log(0.05), 0.8)
    assert c.R0 == pytest.approx(0.078, abs=2e-3)
    assert p.mean() == pytest.approx(0.078, abs=2e-3)
    assert c.A == pytest.approx(0.65)
    assert c.C_mid == pytest.approx(20.0)
    assert c.B == pytest.approx(1.25)
    C = np.geomspace(1, 1e4, 50)
    gap = np.abs(c.curve(C) - exact_readout(p, C))
    assert gap.max() < 0.045
    assert gap[C > 5 * c.C_mid].max() < 0.012


def test_sigmoid_fit_recovers_logistic_theory():
    # logistic log p with no zeros: exact read-out reached-term is exactly the sigmoid
    p = dist.logistic_logp(200_000, 0.0, np.log(1e-3), 0.5, seed=1)
    C = np.geomspace(10, 1e6, 60)
    fit = fit_scalerl(C, exact_readout(p, C))
    assert fit.B == pytest.approx(2.0, rel=0.1)
    assert fit.C_mid == pytest.approx(1e3, rel=0.15)


def test_fit_kappa_recovers_shift():
    p = dist.worked_example(20_000)
    C = np.geomspace(2, 2000, 8)
    R = exact_readout(p, C, kappa=3.7)
    assert fit_kappa(p, C[:2], R[:2]) == pytest.approx(3.7, rel=0.02)


def test_pass_at_k_and_detection():
    k = np.array([0, 1, 512])
    n = np.full(3, 512)
    np.testing.assert_allclose(est.pass_at_k(k, n, 1), k / n)
    assert est.pass_at_k(k, n, 512)[1] == pytest.approx(1.0)
    assert est.detection_probability(0.005, 512) > 0.9


def test_histogram_summary_recovers_logistic():
    p = dist.logistic_logp(20_000, 0.3, np.log(0.05), 0.6, seed=2)
    k = est.simulate_counts(p, 512, seed=3)
    s = est.summarize_histogram(k, np.full(p.size, 512))
    assert s.A == pytest.approx(0.7, abs=0.02)
    assert s.mu == pytest.approx(np.log(0.05), abs=0.15)


def test_relaxed_readout_is_monotone_sigmoid_with_same_limits():
    p = dist.logistic_logp(5000, 0.3, np.log(0.05), 0.8, seed=4)
    C = np.geomspace(1, 1e5, 40)
    R = relaxed_readout(p, C, G=8, eta_eff=2.0, n_bins=80)
    assert np.all(np.diff(R) >= -1e-6)
    assert R[-1] == pytest.approx(0.7, abs=0.02)
    assert s_eff(3.0, 4.0) == pytest.approx(5.0)


def test_heldout_reduces_to_step():
    p = dist.worked_example(5000)
    C = np.geomspace(1, 1e4, 10)
    np.testing.assert_allclose(heldout_readout(p, C, w_T=0.0), exact_readout(p, C))


def test_spread_subsets_match_A_and_median():
    p = dist.logistic_logp(40_000, 0.35, np.log(0.05), 1.5, seed=5)
    n_idx, w_idx = spread_subsets(p, n_each=1500)
    for idx in (n_idx, w_idx):
        assert (p[idx] > 0).mean() == pytest.approx(0.65, abs=0.01)
    med = lambda i: np.median(np.log(p[i][p[i] > 0]))  # noqa: E731
    assert abs(med(n_idx) - med(w_idx)) < 0.15
    iqr = lambda i: np.subtract(*np.percentile(np.log(p[i][p[i] > 0]), [75, 25]))  # noqa: E731
    assert iqr(w_idx) > 3 * iqr(n_idx)


def test_simulator_respects_coverage_and_rises():
    p = dist.logistic_logp(300, 0.3, np.log(0.05), 0.8, seed=6)
    lg = run(p, SimConfig(batch_prompts=64, max_rollouts_per_prompt=64, seed=0), snapshot_C=[32])
    a = lg.arrays()
    assert a["reward"][-1] > p.mean()
    assert a["reward"][-1] <= (p > 0).mean() + 1e-9
    snap = lg.snapshots[32]
    assert np.all(snap[p == 0] == 0)
    on = onset_compute([32], snap[None, :], p)
    assert np.all(np.isnan(on[p == 0]))


def test_grader():
    from common import compute_score, is_correct, last_boxed
    assert last_boxed(r"so \boxed{\frac{1}{2}} done") == r"\frac{1}{2}"
    assert is_correct(r"answer \boxed{1,000}", "1000")
    assert is_correct(r"\boxed{\dfrac{1}{2}}", r"\frac{1}{2}")
    assert compute_score("gsm8k", r"\boxed{7}", "8") == 0.0


def test_posterior_readout_is_smooth_and_has_right_limits():
    from coverage_threshold.theory import posterior_readout
    p = dist.worked_example(20_000)
    k = est.simulate_counts(p, 512, seed=7)
    n = np.full(k.size, 512)
    C = np.geomspace(0.5, 1e6, 400)
    R = posterior_readout(k, n, C)
    assert np.all(np.diff(R) >= -1e-12)
    assert R[-1] == pytest.approx((k > 0).mean(), abs=1e-3)   # asymptote = observed A
    # plug-in read-out jumps when tau crosses 1/512; the posterior read-out does not
    jumps_plugin = np.abs(np.diff(exact_readout(k / 512, C))).max()
    assert np.abs(np.diff(R)).max() < 0.5 * jumps_plugin
    # and agrees with the plug-in curve away from the low-count region
    mid = (C > 2) & (C < 50)
    assert np.abs(R[mid] - exact_readout(k / 512, C[mid])).max() < 0.03


def test_fit_kappa_with_counts_recovers_shift():
    from coverage_threshold.theory import posterior_readout
    p = dist.worked_example(20_000)
    k = est.simulate_counts(p, 512, seed=8)
    n = np.full(k.size, 512)
    C = np.geomspace(2, 2000, 8)
    R = posterior_readout(k, n, C, kappa=3.7)
    assert fit_kappa(None, C[:2], R[:2], counts=(k, n)) == pytest.approx(3.7, rel=0.01)


def test_prediction1_tolerance_is_capped():
    from coverage_threshold.fitting import prediction1_test
    p = dist.worked_example(5000)
    C = np.geomspace(2, 2000, 6)
    truth = exact_readout(p, C, kappa=2.0)
    noisy = np.stack([truth + 0.2, truth - 0.2])   # huge seed spread
    res = prediction1_test(p, C, noisy, n_calib=2, abs_tol=0.05)
    assert res.tolerance == pytest.approx(0.05)
    one_seed = prediction1_test(p, C, truth[None, :], n_calib=2)
    assert not one_seed.passed


def test_implied_coverage_corrects_undetected_prompts():
    # many solvable prompts far below 1/512 -> observed A underestimates coverage
    p = dist.logistic_logp(20_000, 0.2, np.log(0.003), 1.0, seed=9)
    k = est.simulate_counts(p, 512, seed=10)
    n = np.full(k.size, 512)
    A_obs = (k > 0).mean()
    mu, s = est.fit_logistic_censored(k, n)
    A_imp = est.implied_coverage(A_obs, mu, s, 512)
    assert A_obs < 0.75
    assert A_imp == pytest.approx(0.8, abs=0.03)


def test_grader_thousands_separators():
    from common import is_correct, normalize
    assert normalize("1,000,000") == "1000000"
    assert is_correct(r"\boxed{1,234,567}", "1234567")


@pytest.mark.parametrize("mu,s", [(np.log(0.003), 1.0), (np.log(0.05), 0.6), (np.log(0.3), 1.5)])
def test_censored_fit_recovers_logistic(mu, s):
    p = dist.logistic_logp(20_000, 0.25, mu, s, seed=21)
    k = est.simulate_counts(p, 512, seed=22)
    mu_hat, s_hat = est.fit_logistic_censored(k, np.full(k.size, 512))
    assert mu_hat == pytest.approx(mu, abs=0.06)
    assert s_hat == pytest.approx(s, rel=0.05)
