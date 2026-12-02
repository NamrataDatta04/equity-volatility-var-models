import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volrisk import garch, var
from volrisk.returns import distribution_report


def simulate_garch(n, omega, alpha, beta, nu=None, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n) if nu is None else rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * z[t]
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


def test_filter_matches_loop():
    e = np.random.default_rng(1).standard_normal(50)
    s = np.empty(50)
    s[0] = e.var()
    for t in range(1, 50):
        s[t] = 0.1 + 0.05 * e[t - 1] ** 2 + 0.9 * s[t - 1]
    assert np.allclose(garch.garch_filter(e, 0.1, 0.05, 0.9), s)


@pytest.mark.parametrize("dist,nu", [("normal", None), ("t", 6.0)])
def test_garch_recovers_parameters(dist, nu):
    r = simulate_garch(8000, 2e-6, 0.08, 0.90, nu, seed=3)
    f = garch.fit_garch(r, dist)
    # alpha and beta trade off against each other; persistence is the well-identified quantity
    assert f.persistence == pytest.approx(0.98, abs=0.01)
    assert f.alpha == pytest.approx(0.08, abs=0.025)
    if nu:
        assert f.nu == pytest.approx(nu, abs=1.5)


def test_matches_arch_package():
    arch = pytest.importorskip("arch")
    r = simulate_garch(4000, 3e-6, 0.10, 0.85, seed=4)
    f = garch.fit_garch(r, "normal")
    ref = arch.arch_model(r * 100).fit(disp="off")
    assert f.alpha == pytest.approx(ref.params["alpha[1]"], abs=5e-3)
    assert f.beta == pytest.approx(ref.params["beta[1]"], abs=5e-3)
    assert f.loglik == pytest.approx(ref.loglikelihood + len(r) * np.log(100), abs=2.0)


def test_variance_forecast_and_swap_desk_example():
    # omega=3e-6, alpha=0.10, beta=0.85, current vol 20% a year -> 20-day expected daily vol 0.977%
    f = garch.GarchFit(0.0, 3e-6, 0.10, 0.85, None, 0.0, np.array([0.04 / 252]), 0.0)
    assert np.sqrt(f.long_run_var * 252) == pytest.approx(0.1230, abs=1e-4)
    v20 = f.long_run_var + f.persistence**20 * (0.04 / 252 - f.long_run_var)
    assert np.sqrt(v20) == pytest.approx(0.009767, abs=1e-6)
    assert garch.variance_swap_payoff(1e6, v20 * 252, 0.02) == pytest.approx(4039, abs=1)
    fc = f.forecast_var(2000)
    assert fc[-1] == pytest.approx(f.long_run_var, rel=1e-6)


def test_normal_var_es():
    v, es = var.normal(0.0, 0.01, 0.99)
    assert v == pytest.approx(0.0232635, rel=1e-5)
    assert es == pytest.approx(0.0266521, rel=1e-5)


def test_student_t_var_es_by_simulation():
    nu, sig = 5.0, 0.02
    x = stats.t.rvs(nu, size=2_000_000, random_state=5) * np.sqrt((nu - 2) / nu) * sig
    v, es = var.student_t(0.0, sig, nu, 0.99)
    q = np.quantile(x, 0.01)
    assert v == pytest.approx(-q, rel=0.01)
    assert es == pytest.approx(-x[x <= q].mean(), rel=0.02)


def test_kupiec_accepts_correct_rate_and_rejects_bad():
    rng = np.random.default_rng(6)
    good = rng.random(2500) < 0.01
    bad = rng.random(2500) < 0.03
    assert var.kupiec_pof(good, 0.99)[1] > 0.05
    assert var.kupiec_pof(bad, 0.99)[1] < 0.01


def test_christoffersen_detects_clustering():
    b = np.zeros(1000, bool)
    b[100:110] = True
    assert var.christoffersen_independence(b)[1] < 0.01


def test_basel_zones():
    assert [var.basel_zone(n) for n in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]


def test_rolling_garch_var_is_calibrated_on_garch_data():
    r = simulate_garch(2200, 2e-6, 0.08, 0.90, 6.0, seed=8)
    s = pd.Series(r, index=pd.bdate_range("2000-01-03", periods=len(r)))
    fc = var.rolling_forecasts(s, 0.99, window=1000, refit_every=63)
    res = var.backtest(fc, "garch_t")
    assert res["kupiec_p"] > 0.01


def test_distribution_report_flags_fat_tails():
    x = pd.Series(stats.t.rvs(3, size=5000, random_state=9) * 0.01)
    rep = distribution_report(x)
    assert rep["excess_kurtosis"] > 2 and rep["jb_p"] < 1e-6
