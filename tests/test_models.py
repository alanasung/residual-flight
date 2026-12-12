"""The identified model and the ARIMA filter recover systems whose parameters are known."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from residual_flight.detectors import WARM, fit_arma21, innovations
from residual_flight.physics import AttitudeLoop, FlightModel, G, energy_terms, second_order
from residual_flight.prep import EXTRA, SIGNALS, Sequence, latest, load


def test_second_order_matches_a_numerical_integrator():
    u = np.r_[np.zeros(1), np.ones(199)]
    ours = second_order(u, 2.5, 0.6)
    ode = solve_ivp(lambda t, y: [y[1], 2.5**2 * (1 - y[0]) - 2 * 0.6 * 2.5 * y[1]], (0, 9), [0, 0],
                    t_eval=[1, 3, 9], rtol=1e-9, atol=1e-9)
    # The input steps at sample 1, so sample k is (k - 1) steps after it.
    np.testing.assert_allclose(ours[[21, 61, 181]], ode.y[0], atol=1e-6)


def synthetic(w, z, tau, gain, bias, seed=0, seconds=200):
    rng = np.random.default_rng(seed)
    cmd_t = np.arange(0, seconds, 0.052)
    cmd = np.repeat(rng.normal(0, 20, len(cmd_t) // 60 + 1), 60)[:len(cmd_t)]
    fine = np.arange(0, seconds, 0.05)
    held = latest(cmd_t, cmd, fine - tau)
    held[np.isnan(held)] = cmd[0]
    y = gain * second_order(held, w, z) + bias
    t = np.cumsum(rng.uniform(0.3, 0.5, int(seconds / 0.52)))  # irregular ticks
    x = np.zeros((len(t), len(SIGNALS)))
    x[:, SIGNALS.index("roll")] = y[np.floor(t / 0.05).astype(int)] + rng.normal(0, 0.3, len(t))
    x[:, SIGNALS.index("airspeed_est")] = 17
    return Sequence("s", "s", "none", False, t, x, cmd_t, np.column_stack([cmd, 0 * cmd]),
                    np.zeros((len(t), len(EXTRA))), np.nan, np.nan, t[-1])


def test_roll_identification_recovers_known_parameters():
    loop = AttitudeLoop("roll").fit([synthetic(2.0, 0.7, 0.4, 0.9, 1.5)], WARM)
    assert loop.wz[0] == pytest.approx(2.0, rel=0.05)
    assert loop.wz[1] == pytest.approx(0.7, abs=0.05)
    assert loop.tau == pytest.approx(0.4)
    np.testing.assert_allclose(loop.coef, [0.9, 1.5], atol=0.1)


def test_residual_exposes_a_sluggish_response():
    healthy, sluggish = synthetic(2.0, 0.7, 0.4, 0.9, 1.5), synthetic(0.8, 0.7, 0.4, 0.9, 1.5, seed=1)
    loop = AttitudeLoop("roll").fit([healthy], WARM)
    assert loop.residual(sluggish).std() > 5 * loop.residual(healthy).std()


def test_real_flight_obeys_the_coordinated_turn():
    """Frame and sign check on real data: the fitted gain on (g/V) sin(phi) should be near its theory value, 1."""
    model = FlightModel().fit([s for s in load() if s.fault == "none"], WARM)
    assert model.turn[1] == pytest.approx(1, abs=0.15)
    assert model.roll.coef[0] == pytest.approx(1, abs=0.1)


def test_energy_rate_of_a_steady_climb_and_a_steady_acceleration():
    seq = synthetic(2, 0.7, 0, 1, 0)
    climb, speed = SIGNALS.index("climb"), SIGNALS.index("airspeed_est")
    seq.x[:, climb] = 1.7
    assert energy_terms(seq)[0][-1] == pytest.approx(0.1)
    seq.x[:, climb], seq.x[:, speed] = 0, 10 + 0.05 * seq.t
    assert energy_terms(seq)[0][-1] == pytest.approx(0.05 / G, rel=0.25)


def test_arma_fit_recovers_coefficients_and_whitens():
    rng = np.random.default_rng(1)
    series = []
    for _ in range(4):
        e, s = rng.normal(size=3000), np.zeros(3000)
        for k in range(2, 3000):
            s[k] = 1.2 * s[k - 1] - 0.5 * s[k - 2] + e[k] + 0.4 * e[k - 1]
        series.append(s + 3)
    mean, a1, a2, b1 = fit_arma21(series)
    np.testing.assert_allclose([mean, a1, a2, b1], [3, 1.2, -0.5, 0.4], atol=0.1)
    e = innovations(series[0], mean, a1, a2, b1)[10:]
    assert abs(np.corrcoef(e[1:], e[:-1])[0, 1]) < 0.05
