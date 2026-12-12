"""Residuals from a small flight-dynamics model identified from fault-free flight.

Four residuals, each with a physical reading:

  roll    phi   - G(s) [K phi_cmd + b]                           aileron effectiveness
  pitch   theta - G(s) [K theta_cmd + b + c (1/cos phi - 1)]     elevator effectiveness
  turn    r     - [a + k (g/V) sin(phi)]                         coordinated turn, broken by sideslip
  energy  h'/V + V'/g - [c0 + c1 theta_cmd + c2 (n^2 - 1) + c3 (V - 17)]    (thrust - drag) / weight

G(s) = w^2 e^(-s tau) / (s^2 + 2 z w s + w^2) describes the *closed* attitude loop. It is driven only by
the command, never corrected by the measurement, so a degraded response shows up in full instead of
being absorbed into the prediction.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import cont2discrete, lfilter, lfilter_zi

from .prep import SIGNALS, latest

G = 9.81
STEP = 0.05                 # s, model integration step; commands arrive about every 0.052 s
DELAYS = np.arange(0, 1.61, 0.2)
SMOOTH = 1.0                # s, shared by the derivative of V and everything compared with it
V_REF, V_MIN = 17.0, 8.0    # m/s, a round centring value and a floor that keeps 1/V bounded
COL = {name: i for i, name in enumerate(SIGNALS)}
RESIDUALS = ("roll", "pitch", "turn", "energy")


def second_order(u, w, z):
    """Unit-gain second-order response to u, held between STEPs, starting in steady state."""
    b, a, _ = cont2discrete(([w * w], [1, 2 * z * w, w * w]), STEP, "zoh")
    b = np.ravel(b)
    return lfilter(b, a, u, zi=lfilter_zi(b, a) * u[0])[0]


def lowpass(t, v, tau=SMOOTH):
    """First-order low-pass on irregular ticks, using the actual spacing."""
    out = np.empty_like(v)
    out[0] = v[0]
    gain = 1 - np.exp(-np.diff(t) / tau)
    for k in range(1, len(v)):
        out[k] = out[k - 1] + gain[k - 1] * (v[k] - out[k - 1])
    return out


def respond(seq, u_t, u, w, z, tau):
    """Delayed second-order response to the message stream (u_t, u), read at the ticks."""
    grid = np.arange(0, seq.t[-1] + STEP, STEP)
    held = latest(u_t, u, grid - tau)
    held[np.isnan(held)] = u[0]
    y = second_order(held, w, z)
    return y[np.floor(seq.t / STEP + 1e-9).astype(int)]


def inputs(seq, axis):
    """Message streams whose filtered, weighted sum predicts the attitude, constant term excluded."""
    if axis == "roll":
        return [(seq.cmd_t, seq.cmd[:, 0])]
    roll = np.radians(np.clip(seq.x[:, COL["roll"]], -70, 70))
    return [(seq.cmd_t, seq.cmd[:, 1]), (seq.t, np.degrees(1 / np.cos(roll) - 1))]


class AttitudeLoop:
    def __init__(self, axis):
        self.axis = axis

    def design(self, seq, w, z, tau):
        # The load-factor term uses measured roll, so it is not delayed as a command would be.
        columns = [respond(seq, t, u, w, z, tau if j == 0 else 0.0) for j, (t, u) in enumerate(inputs(seq, self.axis))]
        return np.column_stack([*columns, np.ones(len(seq.t))])

    def fit(self, seqs, warm):
        use = [s.t > s.t[0] + warm for s in seqs]
        y = np.concatenate([s.x[m, COL[self.axis]] for s, m in zip(seqs, use, strict=True)])

        def solve(wz, tau):
            a = np.concatenate([self.design(s, *wz, tau)[m] for s, m in zip(seqs, use, strict=True)])
            coef = np.linalg.lstsq(a, y, rcond=None)[0]
            return coef, y - a @ coef

        best = None
        for tau in DELAYS:
            fit = least_squares(lambda wz, tau=tau: solve(wz, tau)[1], (2.0, 0.8), bounds=((0.3, 0.2), (8.0, 3.0)),
                                diff_step=1e-3, max_nfev=25)
            if best is None or fit.cost < best[0]:
                best = (fit.cost, fit.x, tau)
        self.wz, self.tau = tuple(best[1]), best[2]
        self.coef, error = solve(self.wz, self.tau)
        self.r2 = 1 - error.var() / y.var()
        return self

    def residual(self, seq):
        return seq.x[:, COL[self.axis]] - self.design(seq, *self.wz, self.tau) @ self.coef


def turn_terms(seq):
    v = np.maximum(seq.x[:, COL["airspeed_est"]], V_MIN)
    rate = np.degrees(G / v * np.sin(np.radians(seq.x[:, COL["roll"]])))
    return seq.x[:, COL["r"]], np.column_stack([np.ones(len(v)), rate])


def energy_terms(seq):
    """Dimensionless specific energy rate and its nominal regressors, all through the same low-pass."""
    v = np.maximum(seq.x[:, COL["airspeed_est"]], V_MIN)
    slow = lowpass(seq.t, v)
    accel = (v - slow) / SMOOTH  # derivative of `slow`, which only needs past values
    rate = lowpass(seq.t, seq.x[:, COL["climb"]] / v) + accel / G
    n = 1 / np.cos(np.radians(np.clip(seq.x[:, COL["roll"]], -70, 70)))
    a = np.column_stack([np.ones(len(v)), lowpass(seq.t, np.radians(seq.x[:, COL["pitch_cmd"]])),
                         lowpass(seq.t, n**2 - 1), slow - V_REF])
    return rate, a


class FlightModel:
    """Identifies the model from fault-free flight and returns the four residuals at every tick."""

    def fit(self, seqs, warm):
        self.roll, self.pitch = (AttitudeLoop(axis).fit(seqs, warm) for axis in ("roll", "pitch"))
        self.turn, self.energy = (self._regress(terms, seqs, warm) for terms in (turn_terms, energy_terms))
        return self

    @staticmethod
    def _regress(terms, seqs, warm):
        parts = [(y[m], a[m]) for s in seqs for y, a in [terms(s)] for m in [s.t > s.t[0] + warm]]
        return np.linalg.lstsq(np.concatenate([a for _, a in parts]), np.concatenate([y for y, _ in parts]),
                               rcond=None)[0]

    def residuals(self, seq):
        out = [self.roll.residual(seq), self.pitch.residual(seq)]
        for terms, coef in ((turn_terms, self.turn), (energy_terms, self.energy)):
            y, a = terms(seq)
            out.append(y - a @ coef)
        return np.column_stack(out)
