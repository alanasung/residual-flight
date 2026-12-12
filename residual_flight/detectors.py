"""Detectors. Each has fit(sequences) on fault-free flight and raw(sequence), one distance per tick.

raw(sequence)[k] may depend only on what had arrived by tick k; tests/test_causality.py checks this for
every class by truncating real flights. score() adds the smoothing that all real detectors share.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from .physics import FlightModel, lowpass
from .prep import EXTRA, SIGNALS

WARM = 5.0      # s of warm-up, excluded from fitting and from alarms
WINDOW = 5      # ticks, about 2 s
SMOOTH = 1.0    # s
SIG = {name: i for i, name in enumerate(SIGNALS)}
EXT = {name: i for i, name in enumerate(EXTRA)}


def warm_rows(seq, rows):
    return rows[seq.t > seq.t[0] + WARM]


class Mahalanobis:
    """Distance of a feature vector from its fault-free mean and covariance."""

    def features(self, seq):
        raise NotImplementedError

    def fit(self, seqs):
        f = np.concatenate([warm_rows(s, self.features(s)) for s in seqs])
        self.mean, self.root = f.mean(0), np.linalg.cholesky(np.linalg.inv(np.cov(f.T)))
        return self

    def raw(self, seq):
        return np.linalg.norm((self.features(seq) - self.mean) @ self.root, axis=1)


class RawSignals(Mahalanobis):
    def features(self, seq):
        return seq.x


class TrackingError(Mahalanobis):
    """Commanded minus measured, with no model of how the aircraft gets there."""

    def features(self, seq):
        return np.column_stack([seq.x[:, SIG["roll_cmd"]] - seq.x[:, SIG["roll"]],
                                seq.x[:, SIG["pitch_cmd"]] - seq.x[:, SIG["pitch"]], seq.x[:, SIG["yaw_err"]]])


class PhysicsResidual(Mahalanobis):
    def fit(self, seqs):
        self.model = FlightModel().fit(seqs, WARM)
        return super().fit(seqs)

    def features(self, seq):
        return self.model.residuals(seq)


class Windowed:
    """Standardised signals over the last WINDOW ticks; early ticks repeat the first one."""

    def fit(self, seqs):
        x = np.concatenate([warm_rows(s, s.x) for s in seqs])
        self.mean, self.std = x.mean(0), x.std(0)
        self.fit_windows(np.concatenate([warm_rows(s, self.windows(s)) for s in seqs]))
        return self

    def windows(self, seq):
        z = (seq.x - self.mean) / self.std
        index = np.maximum(np.arange(len(z))[:, None] - np.arange(WINDOW), 0)
        return z[index].reshape(len(z), -1)

    def raw(self, seq):
        return self.distance(self.windows(seq))


class PcaError(Windowed):
    def fit_windows(self, w):
        self.pca = PCA(0.9, svd_solver="full").fit(w)

    def distance(self, w):
        return np.sqrt(np.mean((w - self.pca.inverse_transform(self.pca.transform(w)))**2, axis=1))


class KMeansDistance(Windowed):
    def fit_windows(self, w):
        self.km = KMeans(8, n_init=10, random_state=0).fit(w)

    def distance(self, w):
        return self.km.transform(w).min(1)


class Autoencoder(Windowed):
    STEPS, BATCH = 3000, 128  # fixed steps, so both splits train equally long

    def fit_windows(self, w):
        torch.manual_seed(0)
        order = torch.Generator().manual_seed(0)
        n = w.shape[1]
        layers = [torch.nn.Linear(n, 32), torch.nn.Tanh(), torch.nn.Linear(32, 8), torch.nn.Tanh(),
                  torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, n)]
        self.net = torch.nn.Sequential(*layers)
        opt = torch.optim.Adam(self.net.parameters(), lr=2e-3, weight_decay=1e-5)
        data = torch.tensor(w, dtype=torch.float32)
        for _ in range(self.STEPS):
            batch = data[torch.randint(len(data), (self.BATCH,), generator=order)]
            opt.zero_grad()
            torch.mean((self.net(batch) - batch)**2).backward()
            opt.step()

    def distance(self, w):
        with torch.no_grad():
            x = torch.tensor(w, dtype=torch.float32)
            return torch.sqrt(torch.mean((self.net(x) - x)**2, dim=1)).numpy().astype(float)


def fit_arma21(series):
    """ARMA(2, 1) with mean, i.e. ARIMA(2, 0, 1), by Hannan-Rissanen over several separate series.

    A long autoregression estimates the innovations; regressing on two lags of the series and one lag of
    those innovations then gives the coefficients. Repeating with the model's own innovations refines
    them. The MA root is clipped so that the one-step filter stays stable.
    """
    mean = np.mean(np.concatenate(series))
    series = [s - mean for s in series]
    long = 8

    def lagged(v, lags):
        return np.column_stack([v[max(lags) - k:len(v) - k] for k in lags])

    a = np.concatenate([lagged(s, range(1, long + 1)) for s in series])
    ar = np.linalg.lstsq(a, np.concatenate([s[long:] for s in series]), rcond=None)[0]
    noise = [np.r_[np.zeros(long), s[long:] - lagged(s, range(1, long + 1)) @ ar] for s in series]
    for _ in range(5):
        rows = [np.column_stack([s[long + 1:-1], s[long:-2], e[long + 1:-1]]) for s, e in zip(series, noise, strict=True)]
        a1, a2, b1 = np.linalg.lstsq(np.concatenate(rows), np.concatenate([s[long + 2:] for s in series]), rcond=None)[0]
        b1 = float(np.clip(b1, -0.95, 0.95))
        noise = [innovations(s, 0.0, a1, a2, b1) for s in series]
    return mean, a1, a2, b1


def innovations(s, mean, a1, a2, b1):
    s = s - mean
    e = np.zeros(len(s))
    for k in range(2, len(s)):
        e[k] = s[k] - a1 * s[k - 1] - a2 * s[k - 2] - b1 * e[k - 1]
    return e


class ArimaInnovations(Mahalanobis):
    def fit(self, seqs):
        self.params = [fit_arma21([warm_rows(s, s.x)[:, j] for s in seqs]) for j in range(len(SIGNALS))]
        return super().fit(seqs)

    def features(self, seq):
        return np.column_stack([innovations(seq.x[:, j], *p) for j, p in enumerate(self.params)])


class Probe:
    """Leak probes: no fitting, no smoothing, and not candidates for use."""
    smooth = False

    def fit(self, seqs):
        return self


class Clock(Probe):
    def raw(self, seq):
        return seq.t - seq.t[0]


class LowAltitude(Probe):
    def raw(self, seq):
        return np.exp(-seq.extra[:, EXT["altitude"]] / 50)  # any decreasing function ranks the same


class ActuatorFrozen(Probe):
    """Longest time any moving output has held exactly the same value. Reads the injected fault directly."""

    def raw(self, seq):
        pwm = seq.extra[:, EXT["pwm_elevator"]:]
        since = np.zeros(pwm.shape[1])
        out = np.zeros(len(pwm))
        for k in range(1, len(pwm)):
            since = np.where(pwm[k] == pwm[k - 1], since + seq.t[k] - seq.t[k - 1], 0.0)
            out[k] = since.max()
        return out


class CommandsOnly(Mahalanobis):
    """Commanded roll and pitch and their last change: what a replanned mission alone gives away."""

    def features(self, seq):
        c = seq.x[:, [SIG["roll_cmd"], SIG["pitch_cmd"]]]
        return np.column_stack([c, np.diff(c, axis=0, prepend=c[:1])])


GENERIC = {"pca": PcaError, "autoencoder": Autoencoder, "kmeans": KMeansDistance, "arima": ArimaInnovations}
LADDER = {"raw": RawSignals, "tracking": TrackingError}
PROBES = {"commands": CommandsOnly, "actuators": ActuatorFrozen, "clock": Clock, "altitude": LowAltitude}
DETECTORS = {"physics": PhysicsResidual, **GENERIC, **LADDER, **PROBES}


def score(detector, seq, smooth=SMOOTH):
    d = detector.raw(seq)
    return lowpass(seq.t, d, smooth) if smooth and getattr(detector, "smooth", True) else d
