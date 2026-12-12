"""Post hoc: what each physics residual can do alone. Writes results/posthoc.json.

Written after seeing the main results, to explain why the combined distance misses engine failures. The
choice of residual and of its sign uses knowledge of the faults, so these numbers are a diagnosis and a
hypothesis for new data, not a result for a detector.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import evaluate
from .detectors import DETECTORS, WARM, Probe
from .evaluate import CLEAR, PRIMARY, RESULTS, SMOOTH, analyse, nominal_until, score_all
from .physics import RESIDUALS, FlightModel
from .prep import load


class OneResidual(Probe):
    smooth = True
    index, sign = 0, None

    def fit(self, seqs):
        self.model = FlightModel().fit(seqs, WARM)
        f = np.concatenate([self.model.residuals(s)[s.t > s.t[0] + WARM, self.index] for s in seqs])
        self.mean, self.std = f.mean(), f.std()
        return self

    def raw(self, seq):
        z = (self.model.residuals(seq)[:, self.index] - self.mean) / self.std
        # Scores must be positive to share the multiplier grid; exp keeps the order of a one-sided score.
        return np.abs(z) if self.sign is None else np.exp(self.sign * z / 2)


class Roll(OneResidual):
    index = RESIDUALS.index("roll")


class Pitch(OneResidual):
    index = RESIDUALS.index("pitch")


class Turn(OneResidual):
    index = RESIDUALS.index("turn")


class EnergyDeficit(OneResidual):
    index, sign = RESIDUALS.index("energy"), -1


SINGLE = {"roll": Roll, "pitch": Pitch, "turn": Turn, "energy deficit": EnergyDeficit}


def register():
    """Make the single-residual detectors visible to evaluate.run_fold, also inside worker processes."""
    evaluate.DETECTORS.update(SINGLE)


def already_on(seqs):
    """Per detector, fault sequences whose alarm was already on at onset and so could not count as detected."""
    results = json.loads((RESULTS / "results.json").read_text())["splits"]["strict"]
    out = {}
    with np.load(RESULTS / "scores.npz") as z:
        for name in results:
            level = results[name]["matched"][str(PRIMARY)]["multiplier"]
            out[name] = 0
            for s in seqs:
                above = s.t[(z[f"strict/{name}/{s.name}"] > level) & (s.t > s.t[0] + WARM)]
                before = above[above < nominal_until(s)]
                out[name] += bool(len(before) and nominal_until(s) - before[-1] < CLEAR)
    return out


def main():
    seqs = load()
    register()
    with ProcessPoolExecutor(2, initializer=register) as pool:
        scores = {n: score_all(seqs, n, "strict", pool=pool)[SMOOTH] for n in SINGLE}
        scores["physics"] = score_all(seqs, "physics", "strict", pool=pool)[SMOOTH]
    by = analyse([s for s in seqs if s.is_fault], {"strict": scores})["splits"]["strict"]
    out = {n: {"delay": m["delay"], "by_fault": {k: {"n": v["n"], "detected": v["detected"][0], "delay": v["delay"][0]}
                                                 for k, v in m["by_fault"].items()}}
           for n in by for m in [by[n]["matched"][str(PRIMARY)]]}
    out = {"single_residual": out, "already_on_at_onset": already_on([s for s in seqs if s.is_fault])}
    (RESULTS / "posthoc.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["already_on_at_onset"]))


if __name__ == "__main__":
    assert set(SINGLE).isdisjoint(DETECTORS)
    main()
