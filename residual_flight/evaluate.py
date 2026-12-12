"""Flight-level evaluation following docs/protocol.md. Writes results/scores.npz and results/results.json."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .detectors import DETECTORS, GENERIC, SMOOTH, WARM, score
from .physics import RESIDUALS
from .prep import load

RESULTS = Path(__file__).resolve().parent.parent / "results"
HORIZON = 7.5           # s after onset
CLEAR = 5.0             # s below threshold that ends an alarm
TARGETS = (5, 10, 20, 40)   # false alarms per flight hour
PRIMARY = 10
MULTIPLIERS = np.geomspace(0.1, 20, 400)
RESAMPLES = 2000
INNER_FOLDS = 5         # cross-fitting folds in the expanded split, where one per recording is too slow
SMOOTHINGS = (0.0, 0.5, SMOOTH, 2.0)


def alarm_starts(t, s, threshold):
    """Start times of alarms. An alarm ends once the score has stayed at or below threshold for CLEAR."""
    starts, last_above = [], -np.inf
    for tick in t[s > threshold]:
        if tick - last_above >= CLEAR:
            starts.append(tick)
        last_above = tick
    return np.array(starts)


def first_detection(starts, onset, label_period):
    """Delay of the first new alarm from the earliest possible onset; inf if none within HORIZON."""
    after = starts[(starts >= onset - label_period) & (starts <= onset + HORIZON)]
    return max(after[0] - onset, 0.0) if len(after) else np.inf


def nominal_until(seq):
    return seq.onset - seq.label_period if seq.is_fault else seq.end


def folds(seqs, split):
    """(test sequences, fitting sequences) per recording under test. Fitting data never includes it."""
    none = [s for s in seqs if s.fault == "none"]
    fault = [s for s in seqs if s.is_fault]
    for rec in sorted({s.recording for s in fault}):
        fit = [s for s in none if s.recording != rec]
        if split == "expanded":
            # cut() removes everything from one label period before onset
            fit += [s.cut(nominal_until(s) - 1e-6) for s in fault if s.recording != rec]
        yield [s for s in fault if s.recording == rec], fit


def calibration_groups(fit, split):
    recs = sorted({s.recording for s in fit})
    return [{r} for r in recs] if split == "strict" else [set(recs[k::INNER_FOLDS]) for k in range(INNER_FOLDS)]


def run_fold(job):
    """Threshold and test scores for one recording under test."""
    name, split, smooth, test, fit = job
    torch.set_num_threads(1)
    make = DETECTORS[name]
    threshold = -np.inf
    for held in calibration_groups(fit, split):
        model = make().fit([s for s in fit if s.recording not in held])
        for s in fit:
            if s.recording in held:
                threshold = max(threshold, score(model, s, smooth)[s.t > s.t[0] + WARM].max())
    model = make().fit(fit)
    return [(s.name, score(model, s, smooth) / threshold) for s in test]


def score_all(seqs, name, split, smooth=SMOOTH, pool=None):
    """Test scores divided by the fold's own threshold, so that 1 is the calibrated threshold."""
    jobs = [(name, split, smooth, test, fit) for test, fit in folds(seqs, split)]
    # Folds whose recording has no calibration data share a fitting set in the strict split: fit it once.
    if split == "strict":
        merged = {}
        for job in jobs:
            merged.setdefault(tuple(s.name for s in job[4]), []).append(job)
        jobs = [(name, split, smooth, [s for j in group for s in j[3]], group[0][4]) for group in merged.values()]
    run = pool.map if pool else map
    return dict(pair for part in run(run_fold, jobs) for pair in part)


class Outcomes:
    """False alarms, delays and chance detections of one detector at every threshold multiplier."""

    def __init__(self, seqs, scores, multipliers=MULTIPLIERS):
        self.seqs, self.multipliers = seqs, multipliers
        shape = len(multipliers), len(seqs)
        self.false, self.delay, self.chance = np.zeros(shape), np.full(shape, np.inf), np.zeros(shape)
        self.hours = np.array([(nominal_until(s) - s.t[0] - WARM) / 3600 for s in seqs])
        for j, s in enumerate(seqs):
            live = s.t > s.t[0] + WARM
            t, v = s.t[live], scores[s.name][live]
            pseudo = np.arange(t[0] + s.label_period, nominal_until(s) - HORIZON, 2.5)
            for i, m in enumerate(multipliers):
                starts = alarm_starts(t, v, m)
                self.false[i, j] = np.sum(starts < nominal_until(s))
                self.delay[i, j] = first_detection(starts, s.onset, s.label_period)
                self.chance[i, j] = np.mean([np.isfinite(first_detection(starts, p, s.label_period)) for p in pseudo])

    def matched(self, target, weights=None):
        """Smallest multiplier from which the false-alarm rate stays at or below target.

        Scanning from the top matters: at very low thresholds an alarm that never ends counts once, so
        the rate falls again and a plain search could pick a detector that is always on.
        weights is resamples by sequences; returns one index per resample.
        """
        w = np.ones((1, len(self.seqs))) if weights is None else weights
        over = (w @ self.false.T) / (w @ self.hours)[:, None] > target
        last_over = np.where(over.any(1), over.shape[1] - 1 - np.argmax(over[:, ::-1], 1), -1)
        return np.minimum(last_over + 1, over.shape[1] - 1)


def bootstrap_weights(seqs, n=RESAMPLES, seed=0):
    recs = sorted({s.recording for s in seqs})
    member = np.array([[s.recording == r for s in seqs] for r in recs], float)
    draws = np.random.default_rng(seed).multinomial(len(recs), np.full(len(recs), 1 / len(recs)), n)
    return draws @ member


def interval(values):
    return [float(np.mean(values[0])), *(float(v) for v in np.percentile(values[1], (2.5, 97.5)))]


def summarise(out, index, boot_index, w, keep=None):
    """Point estimates with intervals; keep selects the fault sequences that delays are averaged over."""
    keep = np.ones(len(out.seqs), bool) if keep is None else keep
    capped = np.minimum(out.delay, HORIZON)
    hit = np.isfinite(out.delay)

    def mean(table):
        boot = np.full(len(w), np.nan)
        total = w[:, keep].sum(1)
        ok = total > 0
        boot[ok] = (w[:, keep] * table[boot_index][:, keep]).sum(1)[ok] / total[ok]
        return interval((table[index, keep], boot[ok]))

    return {"delay": mean(capped), "detected": mean(hit.astype(float)), "n": int(keep.sum())}


def rate(out, index, boot_index, w):
    boot = (w * out.false[boot_index]).sum(1) / (w @ out.hours)
    return interval((out.false[index].sum() / out.hours.sum(), boot))


def analyse(seqs, scores):
    """scores[split][detector][sequence] -> nested results dictionary."""
    w = bootstrap_weights(seqs)
    kinds = {f: np.array([s.fault == f for s in seqs]) for f in sorted({s.fault for s in seqs})}
    kinds["engine, replanned"] = np.array([s.fault == "engine" and s.replanned for s in seqs])
    kinds["engine, not replanned"] = np.array([s.fault == "engine" and not s.replanned for s in seqs])
    kinds["control surface"] = ~kinds["engine"]
    result, matched_delay = {}, {}
    unit = int(np.argmin(np.abs(np.log(MULTIPLIERS))))
    grid = MULTIPLIERS.copy()
    grid[unit] = 1.0  # so the calibrated threshold itself is on the grid
    for split, by_detector in scores.items():
        result[split] = {}
        for name, s in by_detector.items():
            out = Outcomes(seqs, s, grid)
            fixed = np.full(len(w), unit)
            entry = {"calibrated": {"false_per_hour": rate(out, unit, fixed, w), **summarise(out, unit, fixed, w),
                                    "chance": float(out.chance[unit].mean()),
                                    "by_fault": {k: summarise(out, unit, fixed, w, m) for k, m in kinds.items()}},
                     "matched": {}}
            for target in TARGETS:
                i, bi = int(out.matched(target)[0]), out.matched(target, w)
                entry["matched"][str(target)] = {
                    "multiplier": float(grid[i]), "false_per_hour": float(out.false[i].sum() / out.hours.sum()),
                    **summarise(out, i, bi, w), "chance": float(out.chance[i].mean()),
                    "by_fault": {k: summarise(out, i, bi, w, m) for k, m in kinds.items()},
                    "delays": {q.name: (None if np.isinf(d) else round(float(d), 3))
                               for q, d in zip(seqs, out.delay[i], strict=True)}}
                capped = np.minimum(out.delay, HORIZON)
                matched_delay[split, name, target] = (
                    capped[i].mean(), (w * capped[bi]).sum(1) / w.sum(1),
                    {k: (capped[i][m].mean(), (w[:, m] * capped[bi][:, m]).sum(1) / np.maximum(w[:, m].sum(1), 1),
                         w[:, m].sum(1) > 0) for k, m in kinds.items()})
            result[split][name] = entry
    comparisons = {}
    for (split, name, target), (point, boot, kinds_delay) in matched_delay.items():
        if name == "physics":
            continue
        ref = matched_delay[split, "physics", target]
        comparisons.setdefault(split, {}).setdefault(str(target), {})[name] = {
            "all": interval((ref[0] - point, ref[1] - boot)),
            **{k: interval((ref[2][k][0] - p, (ref[2][k][1] - b)[ok])) for k, (p, b, ok) in kinds_delay.items()}}
    return {"splits": result, "physics_minus": comparisons}


def identified_model(seqs):
    """Parameters of the model fitted to all no-fault sequences, for the README and as a sanity check."""
    d = DETECTORS["physics"]().fit([s for s in seqs if s.fault == "none"])
    loop = lambda a: {"natural_frequency_rad_s": a.wz[0], "damping": a.wz[1], "delay_s": float(a.tau),  # noqa: E731
                      "gain": float(a.coef[0]), "r2": float(a.r2)}
    return {"roll": loop(d.model.roll), "pitch": loop(d.model.pitch), "turn_gain": float(d.model.turn[1]),
            "energy_coefficients": [float(c) for c in d.model.energy]}


def residual_shift(seqs):
    """Mean |standardised residual| 1 to HORIZON s after onset, per fault type: which residual responds."""
    d = DETECTORS["physics"]().fit([s for s in seqs if s.fault == "none"])
    spread = np.concatenate([d.features(s)[s.t > s.t[0] + WARM] for s in seqs if s.fault == "none"]).std(0)
    rows = {}
    for s in seqs:
        if s.is_fault:
            z = np.abs((d.features(s) - d.mean) / spread)
            before = (s.t > s.t[0] + WARM) & (s.t < nominal_until(s))
            after = (s.t > s.onset + 1) & (s.t <= s.onset + HORIZON)
            rows.setdefault(s.fault, []).append((z[before].mean(0), z[after].mean(0)))
    return {f: {"before": dict(zip(RESIDUALS, np.mean(v, 0)[0].round(3).tolist(), strict=True)),
                "after": dict(zip(RESIDUALS, np.mean(v, 0)[1].round(3).tolist(), strict=True))} for f, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    begin = time.time()
    seqs = load()
    fault = [s for s in seqs if s.is_fault]
    with ProcessPoolExecutor(args.workers) as pool:
        scores = {split: {n: score_all(seqs, n, split, pool=pool) for n in DETECTORS} for split in ("strict", "expanded")}
        print(f"scored in {time.time() - begin:.0f} s", flush=True)
        results = analyse(fault, scores)
        smoothing = {}
        for tau in SMOOTHINGS:
            again = {n: score_all(seqs, n, "strict", tau, pool) for n in ("physics", *GENERIC)}
            part = analyse(fault, {"strict": again})["splits"]["strict"]
            smoothing[str(tau)] = {n: part[n]["matched"][str(PRIMARY)]["delay"] for n in again}
    results |= {"smoothing": smoothing, "model": identified_model(seqs), "residual_shift": residual_shift(seqs),
                "counts": {"fault_sequences": len(fault), "fault_recordings": len({s.recording for s in fault}),
                           "prefault_hours": float(sum((nominal_until(s) - s.t[0] - WARM) / 3600 for s in fault)),
                           "calibration_minutes": float(sum((s.t[-1] - s.t[0] - WARM) / 60
                                                            for s in seqs if s.fault == "none"))}}
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "scores.npz", **{f"{split}/{n}/{q}": v.astype(np.float32)
                        for split, d in scores.items() for n, by in d.items() for q, v in by.items()})
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"done in {time.time() - begin:.0f} s")


if __name__ == "__main__":
    main()
