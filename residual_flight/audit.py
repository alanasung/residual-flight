"""What the dataset gives away without any flight dynamics. Writes results/audit.json."""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from .detectors import EXT, SIG, WARM
from .evaluate import RESULTS, nominal_until
from .prep import LOGGING, load


def spread(values):
    return {"min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    seqs = [s for s in load() if s.fault != "unknown"]
    fault, none = [s for s in seqs if s.is_fault], [s for s in seqs if not s.is_fault]
    alive = {s.name: bool(s.extra[:, EXT["pitot"]].max() > 0) for s in seqs}
    is_fault = [s.is_fault for s in seqs]

    reconstructed, ground = [], []
    for s in seqs:
        if alive[s.name]:
            ok = (s.t > s.t[0] + WARM) & (s.t < nominal_until(s))
            pitot = s.extra[ok, EXT["pitot"]]
            reconstructed.append(rmse(s.x[ok, SIG["airspeed_est"]], pitot))
            ground.append(rmse(s.extra[ok, EXT["groundspeed"]], pitot))

    # First tick, relative to the label, at which an actuator output takes the value it then keeps for 5 s.
    reaction = []
    for s in fault:
        pwm = s.extra[:, EXT["pwm_elevator"]:]
        when = [s.t[k] - s.onset for j in range(pwm.shape[1]) for k in range(1, len(s.t) - 1)
                if -1 < s.t[k] - s.onset < 2 and pwm[k, j] != pwm[k - 1, j]
                and np.ptp(pwm[(s.t >= s.t[k]) & (s.t <= s.t[k] + 5), j]) == 0]
        reaction.append(min(when, default=np.nan))

    rates = json.loads(LOGGING.read_text())
    audit = {
        "attitude_topic_hz": {k: spread([r[k] for r in rates.values()]) for k in next(iter(rates.values()))},
        "label_period_s": {"by_year_month": {m: spread([s.label_period for s in fault if s.name.startswith(m)])
                                             for m in sorted({s.name[:7] for s in fault})}},
        "pitot": {"alive_by_fault": {f: [sum(alive[s.name] for s in seqs if s.fault == f),
                                         sum(s.fault == f for s in seqs)] for f in sorted({s.fault for s in seqs})},
                  "flights": len(reconstructed), "rmse_reconstructed": spread(reconstructed),
                  "rmse_groundspeed": spread(ground)},
        "duration": {"fault_s": spread([s.end for s in fault]), "no_fault_s": spread([s.end for s in none]),
                     "onset_s": spread([s.onset for s in fault]),
                     "auc_fault_vs_none": float(roc_auc_score(is_fault, [s.end for s in seqs]))},
        "actuator_frozen_after_label_s": {**spread(np.array(reaction)[np.isfinite(reaction)]),
                                          "visible": int(np.isfinite(reaction).sum()), "of": len(fault)},
        "replanned": {f: [sum(s.replanned for s in fault if s.fault == f), sum(s.fault == f for s in fault)]
                      for f in sorted({s.fault for s in fault})},
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
