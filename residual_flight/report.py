"""Draw the figures and rewrite the generated part of README.md from results/*.json."""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .detectors import DETECTORS, GENERIC, LADDER, PROBES, SIG
from .evaluate import HORIZON, PRIMARY, RESULTS, TARGETS
from .prep import load

README = RESULTS.parent / "README.md"
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
LABEL = {"physics": "Physics residual", "pca": "PCA", "autoencoder": "Autoencoder", "kmeans": "k-means",
         "arima": "ARIMA", "raw": "Raw signals", "tracking": "Commanded - measured", "commands": "Commands only",
         "actuators": "Actuator outputs", "clock": "Elapsed time", "altitude": "Low altitude"}
INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
EXAMPLE = "2018-09-11-17-27-13_2_both_ailerons_failure"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def ci(v, digits=1, scale=1, zero_upper=None):
    """Point and bootstrap interval. Resampling zeros only gives zeros, so a zero gets an exact upper bound."""
    if v[0] == 0 and zero_upper is not None:
        return f"0 (0 to {zero_upper * scale:.{digits}f})"
    return f"{v[0] * scale:.{digits}f} ({v[1] * scale:.{digits}f} to {v[2] * scale:.{digits}f})"


def group(name):
    return "leak probe" if name in PROBES else "ladder" if name in LADDER else "generic" if name in GENERIC else "physics"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)


def forest(results, path):
    names = ["physics", *GENERIC, *LADDER, *PROBES]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True, facecolor=SURFACE)
    titles = {"strict": "Fitted on no-fault flights (primary)", "expanded": "Plus pre-fault flight from other recordings"}
    for ax, (split, title) in zip(axes, titles.items(), strict=True):
        for y, name in enumerate(names):
            mean, low, high = results["splits"][split][name]["matched"][str(PRIMARY)]["delay"]
            color = BLUE if name == "physics" else "#b0b0b0" if name in PROBES else MUTED
            ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(mean, y, "o", ms=8, color=color, mec=SURFACE, mew=1.5)
        style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, HORIZON + 0.15)
        ax.set_xlabel(f"Mean delay, misses counted as {HORIZON} s", fontsize=9, color=MUTED)
    axes[0].set_yticks(range(len(names)), [LABEL[n] + (" (leak probe)" if n in PROBES else "") for n in names])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def example(path):
    """One control-surface fault: the roll command, the response, and what the model expected."""
    seqs = load()
    seq = next(s for s in seqs if s.name == EXAMPLE)
    model = DETECTORS["physics"]().fit([s for s in seqs if s.fault == "none" and s.recording != seq.recording]).model
    roll = seq.x[:, SIG["roll"]]
    residual = model.roll.residual(seq)
    t, show = seq.t - seq.onset, (seq.t > seq.onset - 30) & (seq.t < seq.onset + 25)
    fig, (top, low) = plt.subplots(2, 1, figsize=(9.5, 4.6), sharex=True, height_ratios=(2, 1), facecolor=SURFACE)
    top.plot(t[show], (roll - residual)[show], color=BLUE, lw=2, label="Model, driven by the command alone")
    top.plot(t[show], roll[show], color=ORANGE, lw=2, label="Measured")
    top.set_ylabel("Roll (deg)", fontsize=9, color=MUTED)
    top.legend(frameon=False, fontsize=9, loc="upper left")
    low.plot(t[show], residual[show], color=INK, lw=1.5)
    low.set_ylabel("Residual (deg)", fontsize=9, color=MUTED)
    low.set_xlabel("Seconds from the fault label", fontsize=9, color=MUTED)
    for ax in (top, low):
        style(ax)
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    top.annotate("both ailerons stuck at neutral", (0, top.get_ylim()[0]), xytext=(4, 4), textcoords="offset points",
                 fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def tables(results, audit, posthoc):
    strict = results["splits"]["strict"]
    none_detected = 1 - 0.05 ** (1 / results["counts"]["fault_recordings"])
    none_false = -math.log(0.05) / results["counts"]["prefault_hours"]
    part = [f"### At a matched {PRIMARY} false alarms per flight hour (primary comparison)\n"]
    rows = []
    for name in DETECTORS:
        s, e = (results["splits"][k][name]["matched"][str(PRIMARY)] for k in ("strict", "expanded"))
        rows.append([LABEL[name], group(name), ci(s["delay"], 2), ci(s["detected"], 0, 100, none_detected),
                     f"{100 * s['chance']:.0f}", ci(e["delay"], 2), ci(e["detected"], 0, 100, none_detected)])
    part.append(table(["Detector", "Kind", "Strict: mean delay (s)", "Strict: detected (%)", "By chance (%)",
                       "Expanded: mean delay (s)", "Expanded: detected (%)"], rows))
    part.append("\n### Physics residual minus each detector, same false-alarm rate\n\nDifference in mean delay (s); "
                "negative means physics is faster. Strict split.\n")
    diff = results["physics_minus"]["strict"][str(PRIMARY)]
    kinds = ("all", "engine", "control surface")
    part.append(table(["Against", *(k.capitalize() for k in kinds)],
                      [[LABEL[n], *(ci(diff[n][k], 2) for k in kinds)] for n in (*GENERIC, *LADDER)]))
    part.append(f"\n### Detected within {HORIZON} s, by fault type\n\nStrict split at {PRIMARY} false alarms per hour: "
                "detected / sequences, then mean delay (s).\n")
    kinds = ["engine", "engine, replanned", "engine, not replanned", "one aileron", "two surfaces", "rudder hardover",
             "elevator"]
    rows = []
    for k in kinds:
        n = strict["physics"]["matched"][str(PRIMARY)]["by_fault"][k]["n"]
        cells = [strict[d]["matched"][str(PRIMARY)]["by_fault"][k] for d in ("physics", *GENERIC, "tracking", *PROBES)]
        rows.append([k.capitalize(), n, *(f"{c['detected'][0] * n:.0f}, {c['delay'][0]:.1f}" for c in cells)])
    part.append(table(["Fault", "n", *(LABEL[d] for d in ("physics", *GENERIC, "tracking", *PROBES))], rows))
    part.append("\n### With each detector's own threshold\n\nThe threshold each detector would have shipped with, set on "
                "fault-free flight alone. Where nothing was observed, the upper limit is the one-sided 95 % bound for "
                "zero events (Poisson in flight hours, binomial in recordings).\n")
    rows = []
    for name in DETECTORS:
        s, e = (results["splits"][k][name]["calibrated"] for k in ("strict", "expanded"))
        rows.append([LABEL[name], *(cell for v in (s, e) for cell in (
            ci(v["false_per_hour"], 1, 1, none_false), ci(v["detected"], 0, 100, none_detected), ci(v["delay"], 2)))])
    part.append(table(["Detector", "Strict: false alarms per hour", "detected (%)", "mean delay (s)",
                       "Expanded: false alarms per hour", "detected (%)", "mean delay (s)"], rows))
    part.append("\n### Other false-alarm rates and smoothing constants\n\nStrict split, mean delay (s).\n")
    names = ("physics", *GENERIC)
    rows = [[f"{t} per hour", *(f"{strict[n]['matched'][str(t)]['delay'][0]:.2f}" for n in names)] for t in TARGETS]
    rows += [[f"{PRIMARY} per hour, {tau} s smoothing", *(f"{by[n][0]:.2f}" for n in names)]
             for tau, by in results["smoothing"].items()]
    part.append(table(["Setting", *(LABEL[n] for n in names)], rows))
    part.append("\n### Which residual responds\n\nMean absolute residual in fault-free standard deviations, before the "
                f"fault and from 1 to {HORIZON} s after it.\n")
    rows = [[f.capitalize(), *(f"{v['before'][r]:.1f} / {v['after'][r]:.1f}" for r in v["after"])]
            for f, v in results["residual_shift"].items()]
    part.append(table(["Fault", "Roll", "Pitch", "Turn", "Energy"], rows))
    part.append("\n### Post hoc: one residual at a time\n\nRun after seeing the results above, to find out why the combined "
                f"distance misses engine failures. Strict split, {PRIMARY} false alarms per hour: detected / sequences.\n")
    kinds = ["engine", "one aileron", "two surfaces", "rudder hardover", "elevator"]
    single = posthoc["single_residual"]
    sizes = {k: single["roll"]["by_fault"][k]["n"] for k in kinds}
    part.append(table(["Residual", *(f"{k.capitalize()} ({n})" for k, n in sizes.items()), "Mean delay (s)"],
                      [["All four (main result)" if n == "physics" else n.capitalize(),
                        *(f"{v['by_fault'][k]['detected'] * v['by_fault'][k]['n']:.0f}" for k in kinds), ci(v["delay"], 2)]
                       for n, v in single.items()]))
    part.append("\nFault sequences in which the alarm was already on at onset, so that no detection could count: "
                + ", ".join(f"{LABEL[n]} {k}" for n, k in posthoc["already_on_at_onset"].items()) + ".")
    m, c = results["model"], results["counts"]
    part.append(f"\nIdentified model (all no-fault sequences): roll loop {m['roll']['natural_frequency_rad_s']:.2f} rad/s, "
                f"damping {m['roll']['damping']:.2f}, gain {m['roll']['gain']:.2f}, R2 {m['roll']['r2']:.2f}; pitch loop "
                f"{m['pitch']['natural_frequency_rad_s']:.2f} rad/s, damping {m['pitch']['damping']:.2f}, delay "
                f"{m['pitch']['delay_s']:.1f} s, gain {m['pitch']['gain']:.2f}, R2 {m['pitch']['r2']:.2f}; coordinated-turn "
                f"gain {m['turn_gain']:.2f} (theory: 1).\n\nData: {c['fault_sequences']} fault sequences from "
                f"{c['fault_recordings']} recordings, {60 * c['prefault_hours']:.0f} min of pre-fault flight for counting "
                f"false alarms, {c['calibration_minutes']:.1f} min of no-fault flight after warm-up for fitting and "
                "thresholds.")
    a = audit
    hz, d, p = a["attitude_topic_hz"], a["duration"], a["pitot"]
    part.append("\n### What the dataset gives away\n\n" + table(["Check", "Finding"], [
        ["Fault injection visible in actuator outputs", f"{a['actuator_frozen_after_label_s']['visible']} of "
         f"{a['actuator_frozen_after_label_s']['of']} faults; output freezes a median of "
         f"{a['actuator_frozen_after_label_s']['median']:.2f} s after the label"],
        ["Sequence length alone", f"separates fault from no-fault sequences with AUC {d['auc_fault_vs_none']:.2f} "
         f"(median {d['fault_s']['median']:.0f} s against {d['no_fault_s']['median']:.0f} s); no fault starts before "
         f"{d['onset_s']['min']:.0f} s"],
        ["Pitot sensor working", "; ".join(f"{f}: {v[0]} of {v[1]}" for f, v in p["alive_by_fault"].items())],
        ["Mission replanned at the fault", "; ".join(f"{f}: {v[0]} of {v[1]}" for f, v in a["replanned"].items() if v[0])],
        ["Measured attitude update rate", f"logged at {hz['logged_hz']['median']:.1f} Hz, value changes at "
         f"{hz['measured_changes_hz']['median']:.1f} Hz"],
        ["Fault label period", "; ".join(f"{k}: {v['median']:.1f} s" for k, v in a["label_period_s"]["by_year_month"].items())],
        ["Rebuilt airspeed against a working pitot", f"median RMSE {p['rmse_reconstructed']['median']:.1f} m/s over "
         f"{p['flights']} flights (ground speed alone: {p['rmse_groundspeed']['median']:.1f} m/s)"],
    ]))
    return "\n".join(part)


def main(readme=README):
    results = json.loads((RESULTS / "results.json").read_text())
    audit = json.loads((RESULTS / "audit.json").read_text())
    posthoc = json.loads((RESULTS / "posthoc.json").read_text())
    text = Path(readme).read_text()
    before, rest = text.split(BEGIN)
    new = f"{before}{BEGIN}\n{tables(results, audit, posthoc)}\n{END}{rest.split(END)[1]}"
    if "--check" in sys.argv:
        if new != text:
            raise SystemExit("README tables do not match results/*.json; run `make report`")
        return print("README tables match results")
    Path(readme).write_text(new)
    forest(results, RESULTS / "delay.png")
    example(RESULTS / "example.png")


if __name__ == "__main__":
    main()
