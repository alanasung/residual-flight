# residual-flight

When something breaks on a small fixed-wing aircraft, does a simple model of how it *should* respond notice
sooner than a general-purpose anomaly detector that has never heard of aerodynamics?

This project tests that on real autopilot logs with real in-flight faults: the
[ALFA dataset](https://doi.org/10.1184/R1/12707963) from Carnegie Mellon's AIR Lab, 47 flight segments of a
2 m electric aircraft in which the engine, ailerons, rudder or elevator were disabled in the air. Nothing
here is simulated except the known-answer inputs in the unit tests. Nothing has run on an aircraft, and the
project has no connection to the dataset's authors.

## Short answer

**Not clearly, and no detector tested here is good enough to use.** With every detector allowed 10 false
alarms per flight hour:

- The physics residual caught 28 % of faults within 7.5 s. PCA and ARIMA caught 14 %, the autoencoder 11 %
  and k-means 8 %. Its mean delay was the lowest, but only the difference from k-means has an interval that
  excludes zero. On the comparison fixed in advance, **the claim that it is faster is not established**.
- The advantage is all in **control-surface faults** (7 of 13 caught, at most 3 of 13 for any generic
  detector; all four intervals exclude zero). That is 13 faults, and a grouping I did not write into the
  protocol. Plain commanded-minus-measured error catches 4, and that interval just reaches zero, so what the
  *model* adds over the raw tracking error is not settled either.
- On **engine failures** it is no better: 3 of 23. All three were flights where the mission computer
  replanned the route when the fault was triggered, and a probe that sees *only the commands* also catches 3.
- **"Is the aircraft low?" catches more than any real detector**: 56 %, mostly engine failures, because a
  powerless aircraft sinks. It knows this airfield's usual altitude and nothing else. (Its mean delay is also
  shorter than the physics residual's, though that interval includes zero.)

![Mean detection delay by detector](results/delay.png)

## What the data gives away

I checked this before building detectors, and it changed the design.

- **The actuator outputs contain the answer.** Faults were injected by overwriting outputs inside the
  autopilot, so throttle drops to its floor and a "stuck" surface's output freezes. All 36 faults are visible
  this way. A broken motor or a jammed linkage would not show up there. Actuator outputs and throttle are
  therefore withheld from every real detector. A model fed all ALFA topics may simply be reading the label.
- **Sequence length nearly is the label.** Fault segments are longer; length alone gives AUC 0.94. Any
  score computed per sequence needs to be compared with that.
- **The airspeed sensor is dead in most flights**, including every control-surface fault, so a live pitot
  also identifies the fault type. Commanded-versus-achieved airspeed was my original plan and is impossible.
  I rebuild airspeed from ground velocity and the autopilot's wind estimate instead.
- **The "20 Hz" attitude is really 2.5 Hz.** The dataset paper lists the measured roll topic at 20-25 Hz.
  It is logged at 19 Hz, but the value changes only 2.5 times a second. Windows on a 20 Hz grid would be
  mostly copies.
- **One segment is called `no_ground_truth`.** Nobody recorded whether it holds a fault, so I exclude it.

Take-off and landing are not a confound: every segment starts in flight and stays in the same autopilot mode.

## The model

Four residuals, each measured minus expected ([physics.py](residual_flight/physics.py)):

| Residual | Expected value | Should react to |
| --- | --- | --- |
| Roll | second-order response to the roll command | ailerons |
| Pitch | delayed second-order response to the pitch command, plus a load-factor term | elevator |
| Turn | yaw rate of a coordinated turn, (g/V) sin(roll) | rudder |
| Energy | climb and acceleration per unit weight, given pitch command, bank and speed | engine |

The attitude model is driven **only by the command**. A one-step-ahead predictor would be corrected by each
new measurement and quietly absorb a sluggish response. Fitted on no-fault flight, the constants that
theory pins down come out near 1: roll gain 1.00, turn gain 0.93. The pitch fit is much weaker (R2 0.70).

Here both ailerons stick at neutral. The aircraft still turns, but seconds late:

![Roll command response before and after both ailerons stick](results/example.png)

The residuals feed one Mahalanobis distance. The same distance on raw signals, and on plain commanded minus
measured, shows what the model itself adds.

## Keeping the comparison fair

The [protocol](docs/protocol.md) was committed before any detector was scored on a fault, with later
changes listed at its end. The main points:

- **Split by recording.** Several segments are cut from one flight, so a recording is never in both fitting
  and test data, and bootstrap resamples draw whole recordings.
- **Causal.** A detector wakes when an attitude message arrives and sees only messages that had reached the
  recorder by then; no interpolation. A test cuts real flights short and requires identical scores.
- **Thresholds never see a fault.** Fitting and thresholds use the no-fault flights. That is 8.4 minutes, so
  a second "expanded" split adds pre-fault flight from other recordings. It did not rescue the learned detectors.
- **Same false-alarm rate.** Each detector's threshold is scaled until all have 10 false alarms per hour on
  pre-fault flight. This makes the ranking fair but uses the test flights' pre-fault data, so it is a
  comparison, not a deployable setting. The thresholds a detector would really have shipped with are
  reported too, and almost nothing is detected with them.
- **Fixed 7.5 s horizon.** The shortest post-fault record is 7.7 s, so no miss is caused by the log ending.

## Results

<!-- results:begin -->
### At a matched 10 false alarms per flight hour (primary comparison)

| Detector | Kind | Strict: mean delay (s) | Strict: detected (%) | By chance (%) | Expanded: mean delay (s) | Expanded: detected (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Physics residual | physics | 6.37 (5.20 to 7.18) | 28 (12 to 49) | 2 | 6.24 (5.11 to 7.05) | 31 (16 to 52) |
| PCA | generic | 6.80 (5.68 to 7.50) | 14 (0 to 37) | 2 | 7.13 (6.00 to 7.50) | 8 (0 to 33) |
| Autoencoder | generic | 6.99 (5.96 to 7.50) | 11 (0 to 30) | 2 | 7.12 (6.20 to 7.50) | 8 (0 to 25) |
| k-means | generic | 7.35 (7.05 to 7.50) | 8 (0 to 18) | 1 | 7.17 (6.65 to 7.50) | 8 (0 to 19) |
| ARIMA | generic | 6.72 (6.06 to 7.50) | 14 (0 to 26) | 2 | 7.22 (6.05 to 7.50) | 6 (0 to 28) |
| Raw signals | ladder | 7.12 (6.04 to 7.50) | 8 (0 to 32) | 2 | 7.09 (6.05 to 7.50) | 8 (0 to 30) |
| Commanded - measured | ladder | 6.94 (6.11 to 7.50) | 14 (0 to 32) | 2 | 6.98 (6.01 to 7.50) | 11 (0 to 32) |
| Commands only | leak probe | 7.04 (6.13 to 7.49) | 11 (2 to 26) | 1 | 7.06 (6.15 to 7.48) | 11 (2 to 26) |
| Actuator outputs | leak probe | 3.80 (3.28 to 4.93) | 100 (100 to 100) | 2 | 3.69 (3.21 to 4.96) | 100 (100 to 100) |
| Elapsed time | leak probe | 6.76 (5.52 to 7.23) | 14 (5 to 38) | 1 | 6.97 (5.50 to 7.22) | 11 (6 to 38) |
| Low altitude | leak probe | 5.72 (4.87 to 6.40) | 56 (36 to 74) | 2 | 5.72 (4.87 to 6.40) | 56 (36 to 74) |

### Physics residual minus each detector, same false-alarm rate

Difference in mean delay (s); negative means physics is faster. Strict split.

| Against | All | Engine | Control surface |
| --- | --- | --- | --- |
| PCA | -0.43 (-1.21 to 0.24) | 0.10 (-0.53 to 0.84) | -1.35 (-2.77 to -0.35) |
| Autoencoder | -0.61 (-1.32 to 0.18) | 0.07 (-0.53 to 0.85) | -1.82 (-3.05 to -0.44) |
| k-means | -0.97 (-2.03 to -0.26) | -0.26 (-0.81 to 0.00) | -2.23 (-4.25 to -0.49) |
| ARIMA | -0.34 (-1.71 to 0.44) | 0.59 (-0.51 to 1.36) | -1.98 (-3.91 to -0.60) |
| Raw signals | -0.75 (-1.54 to 0.08) | -0.13 (-0.61 to 0.53) | -1.83 (-3.26 to -0.32) |
| Commanded - measured | -0.57 (-1.19 to 0.00) | -0.15 (-0.76 to 0.20) | -1.31 (-2.34 to 0.00) |

### Detected within 7.5 s, by fault type

Strict split at 10 false alarms per hour: detected / sequences, then mean delay (s).

| Fault | n | Physics residual | PCA | Autoencoder | k-means | ARIMA | Commanded - measured | Commands only | Actuator outputs | Elapsed time | Low altitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Engine | 23 | 3, 7.2 | 2, 7.1 | 2, 7.2 | 1, 7.5 | 3, 6.7 | 1, 7.4 | 3, 6.8 | 23, 4.0 | 3, 6.8 | 17, 5.1 |
| Engine, replanned | 16 | 3, 7.1 | 2, 7.0 | 2, 7.0 | 1, 7.5 | 3, 6.3 | 1, 7.3 | 3, 6.5 | 16, 4.0 | 2, 7.0 | 13, 4.8 |
| Engine, not replanned | 7 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 7, 4.0 | 1, 6.4 | 4, 6.0 |
| One aileron | 6 | 1, 7.2 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 6, 3.5 | 1, 7.0 | 1, 6.8 |
| Two surfaces | 2 | 1, 5.9 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 0, 7.5 | 2, 3.7 | 1, 3.8 | 0, 7.5 |
| Rudder hardover | 3 | 3, 0.7 | 2, 3.5 | 1, 5.4 | 1, 7.1 | 1, 5.4 | 2, 4.1 | 0, 7.5 | 3, 3.5 | 0, 7.5 | 1, 5.7 |
| Elevator | 2 | 2, 3.1 | 1, 5.0 | 1, 5.2 | 1, 5.4 | 1, 6.3 | 2, 3.9 | 1, 7.2 | 2, 2.7 | 0, 7.5 | 1, 7.4 |

### With each detector's own threshold

The threshold each detector would have shipped with, set on fault-free flight alone. Where nothing was observed, the upper limit is the one-sided 95 % bound for zero events (Poisson in flight hours, binomial in recordings).

| Detector | Strict: false alarms per hour | detected (%) | mean delay (s) | Expanded: false alarms per hour | detected (%) | mean delay (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Physics residual | 0 (0 to 3.4) | 3 (0 to 9) | 7.39 (7.14 to 7.50) | 0 (0 to 3.4) | 6 (0 to 14) | 7.25 (6.89 to 7.50) |
| PCA | 3.4 (0.0 to 7.5) | 6 (0 to 14) | 7.22 (6.82 to 7.50) | 1.1 (0.0 to 3.5) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| Autoencoder | 2.3 (0.0 to 5.5) | 3 (0 to 9) | 7.39 (7.14 to 7.50) | 1.1 (0.0 to 3.5) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| k-means | 1.1 (0.0 to 3.5) | 3 (0 to 9) | 7.43 (7.27 to 7.50) | 1.1 (0.0 to 3.5) | 3 (0 to 9) | 7.43 (7.27 to 7.50) |
| ARIMA | 1.1 (0.0 to 3.9) | 0 (0 to 11) | 7.50 (7.50 to 7.50) | 1.1 (0.0 to 3.5) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| Raw signals | 5.7 (2.1 to 10.5) | 6 (0 to 14) | 7.24 (6.86 to 7.50) | 1.1 (0.0 to 3.5) | 3 (0 to 9) | 7.37 (7.07 to 7.50) |
| Commanded - measured | 0 (0 to 3.4) | 3 (0 to 9) | 7.36 (7.04 to 7.50) | 1.1 (0.0 to 3.5) | 3 (0 to 9) | 7.36 (7.04 to 7.50) |
| Commands only | 0 (0 to 3.4) | 0 (0 to 11) | 7.50 (7.50 to 7.50) | 0 (0 to 3.4) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| Actuator outputs | 2.3 (0.0 to 5.5) | 3 (0 to 9) | 7.41 (7.22 to 7.50) | 1.1 (0.0 to 3.7) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| Elapsed time | 26.1 (21.0 to 30.7) | 3 (0 to 9) | 7.33 (6.95 to 7.50) | 1.1 (0.0 to 3.5) | 0 (0 to 11) | 7.50 (7.50 to 7.50) |
| Low altitude | 0 (0 to 3.4) | 11 (3 to 24) | 7.38 (7.24 to 7.49) | 0 (0 to 3.4) | 11 (3 to 24) | 7.38 (7.24 to 7.49) |

### Other false-alarm rates and smoothing constants

Strict split, mean delay (s).

| Setting | Physics residual | PCA | Autoencoder | k-means | ARIMA |
| --- | --- | --- | --- | --- | --- |
| 5 per hour | 6.53 | 7.22 | 7.22 | 7.39 | 7.50 |
| 10 per hour | 6.37 | 6.80 | 6.99 | 7.35 | 6.72 |
| 20 per hour | 6.02 | 5.93 | 6.05 | 7.13 | 6.57 |
| 40 per hour | 4.90 | 5.84 | 6.10 | 6.29 | 5.48 |
| 10 per hour, 0.0 s smoothing | 6.30 | 6.74 | 6.59 | 7.06 | 7.31 |
| 10 per hour, 0.5 s smoothing | 6.26 | 6.78 | 6.80 | 7.34 | 7.39 |
| 10 per hour, 1.0 s smoothing | 6.37 | 6.80 | 6.99 | 7.35 | 6.72 |
| 10 per hour, 2.0 s smoothing | 6.53 | 7.17 | 7.18 | 7.38 | 6.89 |

### Which residual responds

Mean absolute residual in fault-free standard deviations, before the fault and from 1 to 7.5 s after it.

| Fault | Roll | Pitch | Turn | Energy |
| --- | --- | --- | --- | --- |
| Engine | 0.8 / 1.0 | 0.7 / 1.6 | 0.9 / 1.0 | 0.7 / 2.7 |
| Elevator | 0.5 / 1.0 | 0.6 / 5.2 | 0.6 / 1.0 | 0.5 / 1.4 |
| One aileron | 0.7 / 1.4 | 0.5 / 0.8 | 0.7 / 0.8 | 0.5 / 0.8 |
| Rudder hardover | 0.5 / 5.1 | 0.5 / 2.0 | 0.4 / 3.3 | 0.5 / 0.6 |
| Two surfaces | 0.6 / 3.7 | 0.5 / 0.5 | 0.8 / 0.4 | 0.4 / 0.1 |

### Post hoc: one residual at a time

Run after seeing the results above, to find out why the combined distance misses engine failures. Strict split, 10 false alarms per hour: detected / sequences.

| Residual | Engine (23) | One aileron (6) | Two surfaces (2) | Rudder hardover (3) | Elevator (2) | Mean delay (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Roll | 0 | 2 | 1 | 3 | 0 | 6.69 (5.60 to 7.50) |
| Pitch | 2 | 1 | 0 | 1 | 1 | 6.80 (4.74 to 7.30) |
| Turn | 3 | 0 | 0 | 3 | 0 | 6.54 (5.43 to 7.43) |
| Energy deficit | 4 | 0 | 0 | 0 | 1 | 7.20 (6.73 to 7.44) |
| All four (main result) | 3 | 1 | 1 | 3 | 2 | 6.37 (5.20 to 7.18) |

Fault sequences in which the alarm was already on at onset, so that no detection could count: Physics residual 0, PCA 0, Autoencoder 0, k-means 0, ARIMA 0, Raw signals 0, Commanded - measured 0, Commands only 0, Actuator outputs 0, Elapsed time 7, Low altitude 0.

Identified model (all no-fault sequences): roll loop 2.87 rad/s, damping 1.02, gain 1.00, R2 0.99; pitch loop 3.08 rad/s, damping 0.37, delay 0.8 s, gain 0.68, R2 0.70; coordinated-turn gain 0.93 (theory: 1).

Data: 36 fault sequences from 27 recordings, 53 min of pre-fault flight for counting false alarms, 8.4 min of no-fault flight after warm-up for fitting and thresholds.

### What the dataset gives away

| Check | Finding |
| --- | --- |
| Fault injection visible in actuator outputs | 36 of 36 faults; output freezes a median of 0.55 s after the label |
| Sequence length alone | separates fault from no-fault sequences with AUC 0.94 (median 115 s against 57 s); no fault starts before 49 s |
| Pitot sensor working | elevator: 0 of 2; engine: 11 of 23; none: 2 of 10; one aileron: 0 of 6; rudder hardover: 0 of 3; two surfaces: 0 of 2 |
| Mission replanned at the fault | engine: 16 of 23; one aileron: 1 of 6 |
| Measured attitude update rate | logged at 19.3 Hz, value changes at 2.5 Hz |
| Fault label period | 2018-07: 0.2 s; 2018-09: 0.5 s; 2018-10: 0.5 s |
| Rebuilt airspeed against a working pitot | median RMSE 1.4 m/s over 13 flights (ground speed alone: 2.2 m/s) |
<!-- results:end -->

## Where this falls short

- **Small numbers.** 27 recordings, and only 2 to 6 sequences of each control-surface type. The per-type rows
  are anecdotes. At 10 false alarms per hour, each threshold rests on seven or eight events.
- **The residual design is not blind.** I had looked at plots around nine faults before choosing the four
  residuals. Parameters and thresholds never saw a fault; the idea did.
- **Engine failure is mostly unsolved.** The energy residual moves from 0.7 to 2.7 standard deviations, but
  normal flight has excursions as large. I guessed that combining residuals was hiding it; used alone it still
  catches only 4 of 23, so that guess was wrong. My next suspect, untested, is airspeed rebuilt from a slow wind
  estimate. A model given the *requested* throttle might do better, but ALFA records only the overwritten one.
- **One aircraft, one airfield, sudden faults.** Nothing here speaks to gradual wear, other airframes or
  sensor faults.
- **Delays are coarse**: attitude arrives every 0.4 s and the fault label every 0.2 or 0.5 s.
- **The generic detectors are plain versions** with settings fixed in advance and never tuned. A tuned or larger
  model could do better, but there is no clean data left here to tune it on.

## Run it

```sh
make test    # lint, tests, and a check that the tables above match results/
make eval    # rescore everything from the committed data; rewrites results/ and the tables
make data    # rebuild the data from the official archive (272 MB download, checksums verified)
```

Python 3.14; dependencies install into `.venv` (about 1.1 GB on macOS, mostly PyTorch). `make eval` uses two
processes. Its main step took 22 minutes on a heavily loaded laptop.

The derived data in `data/derived` is 1.3 MB and is
[redistributed with attribution](data/derived/SOURCE.md) under CC BY 4.0. Dataset paper: A. Keipour,
M. Mousaei and S. Scherer, "ALFA: A Dataset for UAV Fault and Anomaly Detection", IJRR, 2021,
[arXiv:1907.06268](https://arxiv.org/abs/1907.06268).
