# Evaluation protocol

Committed before any detector was scored on a fault. What had already been looked at by then: plots of
commands, attitude and actuator outputs around onset for nine fault sequences, and per-sequence
summary statistics. The four physics residuals below were chosen knowing what those plots look like, so
their *design* is not blind to the faults; their parameters and thresholds are.

## Units

- A **sequence** is one of the 47 processed ALFA segments. A **recording** is the original bag it was cut
  from (the timestamp in its name). Several sequences can share a recording, so a recording is the unit
  for every split and every bootstrap resample.
- `no_ground_truth` (1 sequence) is excluded everywhere: nobody recorded whether it contains a fault.
- 10 no-fault sequences, 36 fault sequences.

## Time

- Detectors tick when a new IMU attitude message arrives (about 2.5 Hz, irregular). At a tick, each other
  signal takes its most recent message **by arrival time at the recorder**. Nothing is interpolated.
- The first 5 s of each sequence are warm-up for every detector: no alarms counted.
- The label topic is published periodically, so the true onset lies between its first message and one
  label period earlier. Alarms in that gap are not false alarms and count as delay 0.

## Splits and thresholds

- **Strict (primary).** Fit and threshold on no-fault sequences only, excluding any from the recording
  under test.
- **Expanded (secondary).** Also fit and threshold on pre-onset portions of fault sequences from *other*
  recordings. This uses fault flights, though never post-onset data, and exists to ask whether learned
  detectors were only short of data.
- The threshold is the largest score over calibration sequences, where each is scored by a model fitted
  without its recording (cross-fitting). In the strict split this is about 8 minutes of data, so it
  cannot promise better than roughly 7 false alarms per hour.

## Metrics

- An alarm starts when the score exceeds the threshold and ends once it has stayed below for 5 s.
- **False alarms per flight hour**: alarms starting between warm-up and onset of the fault sequences.
- **Detection**: a *new* alarm after onset. If an alarm is already on at onset, it does not count until
  it has ended and restarted. Horizon 7.5 s, because the shortest post-fault record is about 7.9 s and a
  fixed horizon avoids censoring.
- **Restricted mean delay**: delay averaged over all fault sequences, with misses counted as 7.5 s.
- **Chance level**: the same detection rule applied at pseudo-onsets every 2.5 s in pre-fault flight.
- Intervals: 95 % percentile bootstrap over recordings, 2000 resamples.

**Primary comparison**: restricted mean delay, physics residual minus each generic detector, strict
split, with each detector's threshold multiplier set so that all have 10 false alarms per hour on the
pre-fault flight; paired bootstrap, with the multiplier re-matched in every resample.

## Detectors

All get the same signals and the same exponential smoothing of the score (1 s time constant).

- *Generic*, on a 5-tick (about 2 s) window: PCA reconstruction error (90 % of variance), autoencoder
  (one 32-unit layer, 8-unit code), k-means distance (8 clusters). ARIMA(2,0,1) one-step innovations per
  signal, combined as a Mahalanobis distance.
- *Physics residual*: command-driven second-order roll and pitch response with delay; coordinated-turn
  yaw rate; specific energy rate. Combined as a Mahalanobis distance.
- *Ladder*: the same Mahalanobis distance on raw signals and on commanded-minus-measured error, to
  separate what the residual contributes from what the statistic contributes.
- *Leak probes*: elapsed time; low altitude; commands only; actuator outputs. They exist to show how much
  the dataset gives away and are not candidates.

Actuator outputs and throttle are withheld from every real detector, because the faults were injected
by overwriting them in the autopilot.

Constants above are fixed. Sensitivity to the smoothing constant is reported, not used to choose it.

## Changes after the first commit

Made before any detector was scored on a fault:

- The grid for the attitude-loop delay was widened from 0.8 s to 1.6 s, because the pitch fit on no-fault
  flight sat on its edge (it stayed at 0.8 s). The autoencoder trains for a fixed 3000 steps.
- The expanded split cross-fits with five groups of recordings rather than one recording at a time.
- The "control surface" group (all 13 faults that are not engine failures) was added to the code. It was
  not in the text above, so treat it as secondary.

Made after seeing the results:

- `posthoc.py`, the one-residual-at-a-time table, and the count of alarms already on at onset.
- Exact upper bounds in place of bootstrap intervals where nothing was observed.

No detector, threshold rule or metric changed after the results were seen.
