"""Turn the per-topic CSVs into one causal record per sequence.

Detectors tick when an IMU attitude message arrives. The "measured" attitude topics are logged at about
19 Hz but only change at about 2.5 Hz (the same rate as the IMU topic), so a 20 Hz grid would mostly
hold repeated values. At a tick every other signal takes its latest message by *recorder arrival time*
(the `%time` column), never by sensor timestamp and never by interpolation.
"""
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import SUBSET, TOPICS

DERIVED = Path(__file__).resolve().parent.parent / "data" / "derived" / "sequences.npz"
LOGGING = DERIVED.with_name("logging.json")

SIGNALS = ("roll_cmd", "roll", "pitch_cmd", "pitch", "yaw_err", "p", "q", "r", "airspeed_est", "climb")
EXTRA = ("altitude", "pitot", "groundspeed", "throttle", "pwm_aileron_a", "pwm_elevator", "pwm_throttle",
         "pwm_rudder", "pwm_aileron_l", "pwm_aileron_r")
# rc-out channel indices of the last six EXTRA columns; 1, 2 and 3 follow from which output freezes under
# which labelled fault, and 4 and 5 from the left- and right-aileron faults. Channel 0 never moves.
PWM = (0, 1, 2, 3, 4, 5)
FAULT_TOPICS = ("engines", "aileron", "rudder", "elevator")


@dataclass(frozen=True)
class Sequence:
    """One processed segment. Detectors read t, x, cmd_t, cmd; the rest is for labels and leak probes."""
    name: str
    recording: str
    fault: str              # "none", "unknown" or a fault type
    replanned: bool         # the mission computer switched to an emergency trajectory
    t: np.ndarray           # tick arrival times, seconds from sequence start
    x: np.ndarray           # ticks by SIGNALS
    cmd_t: np.ndarray       # command message arrival times
    cmd: np.ndarray         # commands by (roll_cmd, pitch_cmd), full logged rate
    extra: np.ndarray       # ticks by EXTRA
    onset: float            # first label message, nan without a fault
    label_period: float     # median label spacing, nan without a fault
    end: float

    @property
    def is_fault(self):
        return np.isfinite(self.onset)

    def cut(self, until):
        """The sequence as it was known at time `until`."""
        k, c = np.searchsorted(self.t, until, "right"), np.searchsorted(self.cmd_t, until, "right")
        return Sequence(self.name, self.recording, self.fault, self.replanned, self.t[:k], self.x[:k],
                        self.cmd_t[:c], self.cmd[:c], self.extra[:k], self.onset, self.label_period, until)


def latest(t_msg, values, t_query):
    """Value of the most recent message at or before each query time; nan before the first message."""
    i = np.searchsorted(t_msg, t_query, "right") - 1
    out = np.asarray(values, float)[np.maximum(i, 0)]
    out[i < 0] = np.nan
    return out


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def fault_type(name):
    tail = re.split(r"\d{2}-\d{2}-\d{2}(?:_\d)?_", name, maxsplit=1)[1].replace("_with_emr_traj", "")
    return {"no_failure": "none", "no_ground_truth": "unknown", "engine_failure": "engine",
            "elevator_failure": "elevator", "rudder_right_failure": "rudder hardover",
            "rudder_left_failure": "rudder hardover", "left_aileron_failure": "one aileron",
            "right_aileron_failure": "one aileron", "left_aileron__right_aileron__failure": "one aileron",
            "both_ailerons_failure": "two surfaces", "rudder_zero__left_aileron_failure": "two surfaces",
            }[tail]


def build(name, topics):
    """topics maps a topic name to a dict of columns, each a float array."""
    nav = {k: topics[f"mavros-nav_info-{k}"] for k in ("roll", "pitch", "yaw", "velocity")}
    imu, hud, rc = topics["mavros-imu-data"], topics["mavros-vfr_hud"], topics["mavros-rc-out"]
    wind, alt = topics["mavros-wind_estimation"], topics["mavros-global_position-rel_alt"]
    t0 = min(v["%time"][0] for k, v in topics.items() if len(v["%time"]) and k.startswith("mavros"))
    sec = lambda table: (table["%time"] - t0) / 1e9  # noqa: E731
    t = sec(imu)

    def at(table, column):
        return latest(sec(table), table[f"field.{column}"], t)

    # Attitude from the IMU quaternion. MAVROS publishes ENU/forward-left-up, so pitch and the y and z
    # rates change sign to reach the aircraft convention the commands use.
    qx, qy, qz, qw = (imu[f"field.orientation.{c}"] for c in "xyzw")
    roll = np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx**2 + qy**2)))
    pitch = -np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1, 1)))
    p, q, r = (s * np.degrees(imu[f"field.angular_velocity.{c}"]) for s, c in ((1, "x"), (-1, "y"), (-1, "z")))
    # Airspeed = ground velocity (north, east) plus the direction the wind comes from. The pitot reads
    # zero in most flights, so it cannot be used; see audit.py for the check where it works.
    v_n, v_e = at(nav["velocity"], "meas_x"), at(nav["velocity"], "meas_y")
    airspeed = np.hypot(v_n + at(wind, "twist.linear.y"), v_e + at(wind, "twist.linear.x"))
    x = np.column_stack([at(nav["roll"], "commanded"), roll, at(nav["pitch"], "commanded"), pitch,
                         wrap(at(nav["yaw"], "commanded") - at(nav["yaw"], "measured")), p, q, r, airspeed,
                         -at(nav["velocity"], "meas_z")])
    extra = np.column_stack([at(alt, "data"), at(hud, "airspeed"), at(hud, "groundspeed"), at(hud, "throttle"),
                             *(at(rc, f"channels{c}") for c in PWM)])
    ok = np.isfinite(x).all(1) & np.isfinite(extra).all(1)  # ticks before every topic has reported once
    labels = [sec(topics[f"failure_status-{k}"]) for k in FAULT_TOPICS if f"failure_status-{k}" in topics]
    onset = min((v[0] for v in labels), default=np.nan)
    period = max((np.median(np.diff(v)) for v in labels), default=np.nan)
    stamp = re.match(r"carbonZ_(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", name)[1]
    cmd_t = sec(nav["roll"])
    cmd = np.column_stack([nav["roll"]["field.commanded"],
                           latest(sec(nav["pitch"]), nav["pitch"]["field.commanded"], cmd_t)])
    known = np.isfinite(cmd).all(1)
    return Sequence(name.removeprefix("carbonZ_"), stamp, fault_type(name), "emr_traj" in name, t[ok], x[ok],
                    cmd_t[known], cmd[known], extra[ok], float(onset), float(period), float(t[-1]))


def read_csv(file):
    """Numeric columns of one topic. Arrival times stay integer nanoseconds until t0 is subtracted."""
    table = pd.read_csv(file, dtype={"%time": np.int64}).select_dtypes("number")
    return {name: column.to_numpy() for name, column in table.items()}


def logging_facts(topics):
    """How often the advertised 20 Hz attitude topic is written, and how often its value changes."""
    table = topics["mavros-nav_info-roll"]
    span = (table["%time"][-1] - table["%time"][0]) / 1e9
    changes = {k: int(np.count_nonzero(np.diff(table[f"field.{k}"]))) / span for k in ("measured", "commanded")}
    return {"logged_hz": len(table["%time"]) / span, "measured_changes_hz": changes["measured"],
            "commanded_changes_hz": changes["commanded"]}


def read_raw(archive=SUBSET):
    """Sequences, and logging facts by sequence name."""
    wanted = {}
    with zipfile.ZipFile(archive) as z:
        for path in z.namelist():
            name, file = path.split("/")[1:]
            topic = file.removeprefix(name + "-").removesuffix(".csv")
            if topic in TOPICS:
                wanted.setdefault(name, {})[topic] = read_csv(z.open(path))
    facts = {name.removeprefix("carbonZ_"): logging_facts(wanted[name]) for name in sorted(wanted)}
    return [build(name, wanted[name]) for name in sorted(wanted)], facts


ARRAYS = ("t", "x", "cmd_t", "cmd", "extra")


def save(sequences, path=DERIVED):
    data = {}
    for s in sequences:
        for a in ARRAYS:  # millisecond times; float32 values
            v = getattr(s, a)
            data[f"{s.name}/{a}"] = np.round(v * 1000).astype(np.int32) if a.endswith("t") else v.astype(np.float32)
        data[f"{s.name}/meta"] = np.array([s.recording, s.fault, str(int(s.replanned)), repr(s.onset),
                                           repr(s.label_period), repr(s.end)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load(path=DERIVED):
    out = []
    with np.load(path) as z:
        for name in sorted({k.split("/")[0] for k in z.files}):
            rec, fault, emr, onset, period, end = z[f"{name}/meta"]
            arrays = [z[f"{name}/{a}"] / 1000 if a.endswith("t") else z[f"{name}/{a}"].astype(float) for a in ARRAYS]
            out.append(Sequence(name, str(rec), str(fault), emr == "1", *arrays, float(onset), float(period),
                                float(end)))
    return out


if __name__ == "__main__":
    sequences, facts = read_raw()
    save(sequences)
    LOGGING.write_text(json.dumps(facts, indent=1) + "\n")
    print(f"{len(sequences)} sequences, {sum(len(s.t) for s in sequences)} ticks, "
          f"{DERIVED.stat().st_size / 1e6:.2f} MB")
