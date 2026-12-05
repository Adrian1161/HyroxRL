"""Hyrox doubles pacing environment.

One episode = 8 legs. Each leg is a 1 km run followed by one station, done by
a pair of athletes (athlete.py). The agent picks, per leg, a run effort and how
the station work is split between the two athletes.

"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

import athlete as A
from athlete import Fatigue

# --- Leg table --------------------------------------------------------------


class Leg(NamedTuple):
    station: str
    station_type: str  # "station" or "sled" (maps onto athlete.leg_type)
    run_base: float  # min, 1 km run, one fresh skill-1.0 athlete
    station_base: float  # min, whole station by one fresh skill-1.0 athlete
    run_cardio: float  # demand per run
    run_muscle: float
    station_cardio: float  # demand per station
    station_muscle: float


LEG_TABLE: tuple[Leg, ...] = (
    Leg("skierg", "station", 4.28, 4.28, 0.06, 0.03, 0.088, 0.080),
    Leg("sled_push", "sled", 4.28, 2.45, 0.06, 0.03, 0.055, 0.160),
    Leg("sled_pull", "sled", 4.28, 2.62, 0.06, 0.03, 0.055, 0.160),
    Leg("burpee_broad_jump", "station", 4.28, 5.38, 0.06, 0.03, 0.088, 0.112),
    Leg("row", "station", 4.28, 4.28, 0.06, 0.03, 0.088, 0.064),
    Leg("farmers_carry", "station", 4.28, 1.97, 0.06, 0.03, 0.033, 0.112),
    Leg("sandbag_lunges", "station", 4.28, 4.90, 0.06, 0.03, 0.055, 0.144),
    Leg("wall_balls", "station", 4.28, 4.90, 0.06, 0.03, 0.077, 0.128),
)
N_LEGS = len(LEG_TABLE)

# --- Constants --------------------------------------------------------------

NOISE_SIGMA = 0.02  # leg time *= exp(sigma * z), z ~ N(0, 1)
BLOWUP_PENALTY = 1.25  # placeholder; leg time multiplier on a blow-up leg
STATION_EFFORT = 0  # station effort is fixed; the action sets run effort only

# 3-point Gauss-Hermite quadrature for z ~ N(0, 1): (z, weight). For value iteration.
NOISE_POINTS: tuple[tuple[float, float], ...] = (
    (-math.sqrt(3.0), 1.0 / 6.0),
    (0.0, 2.0 / 3.0),
    (math.sqrt(3.0), 1.0 / 6.0),
)

# Actions: index = 3 * (run_effort + 1) + split_index; value = (run effort, share to athlete A)
RUN_EFFORTS = (-1, 0, 1)
SPLITS = (0.3, 0.5, 0.7)
ACTIONS: tuple[tuple[int, float], ...] = tuple(
    (e, w) for e in RUN_EFFORTS for w in SPLITS
)
N_ACTIONS = len(ACTIONS)
EVEN_ACTION = ACTIONS.index((0, 0.5))  # index 4

# Athlete A is the runner, athlete B the station specialist.
ATHLETES = (A.runner(), A.station_specialist())

# --- State and binning ------------------------------------------------------

N_BINS = 5  # uniform bins on [0, 1]; centers 0.1, 0.3, 0.5, 0.7, 0.9
_PER_LEG = N_BINS**4
N_STATES = N_LEGS * _PER_LEG + 1  # last index is the terminal state
TERMINAL_STATE = N_STATES - 1

# (leg, athlete A fatigue, athlete B fatigue)
State = tuple[int, Fatigue, Fatigue]


def fresh_state() -> State:
    return (0, A.FRESH, A.FRESH)


def fatigue_bin(f: float) -> int:
    return min(int(f * N_BINS), N_BINS - 1)


def bin_center(b: int) -> float:
    return (b + 0.5) / N_BINS


def state_index(state: State) -> int:
    """Discrete index: leg, then (cardio, muscle) bins for A and B."""
    leg, fa, fb = state
    if leg >= N_LEGS:
        return TERMINAL_STATE
    idx = leg
    for f in (fa[0], fa[1], fb[0], fb[1]):
        idx = idx * N_BINS + fatigue_bin(f)
    return idx


def index_to_state(idx: int) -> State:
    """Representative (bin-center) continuous state for a discrete index."""
    if not 0 <= idx < TERMINAL_STATE:
        raise ValueError(f"not a non-terminal state index: {idx}")
    bins = []
    for _ in range(4):
        idx, b = divmod(idx, N_BINS)
        bins.append(bin_center(b))
    leg = idx
    mb, cb, ma, ca = bins  # popped in reverse order
    return (leg, (ca, ma), (cb, mb))


# --- Shared transition ------------------------------------------------------


class Transition(NamedTuple):
    next_state: State
    leg_time: float  # total, after noise and any penalty
    run_time: float  # before noise/penalty
    station_time: float  # before noise/penalty
    blown_up: bool


def transition(
    state: State,
    action: int,
    z: float = 0.0,
    athletes: tuple[A.Athlete, A.Athlete] = ATHLETES,
) -> Transition:
    """One leg (run, then station). z is a standard-normal noise value."""
    leg, fa, fb = state
    row = LEG_TABLE[leg]
    effort, w = ACTIONS[action]
    a, b = athletes

    # Run: both athletes run the whole km, pair time is the slower one.
    run_time = max(
        A.leg_time(a, "run", row.run_base, effort, fa, 1.0),
        A.leg_time(b, "run", row.run_base, effort, fb, 1.0),
    )
    fa = A.update_fatigue(a, fa, row.run_cardio, row.run_muscle, effort, 1.0)
    fb = A.update_fatigue(b, fb, row.run_cardio, row.run_muscle, effort, 1.0)

    # Station: A does share w, B does 1 - w; times add. The partner's rest
    # fraction recovers inside update_fatigue.
    station_time = A.leg_time(
        a, row.station_type, row.station_base, STATION_EFFORT, fa, w
    ) + A.leg_time(b, row.station_type, row.station_base, STATION_EFFORT, fb, 1.0 - w)
    fa = A.update_fatigue(
        a, fa, row.station_cardio, row.station_muscle, STATION_EFFORT, w
    )
    fb = A.update_fatigue(
        b, fb, row.station_cardio, row.station_muscle, STATION_EFFORT, 1.0 - w
    )

    t = (run_time + station_time) * math.exp(NOISE_SIGMA * z)

    # Blow-up: either athlete at/above threshold at the end of the leg.
    blown = A.is_blown_up(fa) or A.is_blown_up(fb)
    if blown:
        t *= BLOWUP_PENALTY

    return Transition((leg + 1, fa, fb), t, run_time, station_time, blown)


# --- Environment ------------------------------------------------------------


class HyroxEnv:
    n_actions = N_ACTIONS
    n_states = N_STATES
    terminal_state = TERMINAL_STATE

    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.state: State = fresh_state()
        self.done = False

    def reset(self, seed: int | None = None) -> int:
        self.rng = np.random.default_rng(seed)
        self.state = fresh_state()
        self.done = False
        return state_index(self.state)

    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action!r}")
        z = float(self.rng.standard_normal())
        tr = transition(self.state, action, z)
        self.state = tr.next_state
        self.done = tr.next_state[0] >= N_LEGS
        info = {
            "leg": tr.next_state[0] - 1,
            "station": LEG_TABLE[tr.next_state[0] - 1].station,
            "leg_time": tr.leg_time,
            "run_time": tr.run_time,
            "station_time": tr.station_time,
            "blown_up": tr.blown_up,
            "fatigue_a": tr.next_state[1],
            "fatigue_b": tr.next_state[2],
            "action": ACTIONS[action],
        }
        return state_index(self.state), -tr.leg_time, self.done, info
