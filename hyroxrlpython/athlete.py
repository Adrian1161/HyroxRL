"""Athlete model for the Hyrox doubles env.

Conventions
-----------
* Fatigue is a continuous tuple ``(cardio, muscle)``, each in [0, 1].
* ``effort`` is -1 (easy), 0 (even), or +1 (hard).
* ``share`` is the fraction of a leg's work this athlete does.
  - Runs: both athletes run the whole leg, so share = 1 for each.
  - Stations: the two shares sum to 1. share = 0 means "resting":
    no work, no added fatigue, and the athlete recovers.
* ``leg_type`` is "run", "station", or "sled" (sled push/pull, which use
  the extra ``sled_skill``). The env maps its leg table onto these three.
* Pair time rule (done in the env, not here): runs use the max of the two
  athletes' times; stations use the sum of each partner's share-weighted
  time (``leg_time`` already scales by share, so a resting partner adds 0).
"""

from __future__ import annotations

from dataclasses import dataclass

Fatigue = tuple[float, float]  # (cardio, muscle), each in [0, 1]

FRESH: Fatigue = (0.0, 0.0)

# A leg counts as a blow-up when either component reaches this level.
BLOWUP_THRESHOLD = 0.9

# Handoff decision: the athlete model keeps no handoff time. Swap overhead is
# folded into the env's station base times. The env may add this constant per
# station if it ever wants an explicit handoff cost.
HANDOFF_TIME_S = 0.0

# One small table for effort. Two multipliers per level:
#   time_factor    scales leg time (below 1 = faster)
#   fatigue_factor scales fatigue gained while working. Its inverse scales
#                  recovery, so easy effort recovers more and hard recovers less.
EFFORT_TABLE: dict[int, dict[str, float]] = {
    -1: {"time_factor": 1.06, "fatigue_factor": 0.70},
    0: {"time_factor": 1.00, "fatigue_factor": 1.00},
    +1: {"time_factor": 0.95, "fatigue_factor": 1.40},
}

# How much each fatigue component slows each leg type (rows sum to 1).
# Running is mostly cardio-limited, stations mostly muscle-limited.
FATIGUE_WEIGHTS: dict[str, tuple[float, float]] = {
    "run": (0.65, 0.35),
    "station": (0.35, 0.65),
    "sled": (0.30, 0.70),
}


@dataclass(frozen=True)
class Athlete:
    name: str
    # Skills: multipliers on base time, below 1 is faster.
    run_skill: float
    station_skill: float
    sled_skill: float  # extra multiplier on top of station_skill for sleds
    # Fatigue dynamics (per full-share leg at effort 0, demand 1).
    cardio_gain: float
    muscle_gain: float
    cardio_recovery: float  # per full rest leg (share 0) at effort 0
    muscle_recovery: float
    # Slowdown at fatigue 1.0 is (1 + fatigue_sensitivity).
    fatigue_sensitivity: float

    def __post_init__(self) -> None:
        for field in (
            "run_skill",
            "station_skill",
            "sled_skill",
            "cardio_gain",
            "muscle_gain",
            "cardio_recovery",
            "muscle_recovery",
            "fatigue_sensitivity",
        ):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")


def _check(effort: int, share: float) -> None:
    if effort not in EFFORT_TABLE:
        raise ValueError(f"effort must be -1, 0 or 1, got {effort!r}")
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must be in [0, 1], got {share!r}")


def _skill(athlete: Athlete, leg_type: str) -> float:
    if leg_type == "run":
        return athlete.run_skill
    if leg_type == "station":
        return athlete.station_skill
    if leg_type == "sled":
        return athlete.station_skill * athlete.sled_skill
    raise ValueError(f"unknown leg_type {leg_type!r}")


def leg_time(
    athlete: Athlete,
    leg_type: str,
    base_time: float,
    effort: int,
    fatigue: Fatigue,
    share: float = 1.0,
) -> float:
    """Noise-free time (seconds) for this athlete's part of one leg.

    base_time is the time one fresh, skill-1.0 athlete needs for the whole leg
    (from the env's leg table). Result is scaled by share, so share 0 gives 0.
    """
    _check(effort, share)
    wc, wm = FATIGUE_WEIGHTS[leg_type]
    f_eff = wc * fatigue[0] + wm * fatigue[1]
    fatigue_mult = 1.0 + athlete.fatigue_sensitivity * f_eff
    time_mult = EFFORT_TABLE[effort]["time_factor"]
    return base_time * _skill(athlete, leg_type) * time_mult * fatigue_mult * share


def update_fatigue(
    athlete: Athlete,
    fatigue: Fatigue,
    cardio_demand: float,
    muscle_demand: float,
    effort: int,
    share: float = 1.0,
) -> Fatigue:
    """Fatigue after one leg, clipped to [0, 1].

    Working part (share): adds demand * gain * fatigue_factor.
    Resting part (1 - share): subtracts recovery / fatigue_factor.
    So share 0 means pure recovery, and share 1 (runs) means pure gain.
    """
    _check(effort, share)
    ff = EFFORT_TABLE[effort]["fatigue_factor"]
    rest = 1.0 - share

    cardio = (
        fatigue[0]
        + share * ff * cardio_demand * athlete.cardio_gain
        - rest * athlete.cardio_recovery / ff
    )
    muscle = (
        fatigue[1]
        + share * ff * muscle_demand * athlete.muscle_gain
        - rest * athlete.muscle_recovery / ff
    )
    return (min(1.0, max(0.0, cardio)), min(1.0, max(0.0, muscle)))


def is_blown_up(fatigue: Fatigue, threshold: float = BLOWUP_THRESHOLD) -> bool:
    """True if either fatigue component is at or above the threshold."""
    return fatigue[0] >= threshold or fatigue[1] >= threshold


# --- Presets (illustrative) -------------------------------------------------


def runner() -> Athlete:
    """Faster on runs, slower on stations and sleds; strong cardio recovery."""
    return Athlete(
        name="runner",
        run_skill=0.92,
        station_skill=1.06,
        sled_skill=1.04,
        cardio_gain=0.75,
        muscle_gain=1.10,
        cardio_recovery=0.12,
        muscle_recovery=0.06,
        fatigue_sensitivity=0.30,
    )


def station_specialist() -> Athlete:
    """Slower on runs, faster on stations and especially sleds; strong muscle recovery."""
    return Athlete(
        name="station_specialist",
        run_skill=1.08,
        station_skill=0.94,
        sled_skill=0.90,
        cardio_gain=1.10,
        muscle_gain=0.80,
        cardio_recovery=0.07,
        muscle_recovery=0.10,
        fatigue_sensitivity=0.35,
    )
