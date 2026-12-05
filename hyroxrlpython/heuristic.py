"""Fatigue-reactive heuristic baselines.

Both read the state through ``E.index_to_state`` (grid-node fatigue values), so
they see exactly what the learned policies see.

Run effort (keyed to the more fatigued athlete, since the pair is limited by the
slower partner). Fatigue per athlete = max of its cardio and muscle values:
  worst >= HIGH  -> easy (-1)
  worst <  LOW   -> hard (+1)
  otherwise      -> even (0)

Station split ("fatigue" variant): give more of the station to the less fatigued
athlete when the two differ by at least MARGIN, else split evenly.
Split ("skill" variant): ignore fatigue and always give the station specialist
the larger share, i.e. "the athlete who is faster at stations does more".

HIGH, LOW and MARGIN are tunable parameters, not facts. Fatigue lives on the
grid 0, 0.25, 0.5, 0.75, 1.0, so only thresholds that fall between those values
change behavior.
"""

from __future__ import annotations

import hyrox_env as E
from even_pacing import even_pacing

HIGH = 0.7
LOW = 0.2  # tuned on seeds 50000..50199 (not the eval seeds); 0.3 scored worse
MARGIN = 0.2

# Athlete A (runner) takes this share of the station when the rule favors it.
_SPLIT_TO_RUNNER = max(E.SPLITS)
_SPLIT_TO_SPECIALIST = min(E.SPLITS)  # runner share 0.25 means specialist does 75%


def make_heuristic(high=HIGH, low=LOW, margin=MARGIN, split_rule="fatigue"):
    if split_rule not in ("fatigue", "skill"):
        raise ValueError("split_rule must be 'fatigue' or 'skill'")
    index = {act: i for i, act in enumerate(E.ACTIONS)}

    def policy(s: int) -> int:
        if s == E.TERMINAL_STATE:  # never acted on, but stay total
            return even_pacing(s)
        _, fa, fb = E.index_to_state(s)
        load_a, load_b = max(fa), max(fb)
        worst = max(load_a, load_b)

        if worst >= high:
            effort = -1
        elif worst < low:
            effort = 1
        else:
            effort = 0

        if split_rule == "skill":
            split = _SPLIT_TO_SPECIALIST
        elif load_b - load_a >= margin:
            split = _SPLIT_TO_RUNNER  # runner is fresher: give the runner more
        elif load_a - load_b >= margin:
            split = _SPLIT_TO_SPECIALIST
        else:
            split = 0.5
        return index[(effort, split)]

    return policy


heuristic = make_heuristic()
heuristic_skill_split = make_heuristic(split_rule="skill")
