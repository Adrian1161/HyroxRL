"""Baseline "no strategy" policy: even effort, even split, whatever the state."""

from hyrox_env import EVEN_ACTION


def even_pacing(s: int) -> int:
    return EVEN_ACTION
