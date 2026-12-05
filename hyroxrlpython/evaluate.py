"""Evaluate policies in the Hyrox simulator and write the report numbers and plots.

Policy interface: a function from a state index to an action index. Tables
(VI policy, Q-table) are wrapped with ``load_table_policy`` so this file only
ever sees functions.

Decisions (stated here so the report can quote them):
* Every policy is evaluated on the SAME evaluation seeds (default 1,000 episodes,
  seeds 10000..10999). One episode per seed value; ``reset(seed)`` makes an
  episode reproducible, so a repeated seed would just repeat the episode.
  Same seeds for every policy means paired comparisons.
* Error bars are STANDARD ERROR (std with ddof=1 divided by sqrt(n)).
  - Baselines and VI (one fixed policy): n = evaluation episodes.
  - Q-learning (several training seeds): evaluate each trained policy on the
    shared eval seeds, take one mean per training seed, and the error bar is the
    standard error across those per-seed means (n = training seeds).
* "Difference from even pacing" is paired on the eval seeds. For Q-learning it is
  one difference per training seed, aggregated the same way.

Inputs (all optional except the baselines, which are built in):
  --vi PATH        .npy VI result: policy array (N_STATES,) of ints, or a
                   value/Q table (N_STATES, N_ACTIONS) whose argmax is used.
  --q-dir DIR      folder of seed_<k>.npy Q-tables (or policy arrays), one per
                   training seed k.
  --q-log PATH     learning-curve log written by train.py, long-format CSV with
                   columns: seed,episode,eval_mean_time  (minutes, evaluated on
                   a fixed eval set at each checkpoint).

Outputs in --out (default results/): policy_results.csv, comparison.png,
q_learning_curve.png (if a log is given), vi_policy_race.png (if --vi is given).
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np

import hyrox_env as E
from even_pacing import even_pacing
from heuristic import heuristic, heuristic_skill_split

Policy = Callable[[int], int]

DEFAULT_EPISODES = 1000
EVAL_SEED_START = 10_000
EVEN_MEAN_RANGE_MIN = (71.0, 73.0)  # sanity band for even pacing (minutes)


# --- Policies ---------------------------------------------------------------


def constant_policy(effort: int, split: float) -> Policy:
    a = E.ACTIONS.index((effort, split))
    return lambda s: a


BASELINES: dict[str, Policy] = {
    "even_pacing": even_pacing,
    "always_easy": constant_policy(-1, 0.5),
    "always_hard": constant_policy(1, 0.5),
    "heuristic": heuristic,
    "heuristic_skill_split": heuristic_skill_split,
}


def load_table_policy(path: str) -> Policy:
    """Wrap a saved table as a policy. 2-D tables use argmax over actions."""
    table = np.load(path)
    if table.ndim == 2:
        table = np.argmax(table, axis=1)
    if table.shape != (E.N_STATES,):
        raise ValueError(f"{path}: expected {E.N_STATES} states, got shape {table.shape}")
    table = table.astype(int)
    return lambda s: int(table[s])


# --- Core evaluation --------------------------------------------------------


@dataclass
class EpisodeSet:
    seeds: list[int]
    totals: np.ndarray  # minutes per episode
    blowups: np.ndarray  # blow-up legs per episode
    actions: list[list[int]] | None = None


def run_episode(policy: Policy, seed: int, env: E.HyroxEnv):
    s = env.reset(seed)
    total, blow, actions, done = 0.0, 0, [], False
    while not done:
        a = int(policy(s))
        s, r, done, info = env.step(a)
        total -= r  # return is minus the time
        blow += int(info["blown_up"])
        actions.append(a)
    return total, blow, actions


def evaluate_policy(
    policy: Policy, seeds: list[int], record_actions: bool = False
) -> EpisodeSet:
    env = E.HyroxEnv()
    totals, blows, acts = [], [], []
    for seed in seeds:
        t, b, a = run_episode(policy, seed, env)
        totals.append(t)
        blows.append(b)
        if record_actions:
            acts.append(a)
    return EpisodeSet(list(seeds), np.array(totals), np.array(blows), acts or None)


# --- Statistics -------------------------------------------------------------


def stderr(x) -> float:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1) / math.sqrt(len(x)))


def summarize_single(name: str, kind: str, ev: EpisodeSet, even: EpisodeSet) -> dict:
    diff = ev.totals - even.totals
    return {
        "method": name,
        "kind": kind,
        "n_training_seeds": "",
        "n_eval_episodes": len(ev.seeds),
        "eval_seeds": f"{ev.seeds[0]}..{ev.seeds[-1]}",
        "mean_total_min": float(ev.totals.mean()),
        "stderr_min": stderr(ev.totals),
        "stderr_over": "eval episodes",
        "mean_blowup_legs": float(ev.blowups.mean()),
        "diff_vs_even_min": float(diff.mean()),
        "diff_stderr_min": stderr(diff),
    }


def summarize_learned(
    name: str, train_seeds: list[int], evs: list[EpisodeSet], even: EpisodeSet
) -> dict:
    means = np.array([e.totals.mean() for e in evs])
    diffs = np.array([(e.totals - even.totals).mean() for e in evs])
    return {
        "method": name,
        "kind": "learned",
        "n_training_seeds": len(evs),
        "n_eval_episodes": len(evs[0].seeds),
        "eval_seeds": f"{evs[0].seeds[0]}..{evs[0].seeds[-1]}",
        "mean_total_min": float(means.mean()),
        "stderr_min": stderr(means),
        "stderr_over": f"training seeds {train_seeds}",
        "mean_blowup_legs": float(np.mean([e.blowups.mean() for e in evs])),
        "diff_vs_even_min": float(diffs.mean()),
        "diff_stderr_min": stderr(diffs),
    }


# --- Outputs ----------------------------------------------------------------

COLORS = {"baseline": "#8a8f98", "deterministic": "#2f6f8f", "learned": "#d98a2b"}


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_comparison(rows: list[dict], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["method"] for r in rows]
    colors = [COLORS[r["kind"]] for r in rows]
    means = [r["mean_total_min"] for r in rows]
    errs = [r["stderr_min"] for r in rows]
    diffs = [r["diff_vs_even_min"] for r in rows]
    derrs = [r["diff_stderr_min"] for r in rows]
    x = np.arange(len(rows))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar(x, means, yerr=errs, color=colors, capsize=4)
    lo = min(m - e for m, e in zip(means, errs))
    hi = max(m + e for m, e in zip(means, errs))
    a1.set_ylim(lo - 1.0, hi + 0.8)
    a1.set_ylabel("Mean total time (min), axis truncated")
    a1.set_title("Total race time")
    a2.bar(x, diffs, yerr=derrs, color=colors, capsize=4)
    a2.axhline(0, color="black", linewidth=0.8)
    a2.set_ylabel("Difference from even pacing (min)\nnegative = faster")
    a2.set_title("Paired difference vs even pacing")
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Error bars: standard error (episodes for fixed policies, training seeds for Q-learning)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(log_path: str, path: str, refs: dict[str, float]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: dict[int, dict[int, float]] = {}
    with open(log_path) as f:
        for row in csv.DictReader(f):
            data.setdefault(int(row["episode"]), {})[int(row["seed"])] = float(row["eval_mean_time"])
    eps = sorted(data)
    mean = np.array([np.mean(list(data[e].values())) for e in eps])
    se = np.array([stderr(list(data[e].values())) for e in eps])
    n_seeds = len({s for d in data.values() for s in d})

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(eps, mean, color=COLORS["learned"], label=f"Q-learning ({n_seeds} seeds)")
    if n_seeds > 1:
        ax.fill_between(eps, mean - se, mean + se, color=COLORS["learned"], alpha=0.25)
    for label, val in refs.items():
        ax.axhline(val, linestyle="--", linewidth=1, color=COLORS["deterministic"] if "vi" in label else "#555")
        ax.text(eps[-1], val, f" {label}", va="bottom", ha="right", fontsize=8)
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Mean evaluation time (min)")
    ax.set_title("Q-learning learning curve (band = standard error across seeds)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def typical_race(policy: Policy) -> list[tuple[str, int, float]]:
    """Noise-free race: (station, run effort, share to runner) per leg."""
    s = E.fresh_state()
    out = []
    for leg in range(E.N_LEGS):
        a = int(policy(E.state_index(s)))
        effort, w = E.ACTIONS[a]
        out.append((E.LEG_TABLE[leg].station, effort, w))
        s = E.transition(s, a, 0.0).next_state
    return out


def plot_policy_race(policy: Policy, path: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    race = typical_race(policy)
    names = [r[0] for r in race]
    x = np.arange(len(race))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a1.step(x, [r[1] for r in race], where="mid", color=COLORS["deterministic"], marker="o")
    a1.set_yticks([-1, 0, 1])
    a1.set_yticklabels(["easy", "even", "hard"])
    a1.set_ylabel("Run effort")
    a2.step(x, [r[2] for r in race], where="mid", color=COLORS["deterministic"], marker="o")
    a2.set_yticks(list(E.SPLITS))
    a2.set_ylabel("Station share to runner")
    a2.set_xticks(x)
    a2.set_xticklabels(names, rotation=30, ha="right")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    a1.set_title(title + " (noise-free race)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- Main -------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    p.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    p.add_argument("--vi", help="VI policy/table .npy")
    p.add_argument("--q-dir", help="folder of seed_<k>.npy Q-tables")
    p.add_argument("--q-log", help="Q-learning log CSV (seed,episode,eval_mean_time)")
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    os.makedirs(args.out, exist_ok=True)

    evals = {name: evaluate_policy(pol, seeds) for name, pol in BASELINES.items()}
    even = evals["even_pacing"]

    # Sanity: if even pacing has moved off ~72 min, the env changed.
    lo, hi = EVEN_MEAN_RANGE_MIN
    if not lo <= even.totals.mean() <= hi:
        print(f"SANITY FAIL: even pacing mean {even.totals.mean():.2f} min, expected {lo}-{hi}. "
              "The env or athlete model has changed.", file=sys.stderr)
        return 1

    rows = [summarize_single(n, "baseline", ev, even) for n, ev in evals.items()]

    vi_policy = None
    if args.vi:
        vi_policy = load_table_policy(args.vi)
        rows.append(summarize_single("value_iteration", "deterministic",
                                     evaluate_policy(vi_policy, seeds), even))

    if args.q_dir:
        files = sorted(glob.glob(os.path.join(args.q_dir, "seed_*.npy")))
        if not files:
            print(f"no seed_*.npy files in {args.q_dir}", file=sys.stderr)
            return 1
        train_seeds = [int(re.search(r"seed_(\d+)", f).group(1)) for f in files]
        evs = [evaluate_policy(load_table_policy(f), seeds) for f in files]
        rows.append(summarize_learned("q_learning", train_seeds, evs, even))

    write_csv(rows, os.path.join(args.out, "policy_results.csv"))
    plot_comparison(rows, os.path.join(args.out, "comparison.png"))
    if args.q_log:
        refs = {"even pacing": even.totals.mean()}
        for r in rows:
            if r["method"] == "value_iteration":
                refs["vi"] = r["mean_total_min"]
        plot_learning_curve(args.q_log, os.path.join(args.out, "q_learning_curve.png"), refs)
    if vi_policy:
        plot_policy_race(vi_policy, os.path.join(args.out, "vi_policy_race.png"), "Value iteration policy")

    print(f"eval seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} episodes per policy, same seeds for all)")
    print(f"{'method':18s} {'mean':>7s} {'±SE':>6s} {'blowups':>8s} {'vs even':>8s} {'±SE':>6s}  train seeds / error over")
    for r in rows:
        print(f"{r['method']:18s} {r['mean_total_min']:7.2f} {r['stderr_min']:6.2f} "
              f"{r['mean_blowup_legs']:8.2f} {r['diff_vs_even_min']:+8.2f} {r['diff_stderr_min']:6.2f}  "
              f"{r['n_training_seeds'] or '-'} / {r['stderr_over']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
