"""Tabular Q-learning for the Hyrox pacing env."""


from __future__ import annotations

import numpy as np

import hyrox_env as E
from evaluate import evaluate_policy

GAMMA = 1.0
EPS_START, EPS_END, EXPLORE_FRAC = 1.0, 0.05, 0.5
ALPHA_FLOOR = 0.02  # constant floor of the count-based rate; picked from 23 configs on tuning seeds 100-104
ALPHA_START, ALPHA_END = ALPHA_FLOOR, ALPHA_FLOOR  # annealing the floor to ~0 did not help
TRAIN_SEED_BASE = 1_000_000
CURVE_EVAL_SEEDS = list(range(20_000, 20_200))


def table_policy(Q: np.ndarray):
    return lambda s: int(np.argmax(Q[s]))


def train_q_learning(
    seed: int,
    n_episodes: int,
    eval_every: int = 1000,
    eval_seeds: list[int] = CURVE_EVAL_SEEDS,
    alpha_start: float = ALPHA_START,
    alpha_end: float = ALPHA_END,
    eps_start: float = EPS_START,
    eps_end: float = EPS_END,
    explore_frac: float = EXPLORE_FRAC,
    count_based: bool = True,
):
    """Train one Q-table. Returns (Q, log) with log = [(episodes_done, eval_mean_min), ...]."""
    env = E.HyroxEnv()
    rng = np.random.default_rng(seed)
    Q = np.zeros((E.N_STATES, E.N_ACTIONS))
    visits = np.zeros((E.N_STATES, E.N_ACTIONS))
    explore_eps = max(1, int(explore_frac * n_episodes))
    best_eval = float(evaluate_policy(table_policy(Q), eval_seeds).totals.mean())
    best_Q = Q.copy()
    best_episode = 0

    log = [(0, best_eval)]

    for ep in range(n_episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / explore_eps)
        alpha = alpha_start + (alpha_end - alpha_start) * ep / max(1, n_episodes - 1)
        s = env.reset(TRAIN_SEED_BASE + TRAIN_SEED_BASE * seed + ep)
        done = False
        while not done:
            explore = rng.random() < eps
            rand_a = int(rng.integers(E.N_ACTIONS))
            a = rand_a if explore else int(np.argmax(Q[s]))
            s2, r, done, _ = env.step(a)
            target = r if done else r + GAMMA * Q[s2].max()
            visits[s, a] += 1
            step_size = max(alpha, 1.0 / visits[s, a]) if count_based else alpha
            Q[s, a] += step_size * (target - Q[s, a])
            s = s2
        done_eps = ep + 1
        if done_eps % eval_every == 0 or done_eps == n_episodes:
            eval_mean = float(
                evaluate_policy(table_policy(Q), eval_seeds).totals.mean()
            )

            log.append((done_eps, eval_mean))

            if eval_mean < best_eval:
                best_eval = eval_mean
                best_Q = Q.copy()
                best_episode = done_eps
    return best_Q, log, best_episode, best_eval

if __name__ == "__main__":
    import os
    import csv

    os.makedirs("results/q_learning", exist_ok=True)

    Q, log, best_episode, best_eval = train_q_learning(
        seed=1,
        n_episodes=10000
    )

    np.save("results/q_learning/seed_1.npy", Q)

    with open("results/q_learning/q_learning_log.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "episode", "eval_mean_time"])

        for episode, eval_mean_time in log:
            writer.writerow([1, episode, eval_mean_time])

    print("Training complete!")
    print("Q-table shape:", Q.shape)
    print("Evaluation results:", log[-1])
    print("Best episode:", best_episode)
    print("Best evaluation time:", best_eval)