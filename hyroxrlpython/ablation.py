from evaluate import evaluate_policy, even_pacing, E
from heuristic import make_heuristic

seeds = list(range(10000, 11000))
even = evaluate_policy(even_pacing, seeds).totals

variants = {
    "effort only (split always 0.5)": make_heuristic(margin=10),
    "split only (never hard/easy)": make_heuristic(high=10, low=-1),
    "full heuristic": make_heuristic(),
}
for name, pol in variants.items():
    t = evaluate_policy(pol, seeds).totals
    print(f"{name:34s} {t.mean():.2f}  vs even {(t - even).mean():+.2f}")
