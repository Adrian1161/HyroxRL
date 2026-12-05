from collections import Counter
from evaluate import evaluate_policy, typical_race, E
from heuristic import heuristic

ev = evaluate_policy(heuristic, list(range(10000, 10200)), record_actions=True)

effort = Counter(E.ACTIONS[a][0] for acts in ev.actions for a in acts)
split = Counter(E.ACTIONS[a][1] for acts in ev.actions for a in acts)
print("effort counts (-1 easy, 0 even, +1 hard):", dict(effort))
print("split counts (runner share):", dict(split))

print("\nnoise-free race (station, effort, runner share):")
for leg in typical_race(heuristic):
    print(leg)
