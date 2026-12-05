import numpy as np
import os
import hyrox_env as E

def expected_cost(state, action, values):
    total = 0.0

    for z, probability in E.NOISE_POINTS:
        result = E.transition(state, action, z)
        next_index = E.state_index(result.next_state)

        total += probability * (
            result.leg_time + values[next_index]
        )

    return total

def value_iteration():
    values = np.zeros(E.N_STATES)
    policy = np.zeros(E.N_STATES, dtype=int)

    for leg in reversed(range(E.N_LEGS)):
        for state_index in range(leg * E.N_BINS ** 4,
                                 (leg + 1) * E.N_BINS ** 4):
            state = E.index_to_state(state_index)

            action_costs = []

            for action in range(E.N_ACTIONS):
                cost = expected_cost(state, action, values)
                action_costs.append(cost)

            best_action = int(np.argmin(action_costs))

            policy[state_index] = best_action
            values[state_index] = action_costs[best_action]

    return values, policy

if __name__ == "__main__":
    values, policy = value_iteration()
    os.makedirs("results", exist_ok=True)
    np.save("results/vi_policy.npy", policy)

    print("value iteration is complete")
    print(f"Policy shape: {policy.shape}")
    print(f"Initial expected race time: {values[E.state_index(E.fresh_state())]:.2f} minutes")
