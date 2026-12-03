# HyroxRL
### Reinforcement learning for HYROX Pacing Optimization

## Project Overview
HyroxRL is a reinforcement learning project that learns how two athletes can optimize their pacing and distruibute the workload for a HYROX Doubles race.

## HYROX Challenge
HYROX Doubles requires two athletes to complete eight 1 km runs and eight separate workout challenges. Athletes complete the running segments together, while the 8 workouts can be divided between both athletes. 
The question we have is how should we distribute the workload across the two athletes during the event. Currently a popular strategy is to start off with an even pacing so that athletes do not overwork themselves early and then stall out towards the end. We also have a Heuristic pacing where the athlete adjust their effort based on their condition. We want to take strategies such as the one just mentioned and compare it with other methods to determine what course of actions are the most effect at getting a better time.

## HYROX Race Structure
A HYROX race consists of eight 1 km runs followed by a workout station:
1. SkiErg
2. Sled Push
3. Sled Pull
4. Burpee Broad Jumps
5. Rowing
6. Farmers Carry
7. Sandbag Lunges
8. Wall Balls

In doubles partners Run together and can split up the workout station as they see fit.

## Objectives
1. Develop HYROX Doubles environment
2. Cardiovascular and Muscular fatigue models
3. Investigate different workload splits and running effort.
4. Compare different reinforcement learning algorithms against baseline strategies.
5. Evaluate HYROX performances.

## Algorithms
1. Value Iteration:
    - Calculates optimal reference strategy using a discretized race simulator.
2. DQN (Deep Q-Network):
    - Approximates action value functions with a neural network and stabilizes training with experience replay.
3. DDPG(Deep Deterministic Policy Gradient):
    - Uses actor-critic functions to learn continuous actions.

## Data
Race split data will be be investigated using Pyrox and public HYROX results. 

## Team Members
- Cameron Williams
- Adrian Estrada Jr
