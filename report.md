# SC4003 CE/CZ4046 Intelligent Agents

## Assignment 1 Report: Agent Decision Making

This report presents a solution to the grid-world Markov Decision Process (MDP) in Assignment 1 using value iteration and policy iteration with discount factor `gamma = 0.99`. The implementation is contained in `mdp.py`, which models the stochastic grid world, solves both algorithms, records utility convergence histories, and generates the policy and convergence figures included in this report.

## Problem Setup

The environment is a grid-world MDP with four actions: `UP`, `DOWN`, `LEFT`, and `RIGHT`. The transition model is stochastic. The intended move occurs with probability `0.8`, while each perpendicular move occurs with probability `0.1`. If an action would move the agent into a wall or outside the grid, the agent remains in the same state.

The reward function is:

- White cell: `-0.05`
- Green cell: `+1`
- Brown cell: `-1`
- Wall: impassable

There are no terminal states, so the process continues indefinitely. Because of the infinite horizon and high discount factor, state utilities can be much larger than the immediate rewards shown on the map.

The main implementation components in `mdp.py` are:

- `GridWorldMDP`: stores the grid, rewards, state list, and transition model.
- `value_iteration()`: applies Bellman optimality updates until convergence and stores utility history for plotting.
- `policy_iteration()`: alternates policy improvement with exact policy evaluation.
- `policy_evaluation()`: solves the Bellman linear system `(I - gamma * P_pi) U = R` exactly for the current policy.
- Plotting helpers: generate utility-convergence and policy-visualization PNG files.
- `create_part1_maze()` and `create_part2_maze()`: define the fixed assignment maze and the custom maze.
- `generate_scalability_maze()`: generates larger and increasingly complex mazes for the Part 2 scalability study.

## Part 1: Given 6x6 Maze

The corrected Part 1 maze used in the code matches the assignment figure. There are `31` non-wall states.

### Value Iteration

Value iteration repeatedly applies the Bellman optimality update

`U_{k+1}(s) = R(s) + gamma * max_a sum_{s'} P(s'|s,a) U_k(s')`

until the maximum change in utility is below the convergence threshold. On the Part 1 maze, value iteration converged after `1833` iterations.

![Part 1 Value Iteration Policy](part1_vi_policy.png)

*Figure 1. Optimal policy for Part 1 using value iteration.*

![Part 1 Value Iteration Convergence](part1_vi_convergence.png)

*Figure 2. Utility estimates versus iteration count for selected states using value iteration.*

#### Part 1 Utilities from Value Iteration

| Row | Col 0 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 100.0000 | Wall | 95.0195 | 93.8378 | 92.6054 | 93.2838 |
| 1 | 98.3806 | 95.8677 | 94.5165 | 94.3673 | Wall | 90.8738 |
| 2 | 96.9220 | 95.5490 | 93.2561 | 93.1341 | 93.0594 | 91.7412 |
| 3 | 95.5140 | 94.4022 | 93.1730 | 91.0707 | 91.7607 | 91.8350 |
| 4 | 94.2607 | Wall | Wall | Wall | 89.4942 | 90.5031 |
| 5 | 92.8724 | 91.6520 | 90.4469 | 89.2568 | 88.4989 | 89.2229 |

#### Part 1 Optimal Policy from Value Iteration

| Row | Col 0 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | UP | Wall | LEFT | LEFT | LEFT | UP |
| 1 | UP | LEFT | LEFT | LEFT | Wall | UP |
| 2 | UP | LEFT | LEFT | UP | LEFT | LEFT |
| 3 | UP | LEFT | LEFT | UP | UP | UP |
| 4 | UP | Wall | Wall | Wall | UP | UP |
| 5 | UP | LEFT | LEFT | LEFT | UP | UP |

### Policy Iteration

Policy iteration starts with an initial policy, evaluates the current policy, then improves it greedily until the policy no longer changes. In this implementation, policy evaluation is exact rather than approximate: for a fixed policy `pi`, the utilities are obtained by solving the Bellman linear system `(I - gamma * P_pi) U = R`. On the Part 1 maze, policy iteration converged after `5` outer iterations.

![Part 1 Policy Iteration Policy](part1_pi_policy.png)

*Figure 3. Optimal policy for Part 1 using policy iteration.*

![Part 1 Policy Iteration Convergence](part1_pi_convergence.png)

*Figure 4. Utility estimates versus iteration count for selected states using policy iteration.*

#### Part 1 Utilities from Policy Iteration

| Row | Col 0 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 100.0000 | Wall | 95.0196 | 93.8378 | 92.6054 | 93.2838 |
| 1 | 98.3806 | 95.8677 | 94.5165 | 94.3673 | Wall | 90.8738 |
| 2 | 96.9220 | 95.5490 | 93.2561 | 93.1341 | 93.0594 | 91.7412 |
| 3 | 95.5140 | 94.4022 | 93.1730 | 91.0707 | 91.7607 | 91.8350 |
| 4 | 94.2607 | Wall | Wall | Wall | 89.4942 | 90.5031 |
| 5 | 92.8724 | 91.6520 | 90.4469 | 89.2568 | 88.4989 | 89.2229 |

#### Part 1 Optimal Policy from Policy Iteration

| Row | Col 0 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | UP | Wall | LEFT | LEFT | LEFT | UP |
| 1 | UP | LEFT | LEFT | LEFT | Wall | UP |
| 2 | UP | LEFT | LEFT | UP | LEFT | LEFT |
| 3 | UP | LEFT | LEFT | UP | UP | UP |
| 4 | UP | Wall | Wall | Wall | UP | UP |
| 5 | UP | LEFT | LEFT | LEFT | UP | UP |

### Part 1 Comparison

Both algorithms solved Part 1 correctly and produced the same optimal policy. Value iteration needed many utility-update sweeps because it improves utilities gradually, while policy iteration needed only a few outer iterations because each policy evaluation step solves the utilities exactly for the current policy. The maximum utility difference between the final value-iteration and policy-iteration results was only about `9.98e-07`, so the two methods are numerically consistent.

## Part 2: Custom 10x10 Maze

For Part 2, I designed a `10x10` maze that is larger and more structured than Part 1. It contains `77` non-wall states, `7` green cells, `9` brown cells, and `23` walls. The design goal was to introduce corridors, bottlenecks, reward clusters, and penalty traps so that the agent must plan over longer paths and avoid locally attractive but risky directions.

### Part 2 Results

Value iteration on the custom maze converged after `1820` iterations and took about `1.015s`. Policy iteration converged after `8` iterations and took about `0.0066s`. The two methods produced the same optimal policy, and the maximum utility difference was about `9.92e-07`.

![Part 2 Value Iteration Policy](part2_vi_policy.png)

*Figure 5. Optimal policy for the custom Part 2 maze using value iteration.*

![Part 2 Value Iteration Convergence](part2_vi_convergence.png)

*Figure 6. Utility estimates versus iteration count for selected states using value iteration on the custom maze.*

![Part 2 Policy Iteration Policy](part2_pi_policy.png)

*Figure 7. Optimal policy for the custom Part 2 maze using policy iteration.*

![Part 2 Policy Iteration Convergence](part2_pi_convergence.png)

*Figure 8. Utility estimates versus iteration count for selected states using policy iteration on the custom maze.*

### Effect of Number of States and Environment Complexity

The number of states mainly affects computational cost. As the grid becomes larger, each iteration must process more states, so the wall-clock time increases significantly. In the scalability study, value-iteration runtime increased from about `0.199s` on a `4x4` grid to about `8.611s` on a `30x30` grid.

However, the complexity of the environment affects convergence behavior in a more subtle way. To make this effect clearer, the scalability experiment uses `generate_scalability_maze()`, which increases structural complexity as the grid grows. Larger mazes are not just random larger boards; they include more wall bands, narrow gates, dead-end stubs, and brown penalty traps near bottlenecks. This makes the agent's routing problem harder because good long-term paths may require passing through narrow safe regions while avoiding misleading local rewards or penalties.

In these experiments, the number of value-iteration sweeps stayed almost constant at around `1820-1821`. This is because with `gamma = 0.99`, the stopping behavior is strongly influenced by the discount factor and convergence threshold. Even so, the runtime still rose clearly with the number of states. Policy iteration was very fast on the smaller and simpler mazes, but once the mazes became more structured and bottleneck-heavy, it became much harder to converge within the current outer-iteration cap of `500`.

### How Complex Can the Environment Be While Still Learning the Right Policy?

Empirically, with the current implementation and settings, value iteration still converged on the largest tested maze: `30x30` with `666` non-wall states, `7` wall bands, `28` trap cells, and `5` goal cells. This suggests that the implementation can still learn the correct policy even when the environment is quite large and structurally complex.

Policy iteration is more sensitive to this added complexity under the current iteration cap. In the new scaling study, it converged reliably up to the `10x10` case, but for `15x15`, `20x20`, and `30x30` it hit the cap of `500` iterations before convergence. Therefore, the practical answer is that the environment can be made very large and complex while still being solved by value iteration, but policy iteration becomes harder to use under a fixed cap once the maze contains many bottlenecks and trap regions. This is an empirical conclusion for the current implementation, not a theoretical limit of policy iteration in general.

### Scalability Experiment

![Part 2 Scalability Study](part2_scalability.png)

*Figure 9. Scalability results on increasingly large and structurally complex mazes.*

| Grid | Non-wall States | Wall Bands | Trap Cells | Goal Cells | VI Iterations / Time | PI Iterations / Time |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4x4 | 16 | 0 | 1 | 1 | 1820 / 0.199s | 5 / 0.001s |
| 6x6 | 29 | 1 | 2 | 2 | 1820 / 0.361s | 6 / 0.003s |
| 8x8 | 55 | 1 | 2 | 2 | 1820 / 0.691s | 9 / 0.007s |
| 10x10 | 80 | 2 | 8 | 4 | 1820 / 1.010s | 10 / 0.011s |
| 15x15 | 177 | 3 | 12 | 5 | 1821 / 2.248s | 500 / 1.087s |
| 20x20 | 313 | 4 | 16 | 5 | 1821 / 3.997s | 500 / 2.481s |
| 30x30 | 666 | 7 | 28 | 5 | 1821 / 8.611s | 500 / 7.690s |

The table shows two clear trends. First, larger numbers of states increase runtime for both methods. Second, added maze structure makes policy iteration harder to converge than the smaller, simpler cases. This supports the conclusion that both state count and environment complexity matter, but in different ways: size mostly increases computation cost, while structural complexity makes the policy-search problem itself harder.

## Conclusion

This assignment was solved successfully using both value iteration and policy iteration. For Part 1, both methods produced the same optimal policy and essentially identical utilities on the corrected `6x6` assignment maze. Policy iteration required far fewer outer iterations, while value iteration required many more utility-update sweeps.

For Part 2, the custom `10x10` maze demonstrated that a larger and more structured environment can still be solved accurately by both algorithms. The scalability study further showed that increasing the number of states raises runtime, while increasing structural complexity through bottlenecks and traps makes convergence harder, especially for policy iteration under a fixed iteration cap. Overall, value iteration was the more robust method on very large and highly structured mazes in the current implementation.
