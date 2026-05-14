"""
SC4003 CE/CZ4046 Intelligent Agents - Assignment 1: Agent Decision Making
==========================================================================
This program implements Value Iteration and Policy Iteration for a grid-world MDP.

Part 1: Solves the given 6x6 maze environment.
Part 2: Solves a more complex custom maze environment.

Transition model: 0.8 intended direction, 0.1 each perpendicular direction.
If hitting a wall, agent stays in place.
Rewards: white = -0.05, green = +1, brown = -1.
No terminal states. Discount factor = 0.99.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import copy
import time

# =============================================================================
# MAZE DEFINITIONS
# =============================================================================

# Cell types
WHITE = 'white'   # reward = -0.05
GREEN = 'green'   # reward = +1
BROWN = 'brown'   # reward = -1
WALL  = 'wall'    # impassable

# Actions: UP=0, DOWN=1, LEFT=2, RIGHT=3
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = {UP: 'UP', DOWN: 'DOWN', LEFT: 'LEFT', RIGHT: 'RIGHT'}
ACTION_ARROWS = {UP: '↑', DOWN: '↓', LEFT: '←', RIGHT: '→'}

# Transition probabilities
P_INTENDED = 0.8
P_PERPENDICULAR = 0.1

# Movement deltas: (row_delta, col_delta) for each action
MOVE_DELTA = {
    UP:    (-1, 0),
    DOWN:  ( 1, 0),
    LEFT:  ( 0,-1),
    RIGHT: ( 0, 1),
}

# Perpendicular actions for each action
PERPENDICULAR = {
    UP:    [LEFT, RIGHT],
    DOWN:  [LEFT, RIGHT],
    LEFT:  [UP, DOWN],
    RIGHT: [UP, DOWN],
}


def get_reward(cell_type):
    """Return the reward for a given cell type."""
    if cell_type == GREEN:
        return 1.0
    elif cell_type == BROWN:
        return -1.0
    elif cell_type == WHITE:
        return -0.05
    else:
        return 0.0  # wall (should not be called)


class GridWorldMDP:
    """
    Grid World Markov Decision Process.
    
    Attributes:
        rows, cols: dimensions of the grid
        grid: 2D array of cell types
        gamma: discount factor
        states: list of (row, col) non-wall states
        rewards: dict mapping state -> reward
    """
    
    def __init__(self, grid, gamma=0.99):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])
        self.gamma = gamma
        self.actions = [UP, DOWN, LEFT, RIGHT]
        
        # Identify non-wall states and their rewards
        self.states = []
        self.rewards = {}
        for r in range(self.rows):
            for c in range(self.cols):
                if grid[r][c] != WALL:
                    self.states.append((r, c))
                    self.rewards[(r, c)] = get_reward(grid[r][c])
        
        self.num_states = len(self.states)
        # Map state to index for matrix operations
        self.state_index = {s: i for i, s in enumerate(self.states)}
    
    def is_wall(self, r, c):
        """Check if a position is a wall or out of bounds."""
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return True
        return self.grid[r][c] == WALL
    
    def get_next_state(self, state, action):
        """Get the next state given current state and action (deterministic)."""
        r, c = state
        dr, dc = MOVE_DELTA[action]
        nr, nc = r + dr, c + dc
        if self.is_wall(nr, nc):
            return state  # bounce back
        return (nr, nc)
    
    def get_transition_probs(self, state, action):
        """
        Return a list of (next_state, probability) for given state and action.
        Accounts for stochastic transitions: 0.8 intended, 0.1 each perpendicular.
        """
        transitions = {}
        
        # Intended direction
        s_intended = self.get_next_state(state, action)
        transitions[s_intended] = transitions.get(s_intended, 0.0) + P_INTENDED
        
        # Perpendicular directions
        for perp_action in PERPENDICULAR[action]:
            s_perp = self.get_next_state(state, perp_action)
            transitions[s_perp] = transitions.get(s_perp, 0.0) + P_PERPENDICULAR
        
        return list(transitions.items())
    
    def expected_utility(self, state, action, utilities):
        """Compute expected utility of taking action in state given current utilities."""
        eu = 0.0
        for next_state, prob in self.get_transition_probs(state, action):
            eu += prob * utilities[next_state]
        return eu


# =============================================================================
# VALUE ITERATION
# =============================================================================

def value_iteration(mdp, epsilon=1e-6, max_iterations=2000):
    """
    Value Iteration algorithm.
    
    Returns:
        utilities: dict mapping state -> utility
        policy: dict mapping state -> best action
        utility_history: dict mapping state -> list of utility estimates per iteration
        num_iterations: number of iterations until convergence
    """
    # Initialize utilities to 0
    utilities = {s: 0.0 for s in mdp.states}
    utility_history = {s: [0.0] for s in mdp.states}
    
    for iteration in range(1, max_iterations + 1):
        new_utilities = {}
        delta = 0.0
        
        for s in mdp.states:
            # Bellman update: U(s) = R(s) + gamma * max_a sum_{s'} P(s'|s,a) * U(s')
            max_eu = max(mdp.expected_utility(s, a, utilities) for a in mdp.actions)
            new_utilities[s] = mdp.rewards[s] + mdp.gamma * max_eu
            delta = max(delta, abs(new_utilities[s] - utilities[s]))
        
        utilities = new_utilities
        
        # Record history
        for s in mdp.states:
            utility_history[s].append(utilities[s])
        
        # Convergence check: delta < epsilon * (1 - gamma) / gamma
        if delta < epsilon * (1 - mdp.gamma) / mdp.gamma:
            print(f"  Value Iteration converged after {iteration} iterations (delta={delta:.2e})")
            break
    else:
        print(f"  Value Iteration reached max iterations ({max_iterations})")
    
    # Extract optimal policy
    policy = {}
    for s in mdp.states:
        best_action = max(mdp.actions, key=lambda a: mdp.expected_utility(s, a, utilities))
        policy[s] = best_action
    
    return utilities, policy, utility_history, iteration


# =============================================================================
# POLICY ITERATION
# =============================================================================

def policy_evaluation(mdp, policy, utilities, num_eval_iterations=100, epsilon=1e-6):
    """
    Evaluate a policy exactly by solving the Bellman linear system.

    The extra parameters are kept for signature compatibility with the
    iterative version used earlier.
    """
    num_states = mdp.num_states
    transition_matrix = np.zeros((num_states, num_states), dtype=float)
    reward_vector = np.zeros(num_states, dtype=float)

    for state in mdp.states:
        state_idx = mdp.state_index[state]
        reward_vector[state_idx] = mdp.rewards[state]

        for next_state, prob in mdp.get_transition_probs(state, policy[state]):
            next_idx = mdp.state_index[next_state]
            transition_matrix[state_idx, next_idx] += prob

    system_matrix = np.eye(num_states, dtype=float) - mdp.gamma * transition_matrix
    solved_utilities = np.linalg.solve(system_matrix, reward_vector)

    return {state: float(solved_utilities[mdp.state_index[state]]) for state in mdp.states}


def policy_iteration(mdp, max_iterations=1000):
    """
    Policy Iteration algorithm.
    
    Returns:
        utilities: dict mapping state -> utility
        policy: dict mapping state -> best action
        utility_history: dict mapping state -> list of utility estimates per iteration
        num_iterations: number of iterations until convergence
    """
    # Initialize with random policy (UP for all states)
    policy = {s: UP for s in mdp.states}
    utilities = {s: 0.0 for s in mdp.states}
    utility_history = {s: [0.0] for s in mdp.states}
    
    for iteration in range(1, max_iterations + 1):
        # Policy Evaluation
        utilities = policy_evaluation(mdp, policy, utilities)
        
        # Record history
        for s in mdp.states:
            utility_history[s].append(utilities[s])
        
        # Policy Improvement
        unchanged = True
        for s in mdp.states:
            best_action = max(mdp.actions, key=lambda a: mdp.expected_utility(s, a, utilities))
            if best_action != policy[s]:
                policy[s] = best_action
                unchanged = False
        
        if unchanged:
            print(f"  Policy Iteration converged after {iteration} iterations")
            break
    else:
        print(f"  Policy Iteration reached max iterations ({max_iterations})")
    
    return utilities, policy, utility_history, iteration


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def print_utilities(mdp, utilities, title="Utilities"):
    """Print a formatted grid of utilities."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    for r in range(mdp.rows):
        row_str = ""
        for c in range(mdp.cols):
            if mdp.grid[r][c] == WALL:
                row_str += "  WALL  "
            else:
                row_str += f" {utilities[(r,c)]:+7.4f}"
        print(row_str)
    print()


def print_policy(mdp, policy, title="Optimal Policy"):
    """Print a formatted grid of the policy."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    for r in range(mdp.rows):
        row_str = ""
        for c in range(mdp.cols):
            if mdp.grid[r][c] == WALL:
                row_str += " WALL "
            else:
                row_str += f"  {ACTION_ARROWS[policy[(r,c)]]}   "
        print(row_str)
    print()


def plot_utility_convergence(mdp, utility_history, title, filename, selected_states=None):
    """
    Plot utility estimates vs. number of iterations (like Figure 17.5a).
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    if selected_states is None:
        selected_states = mdp.states
    
    for s in selected_states:
        label = f"({s[0]},{s[1]})"
        ax.plot(utility_history[s], label=label, linewidth=1.5)
    
    ax.set_xlabel("Number of Iterations", fontsize=13)
    ax.set_ylabel("Utility Estimates", fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='best', fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved plot: {filename}")


def plot_policy_grid(mdp, policy, utilities, title, filename):
    """
    Plot the optimal policy as arrows on the grid with color-coded cells.
    """
    fig, ax = plt.subplots(figsize=(max(mdp.cols * 1.2, 6), max(mdp.rows * 1.2, 6)))
    
    # Color map for cell types
    color_map = {
        WHITE: '#FFFFFF',
        GREEN: '#90EE90',
        BROWN: '#D2691E',
        WALL:  '#808080',
    }
    
    # Draw grid cells
    for r in range(mdp.rows):
        for c in range(mdp.cols):
            cell_type = mdp.grid[r][c]
            color = color_map[cell_type]
            rect = plt.Rectangle((c, mdp.rows - 1 - r), 1, 1, 
                                  facecolor=color, edgecolor='black', linewidth=1.5)
            ax.add_patch(rect)
            
            if cell_type == WALL:
                ax.text(c + 0.5, mdp.rows - 1 - r + 0.5, 'WALL',
                       ha='center', va='center', fontsize=8, fontweight='bold', color='white')
            else:
                # Draw arrow for policy
                arrow_dx = {UP: 0, DOWN: 0, LEFT: -0.3, RIGHT: 0.3}
                arrow_dy = {UP: 0.3, DOWN: -0.3, LEFT: 0, RIGHT: 0}
                a = policy[(r, c)]
                cx, cy = c + 0.5, mdp.rows - 1 - r + 0.55
                ax.annotate('', xy=(cx + arrow_dx[a], cy + arrow_dy[a]),
                           xytext=(cx - arrow_dx[a], cy - arrow_dy[a]),
                           arrowprops=dict(arrowstyle='->', color='black', lw=2))
                
                # Show utility value
                ax.text(c + 0.5, mdp.rows - 1 - r + 0.15, f'{utilities[(r,c)]:.3f}',
                       ha='center', va='center', fontsize=7, color='blue')
                
                # Show reward
                reward = mdp.rewards[(r, c)]
                ax.text(c + 0.5, mdp.rows - 1 - r + 0.9, f'R={reward:+.2f}',
                       ha='center', va='center', fontsize=6, color='darkred')
    
    ax.set_xlim(0, mdp.cols)
    ax.set_ylim(0, mdp.rows)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add row/col labels
    for c in range(mdp.cols):
        ax.text(c + 0.5, -0.3, str(c), ha='center', fontsize=10)
    for r in range(mdp.rows):
        ax.text(-0.3, mdp.rows - 1 - r + 0.5, str(r), ha='center', fontsize=10)
    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Row", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#90EE90', edgecolor='black', label='Green (+1)'),
        mpatches.Patch(facecolor='#D2691E', edgecolor='black', label='Brown (-1)'),
        mpatches.Patch(facecolor='#FFFFFF', edgecolor='black', label='White (-0.05)'),
        mpatches.Patch(facecolor='#808080', edgecolor='black', label='Wall'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=9)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved plot: {filename}")


# =============================================================================
# PART 1: GIVEN MAZE ENVIRONMENT (6x6)
# =============================================================================

def create_part1_maze():
    """
    Create the 6x6 maze from the assignment.
    
    Grid layout (row, col) with row 0 at top:
    Row 0: +1   | Wall | +1   | white| white| +1
    Row 1: white| -1   | white| +1   | Wall | -1
    Row 2: white| white| -1   | white| +1   | white
    Row 3: white| white| Start| -1   | white| +1
    Row 4: white| Wall | Wall | Wall | -1   | white
    Row 5: white| white| white| white| white| white
    """
    grid = [
        [GREEN, WALL,  GREEN, WHITE, WHITE, GREEN],  # Row 0
        [WHITE, BROWN, WHITE, GREEN, WALL,  BROWN],  # Row 1
        [WHITE, WHITE, BROWN, WHITE, GREEN, WHITE],  # Row 2
        [WHITE, WHITE, WHITE, BROWN, WHITE, GREEN],  # Row 3 (Start at (3,2))
        [WHITE, WALL,  WALL,  WALL,  BROWN, WHITE],  # Row 4
        [WHITE, WHITE, WHITE, WHITE, WHITE, WHITE],  # Row 5
    ]
    return grid


def run_part1():
    """Run both Value Iteration and Policy Iteration on the Part 1 maze."""
    print("=" * 70)
    print("  PART 1: Given 6x6 Maze Environment")
    print("=" * 70)
    
    grid = create_part1_maze()
    mdp = GridWorldMDP(grid, gamma=0.99)
    
    print(f"\n  Grid size: {mdp.rows}x{mdp.cols}")
    print(f"  Number of non-wall states: {mdp.num_states}")
    print(f"  Discount factor: {mdp.gamma}")
    
    # --- Value Iteration ---
    print("\n--- Value Iteration ---")
    start_time = time.time()
    vi_utilities, vi_policy, vi_history, vi_iters = value_iteration(mdp, max_iterations=2000)
    vi_time = time.time() - start_time
    print(f"  Time: {vi_time:.4f}s")
    
    print_utilities(mdp, vi_utilities, "Value Iteration - Utilities")
    print_policy(mdp, vi_policy, "Value Iteration - Optimal Policy")
    
    # Select representative states to plot
    selected_vi = [(0,0), (0,2), (0,5), (1,3), (2,4), (3,5),  # green states
                   (1,1), (1,5), (2,2), (3,3), (4,4),          # brown states
                   (3,2), (5,0), (5,5)]                         # white states
    # Filter to valid states
    selected_vi = [s for s in selected_vi if s in mdp.state_index]
    
    plot_utility_convergence(mdp, vi_history, 
                            "Part 1 - Value Iteration: Utility Estimates vs Iterations",
                            "part1_vi_convergence.png",
                            selected_states=selected_vi)
    
    plot_policy_grid(mdp, vi_policy, vi_utilities,
                     "Part 1 - Value Iteration: Optimal Policy",
                     "part1_vi_policy.png")
    
    # --- Policy Iteration ---
    print("\n--- Policy Iteration ---")
    start_time = time.time()
    pi_utilities, pi_policy, pi_history, pi_iters = policy_iteration(mdp)
    pi_time = time.time() - start_time
    print(f"  Time: {pi_time:.4f}s")
    
    print_utilities(mdp, pi_utilities, "Policy Iteration - Utilities")
    print_policy(mdp, pi_policy, "Policy Iteration - Optimal Policy")
    
    plot_utility_convergence(mdp, pi_history,
                            "Part 1 - Policy Iteration: Utility Estimates vs Iterations",
                            "part1_pi_convergence.png",
                            selected_states=selected_vi)
    
    plot_policy_grid(mdp, pi_policy, pi_utilities,
                     "Part 1 - Policy Iteration: Optimal Policy",
                     "part1_pi_policy.png")
    
    # Compare policies
    print("\n--- Comparison ---")
    policy_match = all(vi_policy[s] == pi_policy[s] for s in mdp.states)
    print(f"  Policies match: {policy_match}")
    
    max_util_diff = max(abs(vi_utilities[s] - pi_utilities[s]) for s in mdp.states)
    print(f"  Max utility difference: {max_util_diff:.2e}")
    print(f"  VI iterations: {vi_iters}, PI iterations: {pi_iters}")
    print(f"  VI time: {vi_time:.4f}s, PI time: {pi_time:.4f}s")
    
    return mdp, vi_utilities, vi_policy, pi_utilities, pi_policy


# =============================================================================
# PART 2: CUSTOM COMPLEX MAZE ENVIRONMENT (10x10)
# =============================================================================

def create_part2_maze():
    """
    Create a more complex 10x10 maze environment for Part 2.
    
    Features:
    - Larger grid (10x10 = 100 cells)
    - Multiple reward clusters
    - More walls creating corridors and bottlenecks
    - More brown (-1) penalty states creating obstacles
    - Tests how complexity affects convergence
    """
    W = WALL
    G = GREEN
    B = BROWN
    E = WHITE  # empty/white
    
    grid = [
        # 0    1    2    3    4    5    6    7    8    9
        [ E,   E,   E,   W,   G,   E,   W,   E,   E,   G],  # Row 0
        [ E,   W,   B,   W,   E,   E,   W,   B,   E,   E],  # Row 1
        [ E,   W,   E,   E,   E,   B,   E,   E,   W,   E],  # Row 2
        [ E,   E,   E,   W,   W,   E,   E,   G,   W,   E],  # Row 3
        [ W,   B,   E,   E,   B,   E,   W,   E,   E,   E],  # Row 4
        [ E,   E,   W,   E,   E,   G,   W,   E,   B,   E],  # Row 5
        [ E,   G,   W,   E,   W,   E,   E,   E,   E,   W],  # Row 6
        [ E,   E,   E,   B,   W,   E,   B,   E,   G,   W],  # Row 7
        [ W,   E,   E,   E,   E,   E,   E,   W,   E,   E],  # Row 8
        [ E,   E,   B,   E,   W,   G,   E,   W,   E,   E],  # Row 9
    ]
    return grid


def run_part2():
    """Run both algorithms on the Part 2 complex maze and analyze convergence."""
    print("\n" + "=" * 70)
    print("  PART 2: Custom 10x10 Complex Maze Environment")
    print("=" * 70)
    
    grid = create_part2_maze()
    mdp = GridWorldMDP(grid, gamma=0.99)
    
    print(f"\n  Grid size: {mdp.rows}x{mdp.cols}")
    print(f"  Number of non-wall states: {mdp.num_states}")
    print(f"  Discount factor: {mdp.gamma}")
    
    # Count cell types
    num_green = sum(1 for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == GREEN)
    num_brown = sum(1 for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == BROWN)
    num_wall  = sum(1 for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == WALL)
    num_white = sum(1 for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == WHITE)
    print(f"  Green(+1): {num_green}, Brown(-1): {num_brown}, White(-0.05): {num_white}, Wall: {num_wall}")
    
    # --- Value Iteration ---
    print("\n--- Value Iteration ---")
    start_time = time.time()
    vi_utilities, vi_policy, vi_history, vi_iters = value_iteration(mdp, max_iterations=2000)
    vi_time = time.time() - start_time
    print(f"  Time: {vi_time:.4f}s")
    
    print_utilities(mdp, vi_utilities, "Part 2 - Value Iteration - Utilities")
    print_policy(mdp, vi_policy, "Part 2 - Value Iteration - Optimal Policy")
    
    # Select diverse states for plotting
    green_states = [(r,c) for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == GREEN]
    brown_states = [(r,c) for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == BROWN]
    white_states = [(r,c) for r in range(mdp.rows) for c in range(mdp.cols) if grid[r][c] == WHITE]
    selected = green_states[:4] + brown_states[:3] + white_states[:5]
    
    plot_utility_convergence(mdp, vi_history,
                            "Part 2 - Value Iteration: Utility Estimates vs Iterations",
                            "part2_vi_convergence.png",
                            selected_states=selected)
    
    plot_policy_grid(mdp, vi_policy, vi_utilities,
                     "Part 2 - Value Iteration: Optimal Policy",
                     "part2_vi_policy.png")
    
    # --- Policy Iteration ---
    print("\n--- Policy Iteration ---")
    start_time = time.time()
    pi_utilities, pi_policy, pi_history, pi_iters = policy_iteration(mdp)
    pi_time = time.time() - start_time
    print(f"  Time: {pi_time:.4f}s")
    
    print_utilities(mdp, pi_utilities, "Part 2 - Policy Iteration - Utilities")
    print_policy(mdp, pi_policy, "Part 2 - Policy Iteration - Optimal Policy")
    
    plot_utility_convergence(mdp, pi_history,
                            "Part 2 - Policy Iteration: Utility Estimates vs Iterations",
                            "part2_pi_convergence.png",
                            selected_states=selected)
    
    plot_policy_grid(mdp, pi_policy, pi_utilities,
                     "Part 2 - Policy Iteration: Optimal Policy",
                     "part2_pi_policy.png")
    
    # --- Comparison ---
    print("\n--- Comparison ---")
    policy_match = all(vi_policy[s] == pi_policy[s] for s in mdp.states)
    print(f"  Policies match: {policy_match}")
    max_util_diff = max(abs(vi_utilities[s] - pi_utilities[s]) for s in mdp.states)
    print(f"  Max utility difference: {max_util_diff:.2e}")
    print(f"  VI iterations: {vi_iters}, PI iterations: {pi_iters}")
    print(f"  VI time: {vi_time:.4f}s, PI time: {pi_time:.4f}s")
    
    # --- Scalability Analysis ---
    print("\n--- Scalability / Convergence Analysis ---")
    analyze_scalability()


def analyze_scalability():
    """
    Analyze how grid size affects convergence for Part 2 discussion.
    Tests grids of increasing sizes and increasing structural complexity.
    """
    sizes = [4, 6, 8, 10, 15, 20, 30]
    vi_results = []
    pi_results = []
    
    for size in sizes:
        # Larger mazes use more bottlenecks, dead ends, and penalty traps.
        grid, maze_info = generate_scalability_maze(size, size)
        mdp = GridWorldMDP(grid, gamma=0.99)
        
        # Value Iteration
        t0 = time.time()
        _, _, _, vi_iters = value_iteration(mdp, max_iterations=2000)
        vi_time = time.time() - t0
        vi_results.append((mdp.num_states, maze_info, vi_iters, vi_time))
        
        # Policy Iteration
        t0 = time.time()
        _, _, _, pi_iters = policy_iteration(mdp, max_iterations=5000)
        pi_time = time.time() - t0
        pi_results.append((mdp.num_states, maze_info, pi_iters, pi_time))
    
    print("\n  Scalability mazes use deterministic wall bands with narrow gates,")
    print("  alternating dead-end stubs, and brown penalty traps near bottlenecks.")
    print(f"\n  {'Grid':>6} | {'States':>6} | {'Bands':>5} | {'Traps':>5} | {'Goals':>5} | {'VI Iters':>8} | {'VI Time':>8} | {'PI Iters':>8} | {'PI Time':>8}")
    print(f"  {'-'*6}-+-{'-'*6}-+-{'-'*5}-+-{'-'*5}-+-{'-'*5}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
    for i, size in enumerate(sizes):
        ns_vi, maze_info, it_vi, t_vi = vi_results[i]
        _, _, it_pi, t_pi = pi_results[i]
        print(
            f"  {size:>4}x{size:<1} | {ns_vi:>6} | {maze_info['wall_bands']:>5} |"
            f" {maze_info['trap_cells']:>5} | {maze_info['goal_cells']:>5} |"
            f" {it_vi:>8} | {t_vi:>7.3f}s | {it_pi:>8} | {t_pi:>7.3f}s"
        )
    
    # Plot scalability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    states_vi = [r[0] for r in vi_results]
    iters_vi = [r[2] for r in vi_results]
    times_vi = [r[3] for r in vi_results]
    states_pi = [r[0] for r in pi_results]
    iters_pi = [r[2] for r in pi_results]
    times_pi = [r[3] for r in pi_results]
    
    ax1.plot(states_vi, iters_vi, 'b-o', label='Value Iteration', linewidth=2)
    ax1.plot(states_pi, iters_pi, 'r-s', label='Policy Iteration', linewidth=2)
    ax1.set_xlabel("Number of States", fontsize=12)
    ax1.set_ylabel("Iterations to Converge", fontsize=12)
    ax1.set_title("Iterations vs. Number of States", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(states_vi, times_vi, 'b-o', label='Value Iteration', linewidth=2)
    ax2.plot(states_pi, times_pi, 'r-s', label='Policy Iteration', linewidth=2)
    ax2.set_xlabel("Number of States", fontsize=12)
    ax2.set_ylabel("Wall-clock Time (seconds)", fontsize=12)
    ax2.set_title("Computation Time vs. Number of States", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("part2_scalability.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved plot: part2_scalability.png")


def generate_random_maze(rows, cols, wall_frac=0.15, green_frac=0.08, brown_frac=0.08, seed=42):
    """Generate a random maze grid for scalability testing."""
    rng = np.random.RandomState(seed + rows * cols)
    grid = [[WHITE for _ in range(cols)] for _ in range(rows)]
    
    total = rows * cols
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(cells)
    
    n_wall = int(total * wall_frac)
    n_green = int(total * green_frac)
    n_brown = int(total * brown_frac)
    
    idx = 0
    for i in range(n_wall):
        r, c = cells[idx]; grid[r][c] = WALL; idx += 1
    for i in range(n_green):
        r, c = cells[idx]; grid[r][c] = GREEN; idx += 1
    for i in range(n_brown):
        r, c = cells[idx]; grid[r][c] = BROWN; idx += 1
    
    return grid


def generate_scalability_maze(rows, cols, seed=42):
    """
    Generate a deterministic maze whose structural complexity grows with size.

    Larger mazes contain more wall bands, narrow gates, dead-end stubs, and
    brown penalty cells near bottlenecks so the effect of complexity is easier
    to observe in the scalability study.
    """
    rng = np.random.RandomState(seed + rows * 97 + cols * 131)
    grid = [[WHITE for _ in range(cols)] for _ in range(rows)]

    if rows <= 4 or cols <= 4:
        grid[0][cols - 1] = GREEN
        grid[rows - 1][0] = BROWN
        metadata = {"wall_bands": 0, "trap_cells": 1, "goal_cells": 1}
        return grid, metadata

    wall_bands = []
    trap_cells = set()
    goal_cells = set()
    gate_size = 2 if rows >= 10 else 1
    barrier_cols = list(range(3, cols - 1, 4))

    # Add full-height wall bands with a small gate to force long detours.
    for idx, col in enumerate(barrier_cols):
        gate_start_max = max(1, rows - gate_size - 1)
        gate_start = 1 + ((idx * 3) % gate_start_max)
        gate_rows = {min(rows - 2, gate_start + offset) for offset in range(gate_size)}
        wall_bands.append((col, sorted(gate_rows)))

        for row in range(rows):
            if row not in gate_rows:
                grid[row][col] = WALL

        # Add a side stub from each band to create extra dead ends.
        stub_row = min(rows - 2, gate_start + gate_size + 1) if idx % 2 == 0 else max(1, gate_start - 2)
        stub_length = max(2, min(rows, cols) // 4)
        if idx % 2 == 0:
            stub_cols = range(max(0, col - stub_length), col)
        else:
            stub_cols = range(col + 1, min(cols, col + stub_length + 1))

        for stub_col in stub_cols:
            if grid[stub_row][stub_col] == WHITE:
                grid[stub_row][stub_col] = WALL

        # Brown traps around the bottleneck make the local policy less obvious.
        for gate_row in gate_rows:
            for trap_col in (col - 1, col + 1):
                if 0 <= trap_col < cols and grid[gate_row][trap_col] == WHITE:
                    trap_cells.add((gate_row, trap_col))
            end_col = min(stub_cols, default=col) if idx % 2 == 0 else max(stub_cols, default=col)
            if 0 <= end_col < cols and grid[stub_row][end_col] == WHITE:
                trap_cells.add((stub_row, end_col))

    # Place green goals far apart so the agent must reason over long corridors.
    goal_candidates = [
        (0, 0),
        (rows - 1, cols - 1),
    ]
    if rows >= 10 and cols >= 10:
        goal_candidates.extend([(0, cols - 1), (rows // 2, cols - 2)])
    for row, col in goal_candidates:
        if 0 <= row < rows and 0 <= col < cols and grid[row][col] == WHITE:
            goal_cells.add((row, col))

    # Add a few bonus goals only in larger mazes to increase long-range planning.
    if rows >= 12 and cols >= 12:
        chamber_edges = [-1] + barrier_cols + [cols]
        for idx in range(0, len(chamber_edges) - 1, 2):
            left = chamber_edges[idx] + 1
            right = chamber_edges[idx + 1] - 1
            if left > right:
                continue
            row = 1 if idx % 4 == 0 else rows - 2
            col = left + (right - left) // 2
            if grid[row][col] == WHITE:
                goal_cells.add((row, col))
            if len(goal_cells) >= max(4, rows // 6):
                break

    # Add extra brown cells in open chambers as misleading local hazards.
    chamber_trap_budget = max(1, len(barrier_cols) + rows // 10)
    attempts = 0
    while len(trap_cells) < chamber_trap_budget + len(barrier_cols) and attempts < rows * cols * 2:
        row = rng.randint(1, max(2, rows - 1))
        col = rng.randint(1, max(2, cols - 1))
        if grid[row][col] == WHITE and (row, col) not in goal_cells:
            trap_cells.add((row, col))
        attempts += 1

    for row, col in goal_cells:
        grid[row][col] = GREEN
    for row, col in trap_cells:
        if grid[row][col] == WHITE:
            grid[row][col] = BROWN

    metadata = {
        "wall_bands": len(wall_bands),
        "trap_cells": len(trap_cells),
        "goal_cells": len(goal_cells),
    }
    return grid, metadata


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("\n" + "#" * 70)
    print("#  SC4003/CZ4046 Assignment 1: Agent Decision Making")
    print("#  Value Iteration & Policy Iteration for Grid-World MDP")
    print("#" * 70)
    
    # Part 1
    mdp1, vi_u, vi_p, pi_u, pi_p = run_part1()
    
    # Part 2
    run_part2()
    
    print("\n" + "#" * 70)
    print("#  All outputs saved. See generated PNG files for plots.")
    print("#" * 70)
