import nbformat as nbf

def rewrite_simple_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # 1. Imports and Setup
    cells.append(nbf.v4.new_markdown_cell("# 1. Imports and Setup\nLoad the environment and necessary scripts."))
    cells.append(nbf.v4.new_code_cell("""import sys
import os
# Ensure scripts are in path if running from examples
sys.path.append(os.path.abspath('..'))

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from scripts.value_iteration import solve_value_iteration_v0
from scripts.heuristics import evaluate_always_wait, evaluate_always_forage, evaluate_hail_mary, evaluate_random

env = gym.make("foragym:foragym/ForaGym-v0")
"""))
    
    # 2. Value Iteration
    cells.append(nbf.v4.new_markdown_cell("# 2. Value Iteration\nSolve for the optimal policy using dynamic programming."))
    cells.append(nbf.v4.new_code_cell("""V, optimal_policy = solve_value_iteration_v0(env)
print("Optimal policy generated successfully.")
# The policy maps state to action probabilities. 
# Action 2 indicates indifference (equal value between Wait and Forage).
"""))
    
    # 3. Baselines
    cells.append(nbf.v4.new_markdown_cell("# 3. Baseline Heuristics\nEvaluate standard strategies (Always Wait, Always Forage, Random)."))
    cells.append(nbf.v4.new_code_cell("""mean_wait, std_wait = evaluate_always_wait(env)
print(f"Always Wait: {mean_wait:.2f} +/- {std_wait:.2f}")

mean_forage, std_forage = evaluate_always_forage(env)
print(f"Always Forage: {mean_forage:.2f} +/- {std_forage:.2f}")

mean_random, std_random = evaluate_random(env)
print(f"Random: {mean_random:.2f} +/- {std_random:.2f}")
"""))
    
    # 4. RL
    cells.append(nbf.v4.new_markdown_cell("# 4. Reinforcement Learning\nTrain a DQN Agent."))
    cells.append(nbf.v4.new_code_cell("""model = DQN('MultiInputPolicy', env, learning_starts=1000, gamma=0.9, exploration_fraction=0.3)
model.learn(total_timesteps=2000)
print("DQN trained successfully.")
"""))

    nb['cells'] = cells
    with open('examples/trial1_foragymSimple.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)


def rewrite_threat_notebook():
    nb = nbf.v4.new_notebook()
    
    cells = []
    
    # 1. Imports and Setup
    cells.append(nbf.v4.new_markdown_cell("# 1. Imports and Setup\nLoad the environment with threat data."))
    cells.append(nbf.v4.new_code_cell("""import sys
import os
sys.path.append(os.path.abspath('..'))

import gymnasium as gym
import numpy as np

from scripts.value_iteration import solve_value_iteration_v1
from scripts.heuristics import evaluate_always_wait, evaluate_always_forage, evaluate_hail_mary
from scripts.imitation_learning import train_bc_model, train_gail_model, train_sklearn_rf

# Note: we use relative path for data
env = gym.make("foragym:foragym/ForaGym-v1", items_path="../foragym/data/items_with_threat.csv", render_mode="human")
env_suppressed = gym.make("foragym:foragym/ForaGym-v1", items_path="../foragym/data/items_with_threat.csv", render_mode=None)
"""))

    # 2. Value Iteration
    cells.append(nbf.v4.new_markdown_cell("# 2. Value Iteration\nCalculate optimal values specific to forest types."))
    cells.append(nbf.v4.new_code_cell("""V_list, policy_list = solve_value_iteration_v1(env)
print(f"Calculated value tables for {len(V_list)} forest types.")
"""))

    # 3. Baselines
    cells.append(nbf.v4.new_markdown_cell("# 3. Baseline Heuristics"))
    cells.append(nbf.v4.new_code_cell("""mean_wait, _ = evaluate_always_wait(env_suppressed)
print(f"Always Wait: {mean_wait:.2f}")

mean_forage, _ = evaluate_always_forage(env_suppressed)
print(f"Always Forage: {mean_forage:.2f}")

mean_hail_mary, _ = evaluate_hail_mary(env_suppressed)
print(f"Hail Mary: {mean_hail_mary:.2f}")
"""))

    # 4. Imitation Learning Setup
    cells.append(nbf.v4.new_markdown_cell("# 4. Imitation Learning\nUsing BC and GAIL from demonstrations."))
    cells.append(nbf.v4.new_code_cell("""# In a real scenario, you'd load actual expert demonstrations.
# For orchestration, we load data from npz
from imitation.data.serialize import load_with_rewards
from imitation.data import rollout

data_path = "../foragym/data/data.npz"
if os.path.exists(data_path):
    rollouts = load_with_rewards(data_path)
    trajectories = rollout.flatten_trajectories(rollouts)
    print(f"Loaded {len(trajectories)} transitions.")
    
    # Train scikit-learn RF
    X = np.squeeze(trajectories.obs.copy(), axis=1)
    y = trajectories.acts.copy()
    model, _, _ = train_sklearn_rf(X, y, n_estimators=50)
    print("Random Forest model trained!")
else:
    print("Demo data not found. Skipping IL training.")
"""))

    nb['cells'] = cells
    with open('examples/trial1_foragymWithThreat.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)


if __name__ == "__main__":
    rewrite_simple_notebook()
    rewrite_threat_notebook()
    print("Notebooks rewritten successfully.")
