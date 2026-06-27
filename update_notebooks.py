import nbformat
import os

nb1_path = os.path.join("examples", "1_simple_environment.ipynb")
with open(nb1_path, 'r') as f:
    nb1 = nbformat.read(f, as_version=4)

for cell in nb1.cells:
    if cell.cell_type == 'code' and 'solve_value_iteration_v0' in cell.source:
        cell.source = """V, optimal_policy = solve_value_iteration_v0(env)
print("Optimal policy generated successfully. Displaying policy for all valid states:")
print(f"{'State (Days, Life, Field, Weather)':<40} | {'Value':<10} | {'Action (0: Wait, 1: Forage)':<30}")
print("-" * 85)
for s in range(env.NUM_STATES):
    days, life, field, weather = env.decode(s)
    if life > 0:
        val = V[s]
        action = np.argmax(optimal_policy[s])
        act_str = "Indifferent (2)" if optimal_policy[s][2] == 1.0 else ("Wait (0)" if action == 0 else "Forage (1)")
        print(f"Days={days}, Life={life}, Field={field}, Weather={weather}".ljust(40) + f" | {val:<10.2f} | {act_str}")"""

with open(nb1_path, 'w') as f:
    nbformat.write(nb1, f)

nb2_path = os.path.join("examples", "2_threat_environment.ipynb")
with open(nb2_path, 'r') as f:
    nb2 = nbformat.read(f, as_version=4)

for cell in nb2.cells:
    if cell.cell_type == 'code' and 'solve_value_iteration_v1' in cell.source:
        cell.source = """V_list, policy_list = solve_value_iteration_v1(env)
print(f"Calculated value tables for {len(V_list)} forest types.\\n")

V = V_list[0]
policy = policy_list[0]
print(f"Policy for Forest 0:")
print(f"{'State (Days, Life)':<20} | {'Value':<10} | {'Action (0: Wait, 1: Forage, 2: Indifferent)':<40}")
print("-" * 75)
for s in range(env.nS):
    days, life = env.decode(s)
    if life > 0:
        val = V[s]
        action = np.argmax(policy[s])
        act_str = "Indifferent (2)" if policy[s][2] == 1.0 else ("Wait (0)" if action == 0 else "Forage (1)")
        print(f"Days={days}, Life={life}".ljust(20) + f" | {val:<10.2f} | {act_str}")"""

with open(nb2_path, 'w') as f:
    nbformat.write(nb2, f)
