# ForaGym

## What is ForaGym?
ForaGym is a reinforcement learning environment that simulates a classic foraging task, a staple paradigm in cognitive science and behavioral ecology. It provides a testbed for studying decision-making under uncertainty and survival tradeoffs, where agents must carefully balance the energy expended to find food against the existential risk of starving or encountering predators.

## The Environments
ForaGym provides two distinct environments: `ForaGym-v0` (simple survival) and `ForaGym-v1` (threat evasion). In both, an **agent** (the player or algorithm) must survive for a fixed number of **days**. The agent's health is tracked by **life points**, which are depleted every day simply by existing. Each day, the agent faces a choice between two actions: **wait** (conserving energy safely but gaining nothing) or **forage** (spending energy to search the environment for food, which carries a risk of failure or encountering threats). The ultimate goal is to reach the final day with at least one life point remaining.

## A Sample Episode
Imagine an agent starting a 5-day episode in `ForaGym-v0` with 3 life points. 
- On **Day 5**, the weather is rainy. The agent decides to **forage**, but fails to find food in the rain. It loses 1 life point for the daily cost, dropping to 2 life points.
- On **Day 4**, the sun is shining. The agent chooses to **forage** again. This time it succeeds! It gains food, offsetting the daily cost, so its life points remain at 2.
- On **Day 3**, the agent is feeling cautious and decides to **wait**. It spends no extra energy but still pays the daily survival cost, dropping to 1 life point.
- On **Day 2**, desperate for food, the agent chooses to **forage** but fails. It loses its last life point.
- The episode ends early on Day 2 because the agent's life points reached 0. It did not survive the environment.

## Setup and Installation
This project is built using Python (pinned to v3.13.14). To set up the local development environment:

1. Clone the repository and navigate to the root directory.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Unix: source .venv/bin/activate
   ```
3. Install the environment dependencies (this will install Jupyter and Gymnasium):
   ```bash
   pip install -r requirements.txt
   # For developers running tests:
   pip install -r requirements-dev.txt
   ```
   *(Note: You can also use `pip install -e .` to install the package in editable mode)*

## Running Tests
The test suite verifies environment mechanics and API compliance.
```bash
pytest
```

## Project Structure
| Directory | Purpose |
|---|---|
| `foragym/` | Contains the core Gymnasium environment definitions and logic. |
| `scripts/` | Houses the algorithmic logic, policy implementations, and visualization utilities. |
| `notebooks/` | Interactive Jupyter notebooks for tutorials, agent training, and data analysis. |
| `data/` | Stores static assets and datasets used by the notebooks and evaluation scripts. |
| `docs/` | Contains all project specifications, sprint planning documents, and retrospectives. |
| `tests/` | Contains the test suite for environments, heuristics, and visualization functions. |

## Development Workflow
We follow a strict, iterative workflow: **Sprints -> Phases -> Tasks**.
- Base development occurs off the `dev` branch.
- See `docs/spec.md` for our detailed workflow, version control strategy, and architectural principles.
- Active sprint planning is maintained in `docs/planning.md`.
