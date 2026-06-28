# ForaGym

A Gym environment designed for simulating foraging tasks. 

## Environments

ForaGym provides two distinct environments:
- **`foragym/ForaGym-v0`**: A simple foraging environment where an agent survives for a set number of days by managing life points, weather conditions, and field states.
- **`foragym/ForaGym-v1`**: An advanced foraging environment where the agent faces threats and must balance nutritional gains with the risk of encountering threats in different forest environments.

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

## Usage and Examples

The repository is structured into the following main directories:

- **`notebooks/`**: Jupyter notebooks demonstrating environment usage, algorithm training, and data analysis.
  - `1_simple_environment.ipynb`: Basic tutorial for `ForaGym-v0`.
  - `2_threat_environment.ipynb`: Advanced tutorial exploring `ForaGym-v1` and imitation learning.
  - `DataAnalysis.ipynb`: Explores the human data dataset (requires private data to run).
- **`agents/`**: Core algorithmic logic and utilities.
  - `heuristics.py`: Hardcoded baseline agent policies.
  - `value_iteration.py`: Optimal MDP solvers.
  - `imitation_learning.py`: Behavioral Cloning and GAIL model training wrappers.
  - `human_data_parser.py`: Preprocessing for human experimental data.
  - `visualization.py`: Centralized matplotlib/seaborn visualization functions.
- **`data/`**: Top-level directory containing static assets and datasets. Note that `raw_human/` and `DATA.zip` are ignored by version control to protect privacy.

## Development Workflow

We follow a strict, iterative workflow: **Sprints -> Phases -> Tasks**.
- Base development occurs off the `dev` branch.
- See `docs/spec.md` for our detailed workflow, version control strategy, and architectural principles.
- Active sprint planning is maintained in `docs/planning.md`.
