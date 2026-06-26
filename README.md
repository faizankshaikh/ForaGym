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

The repository contains two main directories for exploration:
- **`notebooks/`**: Jupyter notebooks demonstrating data analysis and example usage of the ForaGym environments. Start with `ExampleForagym.ipynb` to see the environment in action.
- **`examples/`**: Contains scripts and additional notebook examples (`trial1_foragymSimple.ipynb` and `trial1_foragymWithThreat.ipynb`) exploring agent behaviors in the environments.

## Development Workflow

We follow a strict, iterative workflow: **Sprints -> Phases -> Tasks**.
- Base development occurs off the `dev` branch.
- See `docs/spec.md` for our detailed workflow, version control strategy, and architectural principles.
- Active sprint planning is maintained in `docs/planning.md`.
