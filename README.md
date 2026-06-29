# ForaGym

## What is ForaGym?
Every day you are alive costs you one life point. You have two options: wait (safe, no gain) or forage (risky, but the only way to recover health). Get it wrong and you starve. Get it right nine days in a row and you survive.

That simple tension — between the safety of doing nothing and the necessity of taking risks — drives ForaGym. It is a Gymnasium-compatible reinforcement learning testbed grounded in classic foraging theory from behavioural ecology. The environments are small enough that the exact optimal policy can be solved by dynamic programming, yet rich enough that PPO, imitation learning, and human participants all struggle to match it consistently.

## The Environments
ForaGym ships two environments that share the same core loop but differ in what the agent needs to reason about.

**`ForaGym-v0` — Simple Survival**
A tractable baseline environment. The agent observes how many days remain, its current life points, which forest patches are safe to enter today, and current weather conditions. Weather and field states change each turn, creating day-to-day uncertainty, but there is no hidden threat. Value iteration solves this environment exactly; it is the proving ground for heuristics and baselines.

**`ForaGym-v1` — Threat Environment**
The same survival loop with a critical addition: every forest patch now carries a probability of a predator encounter. The agent sees the patch's success probability, threat probability, and nutritional quality — but not whether a threat will actually materialise. A patch that looks promising could kill you. This environment captures the predator–prey tradeoff studied in real foraging decisions, and it is the environment used in the human participant study.

## A Sample Episode
An agent enters `ForaGym-v1` with 4 life points and 9 days on the clock. Each dawn it pays one life point just to stay alive.

- **Day 9 → 8.** The nearest forest looks tempting: high nutritional quality. But the threat probability is 40 %. The agent waits. Life points: 3.
- **Day 8 → 7.** A safer patch opens up — only 10 % threat. The agent forages. Success. Life points: 3 (restored by food).
- **Day 7 → 6.** All patches carry elevated threat today. The agent waits again, accepting the cost. Life points: 2.
- **Day 6 → 5.** Two life points left, four days to go — waiting is no longer an option. The agent forages into a moderate-risk patch. A predator appears. Life points: 0.

The episode ends on Day 6. Survival required threading nine such decisions without ever running dry. The question ForaGym is built to answer: which policy threads that needle most reliably — and why?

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
