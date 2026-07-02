# ForaGym

**How do humans make sequential foraging decisions under threat?** ForaGym is a from-scratch replication of Golowin, Duncan, Shaikh & Korn (2025), reimplementing their foraging-under-threat paradigm and every policy comparison in standardised, open-source libraries (Gymnasium, Stable-Baselines3, scikit-learn, `imitation`).

Every day an agent is alive costs one life point. It has two options: wait (safe, no gain) or forage (risky, but the only way to recover health). Get it wrong and it starves; get it right for nine days straight and it survives. The environments are small enough that the exact optimal policy can be solved by dynamic programming, yet rich enough that PPO, imitation learning, and human participants all struggle to match it consistently. This project reimplements the original study's environments, heuristics, and human-behaviour models from scratch to test whether those results replicate — and to measure exactly how "human-like" each learned policy really is.

The original implementation the publication relies on lives at [github.com/SAEG64/fora02](https://github.com/SAEG64/fora02); this repository is an independent reimplementation, not a fork.

---

## For Researchers

### The Environments
ForaGym ships two Gymnasium-compatible environments that share the same core loop but differ in what the agent needs to reason about.

**`ForaGym-v0` — Simple Survival**
A tractable baseline environment. The agent observes how many days remain, its current life points, which forest patches are safe to enter today, and current weather conditions. Weather and field states change each turn, creating day-to-day uncertainty, but there is no hidden threat. Value iteration solves this environment exactly; it is the proving ground for heuristics and baselines.

**`ForaGym-v1` — Threat Environment**
The same survival loop with a critical addition: every forest patch now carries a probability of a predator encounter. The agent sees the patch's success probability, threat probability, and nutritional quality — but not whether a threat will actually materialise. A patch that looks promising could kill you. This environment captures the predator–prey tradeoff studied in real foraging decisions, and it is the environment used against the human participant data.

### A Sample Episode
An agent enters `ForaGym-v1` with 4 life points and 9 days on the clock. Each dawn it pays one life point just to stay alive.

- **Day 9 → 8.** The nearest forest looks tempting: high nutritional quality. But the threat probability is 40%. The agent waits. Life points: 3.
- **Day 8 → 7.** A safer patch opens up — only 10% threat. The agent forages. Success. Life points: 3 (restored by food).
- **Day 7 → 6.** All patches carry elevated threat today. The agent waits again, accepting the cost. Life points: 2.
- **Day 6 → 5.** Two life points left, four days to go — waiting is no longer an option. The agent forages into a moderate-risk patch. A predator appears. Life points: 0.

The episode ends on Day 6. Survival required threading nine such decisions without ever running dry. The question ForaGym is built to answer: which policy threads that needle most reliably — and why?

### Results — `ForaGym-v1` (Threat Environment)
Full comparison from [`notebooks/2_threat_environment.ipynb`](notebooks/2_threat_environment.ipynb), evaluated via rolling-window-convergence (see `scripts/evaluation.py`). "Human (Actual)" is the real participant survival rate from the replicated dataset — the benchmark every learned/heuristic policy is trying to match or explain.

| Algorithm | Survival Rate | Method |
|---|---|---|
| Value Iteration (Optimal) | 24.1% | Dynamic Programming |
| **Human (Actual)** | **22.4%** | **Ground Truth** |
| RF (Human Expert) | 22.0% | Imitation (Human) |
| BC (Human Expert) | 21.6% | Imitation (Human) |
| PPO | 21.4% | Deep RL |
| BC (Synthetic Expert) | 21.3% | Imitation (Synthetic) |
| Multi-Heuristic (Human Expert) | 21.0% | Imitation (Human) |
| GAIL (Human Expert) | 18.8% | Imitation (Human) |
| DT (Human Expert) | 18.9% | Imitation (Human) |
| GAIL (Synthetic Expert) | 18.0% | Imitation (Synthetic) |
| Hail Mary | 15.1% | Heuristic |
| Always Forage | 11.5% | Heuristic |
| Random | 10.7% | Heuristic |
| Always Wait | 0.0% | Heuristic |

Notebook 4 ([`notebooks/4_human_likeness.ipynb`](notebooks/4_human_likeness.ipynb)) goes a step further: independent of survival rate, which policy's *decisions* look most human? It measures per-step action agreement rate against held-out human episodes and per-state conditional deviation from the empirical human policy, using a strict participant-level train/test split (no subject's episodes appear in both splits).

The full notebook suite (`notebooks/1`–`4`) walks through the simple environment, the threat environment, the raw human-data analysis, and the behavioral-fidelity comparison above, in that order.

### Citation
This project reimplements and extends the analysis from:

> Golowin, S. A. E., Duncan, N. W., Shaikh, F., & Korn, C. W. (2025). *Humans employ more sophisticated decision policies when threat is higher in approach-avoidance conflicts*. PsyArXiv preprint. https://doi.org/10.31234/osf.io/76qdy_v2

- Preprint: https://doi.org/10.31234/osf.io/76qdy_v2
- Original implementation: https://github.com/SAEG64/fora02

---

## For Developers

### Setup and Installation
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

### Running Tests
The test suite verifies environment mechanics, policy contracts, and API compliance.
```bash
pytest
```

### Project Structure
| Directory | Purpose |
|---|---|
| `foragym/` | Contains the core Gymnasium environment definitions and logic. |
| `scripts/` | Houses the algorithmic logic, policy implementations, and visualization utilities. |
| `notebooks/` | Interactive Jupyter notebooks for tutorials, agent training, and data analysis. |
| `data/` | Stores static assets and datasets used by the notebooks and evaluation scripts. |
| `docs/` | Contains all project specifications, sprint planning documents, and retrospectives. |
| `tests/` | Contains the test suite for environments, heuristics, and visualization functions. |

### Contributing
This is primarily a research replication project, but issues and pull requests are welcome. Before submitting a change:
1. Run `pytest tests/ -v` — the full suite must pass.
2. If you touch a function used by a notebook, update every call site in the same change (see `docs/spec.md`).
3. Follow the branching workflow documented in `docs/planning.md` (sprint → phase → task branches with review gates) if contributing a multi-step feature.

### Development Workflow
We follow a strict, iterative workflow: **Sprints -> Phases -> Tasks**.
- Base development occurs off the `dev` branch.
- See `docs/spec.md` for our detailed workflow, version control strategy, and architectural principles.
- Active sprint planning is maintained in `docs/planning.md`.
