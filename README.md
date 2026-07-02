# ForaGym

<img src="docs/assets/hero_hunter_gatherers.jpg" alt="Mosaic illustration of hunter-gatherers returning with foraged game" width="600">

*"Mosaic" — a mosaic illustration of hunter-gatherers, from William MacKenzie's National Encyclopaedia (1891), digitally enhanced by [rawpixel](https://www.flickr.com/photos/vintage_illustration/29510262138) ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).*

**How do humans make sequential foraging decisions under threat?** ForaGym is a from-scratch replication of Golowin, Duncan, Shaikh & Korn (2025), reimplementing their foraging-under-threat paradigm and every policy comparison in standardised, open-source libraries (Gymnasium, Stable-Baselines3, scikit-learn, `imitation`).

<img src="docs/assets/decision_tree.png" alt="Decision tree extracted from human foraging data" width="600">

*A depth-3 decision tree fit directly to human gameplay data (74.3% accuracy, ROC AUC 0.784) — one of the human-behaviour models this project builds, trains, and evaluates against real participants. See [Human Decision Data](#human-decision-data-notebook-3) below.*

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
Headline comparison from [`notebooks/2_threat_environment.ipynb`](notebooks/2_threat_environment.ipynb), evaluated via rolling-window convergence (see `scripts/evaluation.py`). "Human (Actual)" is the real participant survival rate — the benchmark every learned/heuristic policy is trying to match or explain.

| Algorithm | Survival Rate |
|---|---|
| Value Iteration (Optimal) | 24.1% |
| **Human (Actual)** | **22.4%** |
| RF (Human Expert) | 21.7% |
| BC (Human Expert) | 21.4% |
| PPO | 21.4% |
| Multi-Heuristic (Human Expert) | 21.0% |
| DT (Human Expert) | 18.9% |
| GAIL (Human Expert) | 17.3% |
| Heuristic baselines (Hail Mary → Always Wait) | 15.1% → 0.0% |

*Full 14-row table — including synthetic-expert BC/GAIL and all four heuristic baselines individually — is in the notebook.*

### Human Decision Data (Notebook 3)
[`notebooks/3_data_analysis.ipynb`](notebooks/3_data_analysis.ipynb) digs into the raw participant data before any policy is trained on it: 29 participants, 10,482 decision points, an almost-even wait/forage split (49.3% / 50.7%).

<img src="docs/assets/correlation_heatmap.png" alt="Feature correlation heatmap" width="500">

`safe_state` is the strongest single correlate of human choice; `probability_success` and `probability_threat` are themselves anti-correlated, so humans can't treat them as independent signals — they have to trade the two off. A depth-3 decision tree fit directly to this data reaches 74.3% validation accuracy (ROC AUC 0.784), and recovers the interpretable rule set shown at the top of this README: split first on `life_points_left` (forage once health is critical), then `safe_state` (avoid unsafe patches otherwise), then `probability_success` — a sensible, roughly rational hierarchy, extracted straight from human behaviour rather than hand-coded.

### Human-Likeness (Notebook 4) — the core replication result
Survival rate alone can't tell you whether a policy *thinks* like a human — a policy could survive well while making completely different decisions. [`notebooks/4_human_likeness.ipynb`](notebooks/4_human_likeness.ipynb) answers that directly, training every policy on a 60% participant-level training split, validating/early-stopping on a 20% held-out validation split, and scoring against a fully held-out 20% test split (split by participant, so no subject appears in more than one of the three):

- **Action agreement rate** — how often the policy's action matches the actual human action in a held-out state.
- **Conditional deviation** — how far the policy's forage-rate is from the empirical human forage-rate, conditioned on `(days_left, life_points_left)`. Lower is more human-like.

<img src="docs/assets/agreement_rate.png" alt="Action agreement rate by policy" width="550">

| Policy | Agreement Rate | Conditional Deviation |
|---|---|---|
| RF | 73.1% | 0.160 |
| BC | 72.8% | 0.124 |
| DT | 69.3% | 0.188 |
| Multi-Heuristic | 69.3% | 0.144 |
| GAIL | 64.7% | 0.205 |

<img src="docs/assets/conditional_deviation.png" alt="Behavioral fidelity vs. survival rate scatter plot" width="550">

Every policy clears the majority-vote baseline. RF edges out BC on agreement rate (73.1% vs. 72.8%), but **BC has the lower conditional deviation** (0.124 vs. RF's 0.160) — the two trade first place depending on the metric, making them jointly the most human-like policies overall. Decision Tree is the cautionary result: it ties Multi-Heuristic on agreement rate (69.3%), but has a far worse conditional deviation (0.188 vs. 0.144), meaning its disagreements are systematically biased rather than random noise. This is the sharpest evidence in the whole project that "plays well," "agrees often," and "matches human behavior patterns" are three different — and only loosely correlated — objectives.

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
