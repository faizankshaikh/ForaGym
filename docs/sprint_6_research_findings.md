# Sprint 6 Research Findings

## 3A — Evaluation Metric Research

### Range Experiment (ForaGym-v0)
- **Always Wait Policy**: Running `evaluate_always_wait` 5 times yields an identical `mean_reward` of `-1.0` every time. The range for both 1000 and 5000 episodes is **0.0** because the wait action is fully deterministic in `v0` (the agent always dies exactly on day 4).
- **Random Policy**: To observe actual variance, a random policy was evaluated.
  - 1000 Episodes Range: ~0.031
  - 5000 Episodes Range: ~0.013

### Alternative Metric Strategies
1. **Bootstrap Confidence Intervals**:
   - *Complexity*: High (requires caching all individual episode returns and resampling).
   - *Interpretability*: Very high for researchers (provides a 95% CI rather than just a raw standard deviation).
2. **Rolling-Window Convergence**:
   - *Complexity*: Medium (track a rolling window of rewards and stop when the moving average stabilizes).
   - *Interpretability*: High. It guarantees the metric is stable regardless of the specific policy's variance, rather than arbitrarily picking "1000 episodes" and hoping it's enough.
3. **Median + IQR**:
   - *Complexity*: Low (replace `np.mean` with `np.median`).
   - *Interpretability*: Good for skewed data, but doesn't answer the core question of *when to stop sampling*.

### Decision for Sprint 6
**Rolling-Window Convergence** will be adopted. Instead of a fixed 1000 episodes, `evaluate_policy` will evaluate until the mean reward over the last 500 episodes changes by less than a tolerance (e.g., 0.001), up to a maximum of 10000 episodes. It will return a namedtuple or dataclass `EvaluationResult(mean_reward, std_reward, survival_rate, num_episodes_run, converged)`. **User approval required to proceed.**

---

## 3B — Agent Interface Audit

### Current State
- **`heuristics.py`**: Evaluation methods create anonymous lambdas (e.g. `lambda obs: 0`). No standalone classes.
- **`value_iteration.py`**: Solvers return tabular arrays (`V`, `optimal_policy`). The user must manually encode observations to index into the table. No `predict` method exists.
- **`imitation_learning.py`**: Returns SB3 `PPO` models (which have `predict(obs)`) and Sklearn models (which have `predict(X)` taking an array).

### Proposed Unified Interface
To evaluate all agents through a single loop without `isinstance` branching, all agents will be wrapped in classes implementing the following Protocol:

```python
from typing import Protocol

class Policy(Protocol):
    name: str

    def predict(self, obs: dict) -> int:
        """
        Takes an environment observation dictionary and returns an integer action.
        """
        ...
```

---

## 3C — Visualization Style Audit

### Current State
- **Styles**: Mixed usage of `plt.style.use("fivethirtyeight")` (in bar charts) and default Seaborn styles (in heatmaps/violins).
- **Colormaps**: Mixed usage of `'Paired'`, `'Set1'`, and `sns.diverging_palette`.
- **Dimensions**: Hardcoded `(8, 6)`, `(15, 10)`, and `(10, 10)` depending on the function.
- **Labels**: Most functions are missing explicit `set_title()` calls.

### Proposed Unified Style Guide
- **Matplotlib Style**: `ggplot` (built-in and widely readable).
- **Canonical Palette**: A 6-color categorical list: `["#E24A33", "#348ABD", "#988ED5", "#777777", "#FBC15E", "#8EBA42"]`.
- **Figure Sizes**:
  - `single`: `(8, 6)`
  - `dual`: `(8, 10)`
  - `heatmap`: `(12, 10)`
  - `wide`: `(12, 6)`
- **Font Sizes**: `title=16`, `axis_label=14`, `tick=12`.

---

## 3D — Documentation & README Audit

### Docs Directory State
- `docs/` currently has `retrospective_sprint_1.md` through `sprint_5` at the root. The `retrospectives/` folder does not exist.
- Internal structure within retrospectives is inconsistent.

### README.md Gaps
A new researcher reading the README would not know:
1. What "foraging" means in this context.
2. What a "life point" or "day" represents.
3. What the agent actually does (wait vs. forage).
4. What happens during an episode step.
5. Why this environment is scientifically useful.

### Proposed README Outline
1. **What is ForaGym?**: 2-3 sentences explaining the scientific motivation (decision-making under uncertainty, survival tradeoffs).
2. **The Environments**: Prose description of v0 and v1 mechanics (days, life points, weather, actions).
3. **A Sample Episode**: A narrative walkthrough of 5 days (state -> action -> outcome).
4. **Setup and Installation**: Instructions for `pip install`.
5. **Running Tests**: Instruction for `pytest`.
6. **Project Structure**: A markdown table of folders (`agents`, `foragym`, `notebooks`, etc.) with 1-sentence descriptions.
7. **Development Workflow**: The Sprint -> Phase -> Task methodology.
