# Data Assets

This directory contains supporting data files utilized by the environments, particularly `ForaGym-v1` (with threat).

## Contents
- **`items_with_threat.csv`**: A dataset containing forest types, their respective nutritional qualities, and threat encounter probabilities. This file configures the left and right environments presented to the agent in `ForaGym-v1`.
- **`data.npz`** and **`data_preproc.npz`**: Cached numpy arrays representing pre-calculated states or experimental human data traces. *(Note: These files have been moved to the top-level `data/` folder at the root of the repository to better separate package assets from analysis datasets).*
