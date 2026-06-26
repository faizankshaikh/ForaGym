# Data Assets

This directory contains supporting data files utilized by the environments, particularly `ForaGym-v1` (with threat).

## Contents
- **`items_with_threat.csv`**: A dataset containing forest types, their respective nutritional qualities, and threat encounter probabilities. This file configures the left and right environments presented to the agent in `ForaGym-v1`.
- **`data.npz`** and **`data_preproc.npz`**: Cached numpy arrays used potentially for pre-calculated states, historical traces, or testing stubs related to the environment dynamics.
