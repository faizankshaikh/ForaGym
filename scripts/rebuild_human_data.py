"""
Rebuilds data/data.npz and data/data_preproc.npz from the raw CSVs in
data/raw_human/, replacing the current files.

Feature extraction/episode-splitting logic is adapted from the original
generation script (docs/reference/data_prep.py, recovered from a Colab
notebook), which never saved Subject_ID into the final npz -- that's the
bug this script fixes by adding a per-episode `subject_ids` array.

Note: the *current* data_preproc.npz (1080 episodes) turns out to have been
built from only 15 of the 29 participant CSVs now present in
data/raw_human/ (each participant contributes exactly 72 episodes;
15 x 72 = 1080). There is no record of *why* only 15 were used or which
15 -- this looks like an artifact of an incomplete/exploratory run rather
than a deliberate exclusion criterion (no condition/quality column
distinguishes included vs. excluded participants). Rather than reverse
engineer that arbitrary subset, this script uses all 29 participants
currently available (29 x 72 = 2088 episodes), which is both simpler and
uses more of the available data. This is a deliberate, documented change --
see docs/planning.md Phase 5.
"""
import os
from glob import glob

import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw_human")
OUT_DATA = os.path.join(os.path.dirname(__file__), "..", "data", "data.npz")
OUT_PREPROC = os.path.join(os.path.dirname(__file__), "..", "data", "data_preproc.npz")


def build():
    exps = sorted(f for f in glob(os.path.join(RAW_DIR, "*.csv")) if "single" in f)

    obs_all = []
    acts_all = []
    terminal_all = []
    info_all = []
    rews_all = []
    len_episode_all = []
    subject_ids_all = []  # one entry per episode

    for f in exps:
        subject = os.path.basename(f).split(".")[1]  # e.g. "ae11" from test_data.ae11.CAT_single.csv

        data = pd.read_csv(f)
        data_cleaned = data.dropna(subset=["day.thisRepN"]).copy()
        data_cleaned.drop(
            data_cleaned[data_cleaned["foraging T/F COPY"].astype("str") == "None"].index,
            inplace=True,
        )
        data_cleaned = data_cleaned[[
            "day.thisRepN", "Subject_ID", "foraging T/F", "in_LP",
            "p_succ_uncorrected", "r_threat", "gain_if_succ", "out_LP",
        ]]

        days_left = data_cleaned["day.thisRepN"].values
        life_points_left = data_cleaned["in_LP"].values
        life_points_left_last = data_cleaned["out_LP"].values
        forest_quality = data_cleaned["p_succ_uncorrected"].values
        threat_encounter = data_cleaned["r_threat"].values
        nutritional_quality = data_cleaned["gain_if_succ"].values

        days_left = 8 - days_left
        indices = []
        for i in range(days_left.shape[0] - 1):
            if days_left[i] < days_left[i + 1]:
                indices.append(i + 1)
        indices.append(days_left.shape[0])

        def _split(arr):
            out = []
            start = 0
            for end in indices:
                out.append(arr[start:end])
                start = end
            return out

        _days_left_all = _split(days_left)
        _life_points_left_all = _split(life_points_left)
        _forest_quality_all = _split(forest_quality)
        _threat_encounter_all = _split(threat_encounter)
        _nutritional_quality_all = _split(nutritional_quality)

        arr = days_left[[i - 1 for i in indices]]
        arr = arr - 1
        _days_left_all = [np.append(a, arr[idx]) for idx, a in enumerate(_days_left_all)]

        arr = life_points_left_last[[i - 1 for i in indices]]
        _life_points_left_all = [np.append(a, arr[idx]) for idx, a in enumerate(_life_points_left_all)]

        arr = forest_quality[[i - 1 for i in indices]]
        _forest_quality_all = [np.append(a, arr[idx]) for idx, a in enumerate(_forest_quality_all)]

        arr = threat_encounter[[i - 1 for i in indices]]
        _threat_encounter_all = [np.append(a, arr[idx]) for idx, a in enumerate(_threat_encounter_all)]

        arr = nutritional_quality[[i - 1 for i in indices]]
        _nutritional_quality_all = [np.append(a, arr[idx]) for idx, a in enumerate(_nutritional_quality_all)]

        for i in range(len(_days_left_all)):
            _obs = np.hstack([
                _days_left_all[i][:, None], _life_points_left_all[i][:, None],
                _forest_quality_all[i][:, None], _threat_encounter_all[i][:, None],
                _nutritional_quality_all[i][:, None],
            ])
            _obs = np.expand_dims(_obs, axis=1)
            obs_all.append(_obs)
            subject_ids_all.append(subject)

        acts = (
            data_cleaned["foraging T/F"]
            .astype("str")
            .map({"True": True, "TRUE": True, "False": False, "FALSE": False})
            .astype(int)
        )

        _acts_all = _split(acts)
        for a in _acts_all:
            acts_all.append(a)

        terminal_all.extend([True for _ in range(len(_days_left_all))])

        for a in _acts_all:
            info_all.append(np.full(a.shape[0], {}))

        for a in _life_points_left_all:
            rews = np.zeros(a.shape[0] - 1)
            rews[-1] = -1 if a[-1] == 0 else 0
            rews_all.append(rews)

        for a in _days_left_all:
            len_episode_all.append(a.shape[0] - 1)

    condensed = {
        "obs": np.concatenate(obs_all),
        "acts": np.concatenate(acts_all),
        "infos": np.concatenate(info_all),
        "terminal": np.array(terminal_all),
        "indices": np.cumsum(len_episode_all[:-1]),
        "rews": np.concatenate(rews_all),
        "subject_ids": np.array(subject_ids_all),
    }

    with open(OUT_DATA, "wb") as fh:
        np.savez_compressed(fh, **condensed)

    X = condensed["obs"].copy()
    X[:, :, 0] = X[:, :, 0] / X[:, :, 0].max()
    X[:, :, 1] = X[:, :, 1] / X[:, :, 1].max()
    X[:, :, -1] = X[:, :, -1] / X[:, :, -1].max()
    condensed["obs"] = X

    with open(OUT_PREPROC, "wb") as fh:
        np.savez_compressed(fh, **condensed)

    print(f"Wrote {OUT_DATA} and {OUT_PREPROC}")
    print(f"Episodes: {len(terminal_all)}, transitions: {len(condensed['acts'])}, "
          f"forage rate: {condensed['acts'].mean():.4f}")


if __name__ == "__main__":
    build()
