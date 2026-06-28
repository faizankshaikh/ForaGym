import pandas as pd
import numpy as np
from glob import glob
import zipfile
import os

def extract_human_data(zip_path: str, extract_dir: str):
    """
    Extracts the private human data zip file into the target directory locally.
    
    Args:
        zip_path (str): The path to the zip file containing the data.
        extract_dir (str): The directory where the data should be extracted.
        
    Returns:
        None
    """
    os.makedirs(extract_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"Extracted {zip_path} to {extract_dir}")

def load_and_preprocess_human_data(data_dir: str):
    """
    Reads all CSVs from the data directory, preprocesses them, and extracts features.
    
    Returns:
        X (np.ndarray): The feature array
        X_OP (np.ndarray): OP_value_difference array
        y (np.ndarray): Action array
        feature_names (list): Feature names
        target_names (list): Target names
    """
    # Glob for all CSVs inside the directory, ignoring nesting
    exps = glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    exps = [f for f in exps if "single" in f]
    
    X = []
    X_OP = []
    y = []

    feature_names = [
        "days_left",
        "life_points_left",      # renamed from in_LP in the dataframe below
        "probability_success",   # p_succ_correct
        "probability_threat",    # r_threat
        "nutritional_quality",   # gain_if_succ
        "safe_state"             
    ]
    
    target_names = ["wait", "forage"]

    for f in exps:
        data = pd.read_csv(f)
        data_cleaned = data.dropna(subset=["day.thisRepN"]).copy()
        data_cleaned.drop(
            data_cleaned[data_cleaned["foraging T/F COPY"].astype("str") == "None"].index,
            inplace=True,
        )

        data_cleaned["days_left"] = data_cleaned["day.thisRepN"].apply(lambda x: 8 - x)

        data_cleaned["action"] = (
            data_cleaned["foraging T/F"]
            .astype("str")
            .map({"True": True, "TRUE": True, "False": False, "FALSE": False})
            .astype(int)
        )
        data_cleaned["safe_state"] = data_cleaned.apply(
            lambda row: (row["in_LP"] > row["days_left"]),
            axis=1
        ).astype(int)
        
        # Rename columns to match feature_names exactly for easier extraction
        data_cleaned = data_cleaned.rename(columns={
            "in_LP": "life_points_left",
            "p_succ_correct": "probability_success",
            "r_threat": "probability_threat",
            "gain_if_succ": "nutritional_quality"
        })

        X_arr = data_cleaned[feature_names].values
        X_OP_arr = data_cleaned[["OP_value_difference"]].values
        y_arr = data_cleaned[["action"]].values

        X.append(X_arr)
        X_OP.append(X_OP_arr)
        y.append(y_arr)

    if len(X) == 0:
        return np.empty((0, len(feature_names))), np.empty((0, 1)), np.empty((0,)), feature_names, target_names

    X = np.concatenate(X)
    X_OP = np.concatenate(X_OP)
    y = np.concatenate(y).ravel()

    return X, X_OP, y, feature_names, target_names
