import json
import sys

import numpy as np
import pandas as pd


def train(training_data_filename: str, model_path: str):
    df = pd.read_csv(training_data_filename)
    stats = df.groupby("location")["disease_cases"].agg(["mean", "std"]).to_dict()
    with open(model_path, "w") as f:
        json.dump(stats, f)


if __name__ == "__main__":
    train(sys.argv[1], sys.argv[2])
