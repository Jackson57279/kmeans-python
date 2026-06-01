"""Load the Iris dataset from a stable on-disk CSV.

The CSV starts with a metadata line ('150,4,setosa,versicolor,virginica')
and then contains 4 numeric feature columns plus a 0/1/2 class label,
matching the scikit-learn `load_iris` schema.
"""
import os
from typing import List, Tuple

DATA_PATH = os.path.join(os.path.dirname(__file__), "iris.csv")
TARGET_COL = 4


def load() -> Tuple[List[List[float]], List[int]]:
    X: List[List[float]] = []
    y: List[int] = []
    with open(DATA_PATH, newline="") as f:
        next(f)  # skip the "150,4,setosa,..." metadata line
        for line in f:
            line = line.strip()
            if not line:
                continue
            cells = line.split(",")
            if len(cells) < 5:
                continue
            try:
                feats = [float(c) for c in cells[:4]]
                target = int(float(cells[TARGET_COL]))
            except ValueError:
                continue
            X.append(feats)
            y.append(target)
    return X, y
