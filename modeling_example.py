"""
modeling_example.py

A minimal example to train a regression model to predict `Aggregate rating` using simple features.
Outputs:
 - model_metrics.txt
 - feature_importances.csv

Usage:
    python modeling_example.py --input "Dataset .csv" --output-dir model_output
"""
from __future__ import annotations

import argparse
import os
from typing import List

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)

    # Basic cleaning and feature engineering
    df["Aggregate rating"] = pd.to_numeric(df.get("Aggregate rating"), errors="coerce")
    df["Price range"] = pd.to_numeric(df.get("Price range"), errors="coerce")
    df["Votes"] = pd.to_numeric(df.get("Votes"), errors="coerce")

    # simple feature: number of cuisines
    df["num_cuisines"] = df.get("Cuisines", "").fillna("").astype(str).apply(lambda s: len([x for x in s.split(",") if x.strip()]))

    # drop rows without target
    df = df.dropna(subset=["Aggregate rating"]) 

    # fill na for features
    df["Price range"].fillna(df["Price range"].median(), inplace=True)
    df["Votes"].fillna(0, inplace=True)

    return df


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="Dataset .csv")
    parser.add_argument("--output-dir", "-o", default="model_output")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_and_prepare(args.input)

    features = ["Price range", "Votes", "num_cuisines"]
    X = df[features]
    y = df["Aggregate rating"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    with open(os.path.join(args.output_dir, "model_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"MSE: {mse}\nR2: {r2}\n")

    fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    fi.to_csv(os.path.join(args.output_dir, "feature_importances.csv"), header=["importance"]) 

    print(f"Model training finished. Metrics written to {args.output_dir}")


if __name__ == "__main__":
    main()
