"""
eda_preprocessing.py

Usage:
    python eda_preprocessing.py --input "Dataset .csv" --output-dir eda_output

Produces:
 - general_info.txt (rows/cols, dtypes)
 - missing_values.csv (per-column missing counts and percentages)
 - numeric_summary.csv (count, mean, median, std, min, max)
 - target_distribution.csv (value counts for Aggregate rating)
 - top_cuisines.csv and top_cities.csv

This is a lightweight EDA and preprocessing helper tailored to the provided dataset.
"""
from __future__ import annotations

import argparse
import os
from typing import List

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    return df


def basic_info(df: pd.DataFrame) -> str:
    lines = []
    lines.append(f"Rows: {df.shape[0]}")
    lines.append(f"Columns: {df.shape[1]}")
    lines.append("\nData types:")
    lines.extend([f"{col}: {dtype}" for col, dtype in df.dtypes.items()])
    return "\n".join(lines)


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    pct = (miss / len(df)) * 100
    out = pd.DataFrame({"missing_count": miss, "missing_pct": pct})
    return out.sort_values("missing_count", ascending=False)


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def numeric_stats(df: pd.DataFrame, numeric_cols: List[str] | None = None) -> pd.DataFrame:
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    if not numeric_cols:
        return pd.DataFrame()
    agg = df[numeric_cols].agg(["count", "mean", "median", "std", "min", "max"]).T
    agg["missing"] = df[numeric_cols].isna().sum()
    agg = agg[["count", "missing", "mean", "median", "std", "min", "max"]]
    return agg


def split_and_count_cuisines(df: pd.DataFrame, top_n: int = 20) -> pd.Series:
    if "Cuisines" not in df.columns:
        return pd.Series(dtype=int)
    s = df["Cuisines"].dropna().astype(str).str.split(",")
    s = s.apply(lambda lst: [x.strip() for x in lst if x and x.strip() != ""])
    exploded = s.explode()
    return exploded.value_counts().head(top_n)


def top_cities(df: pd.DataFrame, top_n: int = 20) -> pd.Series:
    if "City" not in df.columns:
        return pd.Series(dtype=int)
    return df["City"].fillna("(missing)").value_counts().head(top_n)


def target_distribution(df: pd.DataFrame, target_col: str = "Aggregate rating") -> pd.Series:
    if target_col not in df.columns:
        return pd.Series(dtype=int)
    return df[target_col].fillna("(missing)").value_counts().sort_index()


def save_df(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="Dataset .csv")
    parser.add_argument("--output-dir", "-o", default="eda_output")
    parser.add_argument("--top-n", "-n", type=int, default=20)
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading {args.input}...")
    df = load_data(args.input)

    print("Writing basic info...")
    info = basic_info(df)
    with open(os.path.join(args.output_dir, "general_info.txt"), "w", encoding="utf-8") as f:
        f.write(info)

    print("Writing missing values report...")
    miss = missing_report(df)
    save_df(miss, os.path.join(args.output_dir, "missing_values.csv"))

    numeric_candidates = [
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes",
    ]
    df = coerce_numeric(df, numeric_candidates)

    print("Writing numeric summary...")
    num_summary = numeric_stats(df, numeric_candidates)
    save_df(num_summary, os.path.join(args.output_dir, "numeric_summary.csv"))

    print("Writing target distribution...")
    targ = target_distribution(df, "Aggregate rating")
    targ.to_csv(os.path.join(args.output_dir, "target_distribution.csv"), header=["count"]) 

    print("Top cuisines and cities...")
    cuisines = split_and_count_cuisines(df, top_n=args.top_n)
    cuisines.to_csv(os.path.join(args.output_dir, "top_cuisines.csv"), header=["count"]) 

    cities = top_cities(df, top_n=args.top_n)
    cities.to_csv(os.path.join(args.output_dir, "top_cities.csv"), header=["count"]) 

    print(f"EDA outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
