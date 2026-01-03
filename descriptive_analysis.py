"""
descriptive_analysis.py

Usage:
    python descriptive_analysis.py --input "Dataset .csv" --top-n 20 --output-dir output

This script computes basic statistics for numerical columns, shows distributions for
categorical columns (Country Code, City, Cuisines) and writes summary CSV files.
"""
from __future__ import annotations

import argparse
import os
from typing import List

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load CSV into a DataFrame. Uses utf-8 and coerces invalid numerics to NaN."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    return df


def coerce_numeric_columns(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def numeric_summary(df: pd.DataFrame, numeric_cols: List[str] | None = None) -> pd.DataFrame:
    """Return aggregated statistics (count, mean, median, std, min, max, missing) for numeric columns."""
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

    # If selected numeric cols are present, coerce them
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    if not numeric_cols:
        return pd.DataFrame()

    agg = df[numeric_cols].agg(["count", "mean", "median", "std", "min", "max"]).T
    agg["missing"] = df[numeric_cols].isna().sum()
    # reorder columns for readability
    agg = agg[["count", "missing", "mean", "median", "std", "min", "max"]]
    return agg


def categorical_distribution(df: pd.DataFrame, cols: List[str], top_n: int = 20) -> dict:
    """Return value_counts for each categorical column (top_n entries)."""
    out = {}
    for c in cols:
        if c not in df.columns:
            out[c] = pd.Series(dtype=int)
            continue
        counts = df[c].fillna("(missing)").value_counts()
        out[c] = counts.head(top_n)
    return out


def cuisine_counts(df: pd.DataFrame, top_n: int = 20) -> pd.Series:
    """Split the `Cuisines` column by comma, explode and count occurrences."""
    if "Cuisines" not in df.columns:
        return pd.Series(dtype=int)

    s = df["Cuisines"].dropna().astype(str).str.split(",")
    # trim whitespace and remove empty strings
    s = s.apply(lambda lst: [x.strip() for x in lst if x and x.strip() != ""])
    exploded = s.explode()
    counts = exploded.value_counts()
    return counts.head(top_n)


def top_cities(df: pd.DataFrame, top_n: int = 20) -> pd.Series:
    if "City" not in df.columns:
        return pd.Series(dtype=int)
    return df["City"].fillna("(missing)").value_counts().head(top_n)


def save_series(series: pd.Series, path: str) -> None:
    series.to_csv(path, header=["count"])  # name the column 'count'


def save_dataframe(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Descriptive analysis for restaurant dataset")
    parser.add_argument("--input", "-i", default="Dataset .csv", help="Path to input CSV (default 'Dataset .csv')")
    parser.add_argument("--top-n", "-n", type=int, default=20, help="Top N items for categorical summaries")
    parser.add_argument("--output-dir", "-o", default="analysis_output", help="Directory to write summary CSVs")
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading data from {args.input}...")
    df = load_data(args.input)

    # Common numeric columns in this dataset
    numeric_candidates = [
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes",
    ]
    df = coerce_numeric_columns(df, numeric_candidates)

    print("Computing numeric summary...")
    num_summary = numeric_summary(df, numeric_candidates)
    print(num_summary)
    save_dataframe(num_summary, os.path.join(args.output_dir, "numeric_summary.csv"))

    print("Computing categorical distributions for Country Code and City...")
    cat = categorical_distribution(df, ["Country Code", "City"], top_n=args.top_n)
    for col, series in cat.items():
        print(f"-- {col} top {args.top_n} --")
        print(series)
        save_series(series, os.path.join(args.output_dir, f"{col.replace(' ', '_')}_counts.csv"))

    print("Computing top cuisines (split multi-cuisine entries)...")
    cuisine_top = cuisine_counts(df, top_n=args.top_n)
    print(cuisine_top)
    save_series(cuisine_top, os.path.join(args.output_dir, "top_cuisines.csv"))

    print("Computing top cities by restaurant count...")
    top_city = top_cities(df, top_n=args.top_n)
    print(top_city)
    save_series(top_city, os.path.join(args.output_dir, "top_cities.csv"))

    print(f"All summaries written to {args.output_dir}")


if __name__ == "__main__":
    main()
