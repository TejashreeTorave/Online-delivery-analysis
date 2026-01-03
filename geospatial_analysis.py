"""
geospatial_analysis.py

Creates:
 - folium map saved as `map.html` in output directory (requires Latitude and Longitude)
 - city_counts.png and country_counts.png bar charts

Usage:
    python geospatial_analysis.py --input "Dataset .csv" --output-dir geo_output
"""
from __future__ import annotations

import argparse
import importlib
import os
from typing import List

import pandas as pd

# Optional plotting/mapping libraries - provide a friendly message if missing
_missing = []
try:
    import folium
except Exception:
    folium = None
    _missing.append("folium")
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
    _missing.append("matplotlib")

if _missing:
    msg = (
        "Missing optional dependencies required by geospatial_analysis.py: "
        + ", ".join(_missing)
        + ".\nInstall them with: python -m pip install "
        + " ".join(_missing)
        + "\nThe script will now exit."
    )
    raise SystemExit(msg)


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", low_memory=False)


def make_map(df: pd.DataFrame, out_path: str, sample: int = 1000) -> None:
    # sample to avoid huge maps
    coords = df.dropna(subset=["Latitude", "Longitude"])
    if coords.empty:
        return
    coords = coords.head(sample) if len(coords) > sample else coords
    mean_lat = coords["Latitude"].mean()
    mean_lon = coords["Longitude"].mean()
    m = folium.Map(location=[mean_lat, mean_lon], zoom_start=2)
    for _idx, row in coords.iterrows():
        folium.CircleMarker([row["Latitude"], row["Longitude"]], radius=2, popup=row.get("Restaurant Name", ""), color="blue", fill=True).add_to(m)
    m.save(out_path)


def plot_counts(series: pd.Series, out_path: str, title: str = "") -> None:
    plt.figure(figsize=(10, 6))
    series.plot(kind="bar")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="Dataset .csv")
    parser.add_argument("--output-dir", "-o", default="geo_output")
    parser.add_argument("--top-n", "-n", type=int, default=20)
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    df = load_data(args.input)

    # ensure numeric
    df["Latitude"] = pd.to_numeric(df.get("Latitude"), errors="coerce")
    df["Longitude"] = pd.to_numeric(df.get("Longitude"), errors="coerce")

    map_file = os.path.join(args.output_dir, "map.html")
    print(f"Creating map -> {map_file}")
    make_map(df, map_file)

    city_counts = df["City"].fillna("(missing)").value_counts().head(args.top_n)
    plot_counts(city_counts, os.path.join(args.output_dir, "city_counts.png"), "Top Cities by Restaurant Count")

    country_counts = df["Country Code"].fillna("(missing)").value_counts().head(args.top_n)
    plot_counts(country_counts, os.path.join(args.output_dir, "country_counts.png"), "Top Country Codes by Restaurant Count")

    print(f"Geospatial outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
