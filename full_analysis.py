"""
full_analysis.py

Runs Table Booking & Online Delivery Analysis, Feature Engineering,
Price Range Analysis, Customer Preference Analysis, Visualizations,
and Predictive Modeling (Linear Regression, Decision Tree, Random Forest).

Usage:
    python full_analysis.py --input "Dataset .csv" --output-dir full_output --top-n 20

Outputs written to --output-dir (CSV and PNG files plus model artifacts).
"""
from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    _HAS_SEABORN = True
except Exception:
    sns = None
    _HAS_SEABORN = False

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", low_memory=False)


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    # Length features
    df["name_len"] = df.get("Restaurant Name", "").fillna("").astype(str).apply(len)
    df["address_len"] = df.get("Address", "").fillna("").astype(str).apply(len)

    # Binary encodings
    df["has_table_booking"] = df.get("Has Table booking", "No").astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)
    df["has_online_delivery"] = df.get("Has Online delivery", "No").astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)

    # Number of cuisines
    df["num_cuisines"] = df.get("Cuisines", "").fillna("").astype(str).apply(lambda s: len([x for x in s.split(",") if x.strip()]))

    return df


def table_delivery_analysis(df: pd.DataFrame, out_dir: str) -> None:
    total = len(df)
    tb = df["has_table_booking"].sum()
    od = df["has_online_delivery"].sum()

    pct_tb = tb / total * 100
    pct_od = od / total * 100

    # Average rating comparisons
    avg_by_tb = df.groupby("has_table_booking")["Aggregate rating"].mean().rename({0: "no", 1: "yes"})
    avg_by_od = df.groupby("has_online_delivery")["Aggregate rating"].mean().rename({0: "no", 1: "yes"})

    with open(os.path.join(out_dir, "table_online_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Total restaurants: {total}\n")
        f.write(f"Has table booking: {tb} ({pct_tb:.2f}%)\n")
        f.write(f"Has online delivery: {od} ({pct_od:.2f}%)\n\n")
        f.write("Average Aggregate rating by table booking (0=no,1=yes):\n")
        f.write(avg_by_tb.to_string())
        f.write("\n\nAverage Aggregate rating by online delivery (0=no,1=yes):\n")
        f.write(avg_by_od.to_string())

    # Online delivery across price ranges
    if "Price range" in df.columns:
        pivot = df.groupby("Price range")["has_online_delivery"].mean().rename("pct_online_delivery") * 100
        pivot.to_csv(os.path.join(out_dir, "online_delivery_by_price_range.csv"))


def price_range_analysis(df: pd.DataFrame, out_dir: str) -> None:
    if "Price range" not in df.columns:
        return
    most_common = df["Price range"].mode().iloc[0]
    avg_by_price = df.groupby("Price range")["Aggregate rating"].mean()
    # identify color with highest avg rating
    color_by_price = df.groupby("Price range")["Rating color"].agg(lambda s: s.value_counts().idxmax() if len(s.dropna()) else "(missing)")
    best_price = avg_by_price.idxmax()
    best_color = color_by_price.loc[best_price]

    with open(os.path.join(out_dir, "price_range_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Most common price range: {most_common}\n")
        f.write("Average rating by price range:\n")
        f.write(avg_by_price.to_string())
        f.write("\n\nColor representing highest average rating by price range:\n")
        f.write(color_by_price.to_string())
        f.write(f"\n\nPrice range with highest avg rating: {best_price} (color: {best_color})\n")

    avg_by_price.to_csv(os.path.join(out_dir, "avg_rating_by_price_range.csv"))


def customer_preference_analysis(df: pd.DataFrame, out_dir: str, top_n: int = 20) -> None:
    # Popular cuisines by count
    if "Cuisines" in df.columns:
        s = df["Cuisines"].dropna().astype(str).str.split(",")
        s = s.apply(lambda lst: [x.strip() for x in lst if x and x.strip() != ""])
        exploded = s.explode()
        cuisine_counts = exploded.value_counts()
        cuisine_counts.head(top_n).to_csv(os.path.join(out_dir, "top_cuisines_by_count.csv"), header=["count"]) 

        # Popular cuisines by votes (sum of votes for restaurants that include the cuisine)
        df_votes = df[["Cuisines", "Votes", "Aggregate rating"]].copy()
        df_votes["Votes"] = pd.to_numeric(df_votes["Votes"], errors="coerce").fillna(0)
        rows = []
        for _, row in df_votes.iterrows():
            if pd.isna(row["Cuisines"]):
                continue
            for c in [x.strip() for x in str(row["Cuisines"]).split(",") if x.strip()]:
                rows.append((c, row["Votes"], row["Aggregate rating"]))
        if rows:
            tmp = pd.DataFrame(rows, columns=["cuisine", "votes", "aggregate"])
            pop_by_votes = tmp.groupby("cuisine")["votes"].sum().sort_values(ascending=False)
            pop_by_votes.head(top_n).to_csv(os.path.join(out_dir, "top_cuisines_by_votes.csv"), header=["votes"]) 

            # cuisine average rating (require min count threshold)
            cuisine_avg = tmp.groupby("cuisine")["aggregate"].agg(["mean", "count"]).sort_values("mean", ascending=False)
            cuisine_avg.to_csv(os.path.join(out_dir, "cuisine_avg_rating.csv"))


def visualizations(df: pd.DataFrame, out_dir: str, top_n: int = 20) -> None:
    # Histogram of Aggregate rating
    plt.figure(figsize=(8, 5))
    plt.hist(df["Aggregate rating"].dropna().astype(float), bins=20)
    plt.title("Distribution of Aggregate rating")
    plt.xlabel("Aggregate rating")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rating_histogram.png"))
    plt.close()

    # Avg rating by top cities
    if "City" in df.columns:
        top_cities = df.groupby("City")["Aggregate rating"].mean().dropna().sort_values(ascending=False).head(top_n)
        plt.figure(figsize=(10, 6))
        plt.barh(top_cities.index, top_cities.values)
        plt.xlabel("Average Aggregate rating")
        plt.title(f"Top {top_n} Cities by Average Rating")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "avg_rating_by_city.png"))
        plt.close()

    # Avg rating by top cuisines
    cuisine_avg_path = os.path.join(out_dir, "cuisine_avg_rating.csv")
    if os.path.exists(cuisine_avg_path):
        cuisine_avg = pd.read_csv(cuisine_avg_path, index_col=0)
        top_cuisines = cuisine_avg.sort_values("mean", ascending=False).head(top_n)
        plt.figure(figsize=(10, 6))
        plt.barh(top_cuisines.index, top_cuisines["mean"].values)
        plt.xlabel("Average Aggregate rating")
        plt.title(f"Top {top_n} Cuisines by Average Rating")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "avg_rating_by_cuisine.png"))
        plt.close()

    # Scatter: Votes vs Aggregate rating (matplotlib fallback)
    plt.figure(figsize=(8, 6))
    plt.scatter(df["Votes"].fillna(0), df["Aggregate rating"].fillna(0), alpha=0.3)
    plt.xlabel("Votes")
    plt.ylabel("Aggregate rating")
    plt.title("Votes vs Aggregate rating")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "votes_vs_rating.png"))
    plt.close()


def modeling_compare(df: pd.DataFrame, out_dir: str) -> None:
    # Prepare dataset
    features = ["Price range", "Votes", "num_cuisines", "name_len", "address_len", "has_table_booking", "has_online_delivery"]
    for f in features:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f], errors="coerce").fillna(0)

    df = df.dropna(subset=["Aggregate rating"]) 
    X = df[features].copy()
    y = df["Aggregate rating"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results.append((name, mse, mae, r2))

        # Save feature importances if available
        if hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
            fi.to_csv(os.path.join(out_dir, f"feature_importances_{name}.csv"), header=["importance"]) 

        # Save predictions vs actual for inspection
        pd.DataFrame({"y_true": y_test, "y_pred": preds}).to_csv(os.path.join(out_dir, f"preds_{name}.csv"))

    res_df = pd.DataFrame(results, columns=["model", "mse", "mae", "r2"]).set_index("model")
    res_df.to_csv(os.path.join(out_dir, "model_comparison_metrics.csv"))


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="Dataset .csv")
    parser.add_argument("--output-dir", "-o", default="full_output")
    parser.add_argument("--top-n", "-n", type=int, default=20)
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.input)

    # Coerce common numeric columns
    numeric_candidates = ["Longitude", "Latitude", "Average Cost for two", "Price range", "Aggregate rating", "Votes"]
    df = coerce_numeric(df, numeric_candidates)

    # Feature engineering
    df = feature_engineering(df)

    # Analyses
    table_delivery_analysis(df, args.output_dir)
    price_range_analysis(df, args.output_dir)
    customer_preference_analysis(df, args.output_dir, top_n=args.top_n)
    visualizations(df, args.output_dir, top_n=args.top_n)
    modeling_compare(df, args.output_dir)

    print(f"Full analysis outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
